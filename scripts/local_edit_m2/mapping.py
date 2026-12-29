"""General source-to-timeline frame and spatial region mapping for M2 local edit review.

Matches OpenDirector's actual timeline renderer (`timelineRender.ts` / `mp4Export.ts`):
- `frame_at_or_after(time, fps) = math.ceil(time * fps - 1e-8)`
- Output frame `k` inside a visual segment `[first, end)` samples source time:
  `clip.inPoint + max(0.0, pts - segment.start) * clip.speed + 1e-9`
- Source video is placed onto the timeline canvas with `fit: "contain"`.

No hardcoded clip offsets (e.g. "+24") are used anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any


FRAME_BOUNDARY_EPSILON = 1e-8
SOURCE_SAMPLE_EPSILON = 1e-5
PTS_TOLERANCE_RATIO = 0.25


def frame_at_or_after(time_seconds: float, fps: float) -> int:
    return math.ceil(time_seconds * fps - FRAME_BOUNDARY_EPSILON)


def canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]

    @classmethod
    def from_raw(cls, raw: Any) -> "Box":
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            raise ValueError(f"invalid_box:{raw!r}")
        x, y, w, h = (int(v) for v in raw)
        if w <= 0 or h <= 0:
            raise ValueError(f"non_positive_box:{raw!r}")
        return cls(x=x, y=y, w=w, h=h)


def project_box_contain(
    box: Box,
    source_width: int,
    source_height: int,
    canvas_width: int,
    canvas_height: int,
) -> Box:
    """Project a source-pixel box onto the timeline canvas using `fit: 'contain'`."""
    if source_width <= 0 or source_height <= 0 or canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("invalid_dimensions")
    if box.x < 0 or box.y < 0 or box.x + box.w > source_width or box.y + box.h > source_height:
        raise ValueError("box_out_of_source_bounds")
    if (source_width, source_height) == (canvas_width, canvas_height):
        return box
    ratio = min(canvas_width / source_width, canvas_height / source_height)
    scaled_w = source_width * ratio
    scaled_h = source_height * ratio
    offset_x = (canvas_width - scaled_w) / 2.0
    offset_y = (canvas_height - scaled_h) / 2.0
    x0 = max(0, math.floor(offset_x + box.x * ratio))
    y0 = max(0, math.floor(offset_y + box.y * ratio))
    x1 = min(canvas_width, math.ceil(offset_x + (box.x + box.w) * ratio))
    y1 = min(canvas_height, math.ceil(offset_y + (box.y + box.h) * ratio))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("projected_box_empty")
    return Box(x=x0, y=y0, w=x1 - x0, h=y1 - y0)


def _visual_segments(timeline_data: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    tracks = timeline_data.get("tracks")
    if not isinstance(tracks, list):
        raise ValueError("missing_tracks")
    visual_tracks = [t for t in tracks if isinstance(t, dict) and t.get("kind") == "visual"]
    if not visual_tracks:
        raise ValueError("missing_visual_track")
    fps = float(timeline_data.get("fps") or 0)
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError("invalid_timeline_fps")
    segments: list[dict[str, Any]] = []
    cursor = 0.0
    for clip in visual_tracks[0].get("clips", []):
        in_point = float(clip.get("inPoint", 0.0))
        out_point = float(clip.get("outPoint", 0.0))
        speed = float(clip.get("speed", 1.0))
        if speed <= 0 or not math.isfinite(speed) or out_point <= in_point:
            raise ValueError(f"invalid_clip_timing:{clip.get('id')}")
        duration = (out_point - in_point) / speed
        start = cursor
        end = start + duration
        segments.append(
            {
                "clip": clip,
                "clipId": clip.get("id"),
                "start": start,
                "end": end,
                "firstFrame": frame_at_or_after(start, fps),
                "endFrame": frame_at_or_after(end, fps),
                "inPoint": in_point,
                "outPoint": out_point,
                "speed": speed,
            }
        )
        cursor = end
    return segments, cursor


def _validate_timebase(
    timeline_data: dict[str, Any],
    selection: dict[str, Any],
    rendered_pts: list[float] | None = None,
) -> tuple[bool, str | None]:
    tl_meta = selection.get("timeline")
    if not isinstance(tl_meta, dict):
        return False, "missing_timeline_selection_metadata"
    if tl_meta.get("frameRateMode") != "cfr":
        return False, "unsupported_timebase"
    fps = float(timeline_data.get("fps") or 0)
    if fps <= 0 or not math.isfinite(fps):
        return False, "invalid_timeline_fps"
    if tl_meta.get("fps") is not None and abs(float(tl_meta["fps"]) - fps) > 1e-6:
        return False, "timeline_fps_mismatch"
    if rendered_pts is not None:
        if not rendered_pts:
            return False, "missing_rendered_timestamps"
        if abs(rendered_pts[0]) > 1e-3:
            return False, "nonzero_rendered_start_pts"
        expected_step = 1.0 / fps
        for idx in range(1, len(rendered_pts)):
            dt = rendered_pts[idx] - rendered_pts[idx - 1]
            if dt <= 0:
                return False, "non_monotonic_pts"
            if abs(dt - expected_step) > expected_step * PTS_TOLERANCE_RATIO:
                return False, "unsupported_vfr_rendered_pts"
    return True, None


def build_frozen_selection(
    *,
    request_id: str,
    user_prompt: str,
    project_id: str,
    editor_id: str,
    base_revision: int,
    timeline_data: dict[str, Any],
    targets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create a frozen pre-execution selection record with a canonical SHA-256 digest."""
    body = {
        "schemaVersion": 1,
        "requestId": request_id,
        "userPrompt": user_prompt,
        "projectId": project_id,
        "editorId": editor_id,
        "baseRevision": base_revision,
        "timeline": {
            "fps": float(timeline_data["fps"]),
            "width": int(timeline_data["width"]),
            "height": int(timeline_data["height"]),
            "frameRateMode": "cfr",
        },
        "targets": targets,
    }
    return {**body, "selectionDigest": canonical_digest(body)}


def verify_selection_digest(selection: dict[str, Any]) -> bool:
    if not isinstance(selection, dict) or "selectionDigest" not in selection:
        return False
    expected = selection["selectionDigest"]
    body = {k: v for k, v in selection.items() if k != "selectionDigest"}
    return isinstance(expected, str) and canonical_digest(body) == expected


def map_selection_to_output_frames(
    timeline_data: dict[str, Any],
    selection: dict[str, Any],
    *,
    rendered_pts: list[float] | None = None,
) -> dict[str, Any]:
    """Map frozen per-clip source frame/pixel selections onto rendered output frames.

    Returns a structured mapping report with:
    - `status`: `"ok"` or `"unknown"`
    - `reason`: machine-readable reason code
    - `canRecommendWriteback`: bool (False whenever status != "ok")
    - `totalOutputFrames`: int
    - `frameMap`: dict[int, dict] keyed by global 0-based output frame index
      for authorized editable frames (with `clipId`, `sourceFrame`, `outputBox`, `sourceBox`, `pts`)
    - `clipSpans`: per-clip mapped `[firstFrame, endFrame)` and source/cutpoint diagnostics
    - `warnings`: list of non-fatal boundary diagnostics (e.g. `crosses_cutpoint`)
    """
    def unknown(reason: str, **extra: Any) -> dict[str, Any]:
        return {
            "status": "unknown",
            "reason": reason,
            "canRecommendWriteback": False,
            "totalOutputFrames": 0,
            "frameMap": {},
            "clipSpans": [],
            "warnings": [],
            **extra,
        }

    if not isinstance(selection, dict) or not isinstance(timeline_data, dict):
        return unknown("missing_mapping_inputs")
    if "selectionDigest" in selection and not verify_selection_digest(selection):
        return unknown("selection_digest_mismatch")

    ok_tb, tb_reason = _validate_timebase(timeline_data, selection, rendered_pts=rendered_pts)
    if not ok_tb:
        return unknown(tb_reason or "unsupported_timebase")

    try:
        segments, total_duration = _visual_segments(timeline_data)
    except ValueError as exc:
        return unknown(str(exc))

    timeline_fps = float(timeline_data["fps"])
    canvas_width = int(timeline_data.get("width") or 0)
    canvas_height = int(timeline_data.get("height") or 0)
    if canvas_width <= 0 or canvas_height <= 0:
        return unknown("invalid_timeline_dimensions")

    nominal_total_frames = max(1, frame_at_or_after(total_duration, timeline_fps)) if total_duration > 0 else 0
    if rendered_pts is not None:
        total_output_frames = len(rendered_pts)
        if total_output_frames != nominal_total_frames:
            return unknown(
                "rendered_frame_count_mismatch",
                expectedOutputFrames=nominal_total_frames,
                observedOutputFrames=total_output_frames,
            )
    else:
        total_output_frames = nominal_total_frames

    targets = selection.get("targets")
    if not isinstance(targets, list) or not targets:
        return unknown("empty_targets")

    segments_by_id = {seg["clipId"]: seg for seg in segments}
    seen_clips: set[str] = set()
    frame_map: dict[int, dict[str, Any]] = {}
    warnings: list[dict[str, Any]] = []
    target_summaries: list[dict[str, Any]] = []

    for target in targets:
        if not isinstance(target, dict):
            return unknown("invalid_target_entry")
        clip_id = target.get("clipId")
        if not isinstance(clip_id, str) or not clip_id:
            return unknown("missing_clip_id")
        if clip_id in seen_clips:
            return unknown("duplicate_target_clip", clipId=clip_id)
        seen_clips.add(clip_id)

        segment = segments_by_id.get(clip_id)
        if segment is None:
            return unknown("unbound_target", clipId=clip_id)

        if target.get("sourceFrameRateMode") != "cfr":
            return unknown("unsupported_source_timebase", clipId=clip_id)
        source_fps = float(target.get("sourceFps") or 0)
        if source_fps <= 0 or not math.isfinite(source_fps):
            return unknown("invalid_source_fps", clipId=clip_id)
        source_width = int(target.get("sourceWidth") or 0)
        source_height = int(target.get("sourceHeight") or 0)
        if source_width <= 0 or source_height <= 0:
            return unknown("invalid_source_dimensions", clipId=clip_id)

        raw_range = target.get("localFrameRange")
        if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 2:
            return unknown("missing_local_frame_range", clipId=clip_id)
        range_start, range_end = int(raw_range[0]), int(raw_range[1])
        if range_start < 0 or range_end < range_start:
            return unknown("invalid_local_frame_range", clipId=clip_id)
        if range_start == range_end:
            return unknown("empty_target_range", clipId=clip_id)

        # Validate per-frame spatial regions map.
        raw_regions = target.get("frameRegions")
        if not isinstance(raw_regions, dict) or not raw_regions:
            return unknown("missing_frame_regions", clipId=clip_id)
        regions_by_frame: dict[int, Box] = {}
        for key, value in raw_regions.items():
            try:
                frame_idx = int(key)
                raw_box = value["box"] if isinstance(value, dict) and "box" in value else value
                box = Box.from_raw(raw_box)
                project_box_contain(box, source_width, source_height, canvas_width, canvas_height)
            except (ValueError, TypeError, KeyError) as exc:
                return unknown(f"invalid_frame_region:{exc}", clipId=clip_id)
            regions_by_frame[frame_idx] = box

        # Compute the clip's visible source frame range from inPoint..outPoint.
        visible_src_start = math.floor((segment["inPoint"] + SOURCE_SAMPLE_EPSILON) * source_fps)
        visible_src_end = math.ceil((segment["outPoint"] - SOURCE_SAMPLE_EPSILON) * source_fps)
        outside_before = [f for f in range(range_start, range_end) if f < visible_src_start]
        outside_after = [f for f in range(range_start, range_end) if f >= visible_src_end]
        if outside_before or outside_after:
            warnings.append(
                {
                    "code": "crosses_cutpoint",
                    "clipId": clip_id,
                    "visibleSourceFrames": [visible_src_start, visible_src_end],
                    "droppedBeforeInPoint": outside_before,
                    "droppedAfterOutPoint": outside_after,
                }
            )

        mapped_output_frames: list[int] = []
        for out_frame in range(segment["firstFrame"], min(segment["endFrame"], total_output_frames)):
            pts = rendered_pts[out_frame] if rendered_pts is not None else out_frame / timeline_fps
            offset = max(0.0, pts - segment["start"])
            source_time = segment["inPoint"] + offset * segment["speed"] + SOURCE_SAMPLE_EPSILON
            # Never bleed past the clip's outPoint into a later clip or trimmed tail.
            if source_time >= segment["outPoint"] + 1e-6:
                continue
            source_frame = math.floor(source_time * source_fps)
            if range_start <= source_frame < range_end:
                if source_frame not in regions_by_frame:
                    return unknown(
                        "missing_frame_region",
                        clipId=clip_id,
                        missingSourceFrame=source_frame,
                    )
                src_box = regions_by_frame[source_frame]
                out_box = project_box_contain(
                    src_box, source_width, source_height, canvas_width, canvas_height
                )
                frame_map[out_frame] = {
                    "outputFrame": out_frame,
                    "pts": pts,
                    "clipId": clip_id,
                    "sourceFrame": source_frame,
                    "sourceTime": source_time,
                    "sourceBox": src_box.as_list(),
                    "outputBox": out_box.as_list(),
                }
                mapped_output_frames.append(out_frame)

        if not mapped_output_frames:
            return unknown(
                "target_outside_clip_window",
                clipId=clip_id,
                visibleSourceFrames=[visible_src_start, visible_src_end],
                requestedLocalFrameRange=[range_start, range_end],
            )

        target_summaries.append(
            {
                "clipId": clip_id,
                "localFrameRange": [range_start, range_end],
                "mappedOutputFrames": mapped_output_frames,
                "crossesCutpoint": bool(outside_before or outside_after),
            }
        )

    clip_spans = [
        {
            "clipId": seg["clipId"],
            "start": seg["start"],
            "end": seg["end"],
            "firstFrame": seg["firstFrame"],
            "endFrame": seg["endFrame"],
            "inPoint": seg["inPoint"],
            "outPoint": seg["outPoint"],
            "speed": seg["speed"],
            "targeted": seg["clipId"] in seen_clips,
        }
        for seg in segments
    ]

    return {
        "status": "ok",
        "reason": "mapped",
        "canRecommendWriteback": True,
        "timelineFps": timeline_fps,
        "canvasSize": [canvas_width, canvas_height],
        "totalOutputFrames": total_output_frames,
        "frameMap": frame_map,
        "clipSpans": clip_spans,
        "targets": target_summaries,
        "warnings": warnings,
    }
