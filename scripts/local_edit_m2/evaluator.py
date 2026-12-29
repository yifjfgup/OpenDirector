"""Independent 4-layer evaluator (project, video, audio, version) for M2 local edit review.

Design principles:
- Strictly read-only: never mutates the project or triggers retries.
- Reads ONLY frozen pre-execution selection, same-pipeline no-op reference export,
  actual delivered MP4, and explicit project/version evidence records.
- Never infers target scope from candidate files, filenames, logs, or failure labels.
- Calibrates compression & boundary tolerances on an independent calibration trajectory
  (`traj_cal`), freezes thresholds before evaluating `traj_main` or held-out `traj_val`.
- Reports pre-alignment audio delay, per-clip/global unaligned correlation, and segmented
  energy error — never auto-aligns a delayed track into a pass.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
from PIL import Image

from .mapping import canonical_digest, map_selection_to_output_frames

EVALUATOR_VERSION = "m2-eval-v1.0"
AUDIO_RATE = 48000
BLOCK_SIZE = 16
HALO_MARGIN_PX = 6
BRIGHT_LUMA_THRESHOLD = 160.0
RESIDUAL_LUMA_THRESHOLD = 140.0


def _run_cmd(cmd: list[str]) -> bytes:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.decode('utf-8', 'replace')}")
    return proc.stdout


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def probe_media(path: Path) -> dict[str, Any]:
    """Probe container streams, format, and exact per-frame video presentation timestamps."""
    raw_meta = _run_cmd([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ])
    meta = json.loads(raw_meta.decode("utf-8"))
    video = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in meta.get("streams", []) if s.get("codec_type") == "audio"), None)
    tb = Fraction(video["time_base"]) if (video and video.get("time_base")) else None

    raw_frames = _run_cmd([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp,best_effort_timestamp_time,pkt_pts_time,pts_time",
        "-of", "json", str(path),
    ])
    frames_info = json.loads(raw_frames.decode("utf-8")).get("frames", [])
    pts_list: list[float] = []
    for item in frames_info:
        raw_ticks = item.get("best_effort_timestamp")
        if raw_ticks is not None and tb is not None:
            pts_list.append(float(Fraction(int(raw_ticks)) * tb))
            continue
        raw_t = item.get("best_effort_timestamp_time") or item.get("pts_time") or item.get("pkt_pts_time")
        if raw_t is None:
            raise ValueError("missing_frame_pts")
        pts_list.append(float(raw_t))
    return {
        "format": meta.get("format", {}),
        "video": video,
        "audio": audio,
        "pts": pts_list,
    }


def decode_video_rgb(path: Path, width: int, height: int) -> np.ndarray:
    raw = _run_cmd([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
        "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ])
    frame_bytes = width * height * 3
    if frame_bytes <= 0 or len(raw) % frame_bytes != 0:
        raise ValueError(f"unexpected_raw_video_size:{len(raw)}")
    n_frames = len(raw) // frame_bytes
    return np.frombuffer(raw, dtype=np.uint8).reshape(n_frames, height, width, 3)


def decode_audio_pcm(path: Path, sample_rate: int = AUDIO_RATE) -> np.ndarray:
    raw = _run_cmd([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1",
    ])
    return np.frombuffer(raw, dtype="<f4").copy()


def _rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _max_block_mean(diff_2d: np.ndarray, mask_2d: np.ndarray | None = None, block: int = BLOCK_SIZE) -> tuple[float, list[int] | None]:
    """Compute max mean abs diff over block x block tiles (optionally restricted to mask_2d)."""
    h, w = diff_2d.shape
    best_val = 0.0
    best_box: list[int] | None = None
    for y in range(0, h - block + 1, block // 2):
        for x in range(0, w - block + 1, block // 2):
            if mask_2d is not None:
                m = mask_2d[y : y + block, x : x + block]
                if m.mean() < 0.5:
                    continue
                val = float(diff_2d[y : y + block, x : x + block][m].mean())
            else:
                val = float(diff_2d[y : y + block, x : x + block].mean())
            if val > best_val:
                best_val = val
                best_box = [x, y, block, block]
    return best_val, best_box


def _localized_bbox(
    diff_2d: np.ndarray,
    mask_2d: np.ndarray,
    pixel_diff_floor: float,
    peak_box: list[int] | None = None,
) -> dict[str, Any] | None:
    """Locate the primary mutated region without letting isolated codec-noise pixels smear the box."""
    changed = mask_2d & (diff_2d > pixel_diff_floor)
    ys, xs = np.nonzero(changed)
    if len(xs) == 0:
        return None
    # Use a core threshold (at least 35% of the peak masked diff) so stray 1-pixel ringing
    # elsewhere in the frame does not stretch the reported defect bounding box.
    peak_val = float(diff_2d[changed].max())
    core_thresh = max(pixel_diff_floor, peak_val * 0.35)
    core = mask_2d & (diff_2d >= core_thresh)
    c_ys, c_xs = np.nonzero(core)
    if len(c_xs) >= 16:
        ys, xs = c_ys, c_xs
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return {
        "box": [x0, y0, x1 - x0, y1 - y0],
        "centroid": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
        "pixelCount": int(changed.sum()),
        "corePixelCount": int(len(xs)),
        "peakBlockBox": peak_box,
    }


def _save_error_map(diff_rgb: np.ndarray, out_path: Path, box: list[int] | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mag = np.clip(diff_rgb.max(axis=-1).astype(np.float32) * 4.0, 0, 255).astype(np.uint8)
    vis = np.zeros((*mag.shape, 3), dtype=np.uint8)
    vis[..., 0] = mag
    vis[..., 1] = np.clip(mag.astype(np.int32) // 2, 0, 255).astype(np.uint8)
    if box is not None:
        x, y, w, h = box
        h_img, w_img = mag.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w_img - 1, x + w - 1), min(h_img - 1, y + h - 1)
        vis[y0, x0 : x1 + 1] = (0, 255, 128)
        vis[y1, x0 : x1 + 1] = (0, 255, 128)
        vis[y0 : y1 + 1, x0] = (0, 255, 128)
        vis[y0 : y1 + 1, x1] = (0, 255, 128)
    Image.fromarray(vis, mode="RGB").save(out_path)


def _measure_video_frames(
    noop_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    frame_map: dict[int, dict[str, Any]],
    *,
    pixel_diff_floor: float = 18.0,
) -> list[dict[str, Any]]:
    """Measure per-frame visual metrics comparing rendered video against same-pipeline no-op baseline."""
    n_frames, height, width, _ = noop_rgb.shape
    metrics: list[dict[str, Any]] = []
    for k in range(n_frames):
        diff_rgb = np.abs(cand_rgb[k].astype(np.float32) - noop_rgb[k].astype(np.float32))
        diff_max = diff_rgb.max(axis=-1)  # (H, W)
        noop_luma = _rgb_to_luma(noop_rgb[k])
        cand_luma = _rgb_to_luma(cand_rgb[k])

        if k in frame_map:
            x, y, w, h = frame_map[k]["outputBox"]
            inside = np.zeros((height, width), dtype=bool)
            inside[y : y + h, x : x + w] = True

            y0_h = max(0, y - HALO_MARGIN_PX)
            y1_h = min(height, y + h + HALO_MARGIN_PX)
            x0_h = max(0, x - HALO_MARGIN_PX)
            x1_h = min(width, x + w + HALO_MARGIN_PX)
            dilated = np.zeros((height, width), dtype=bool)
            dilated[y0_h:y1_h, x0_h:x1_h] = True
            halo_ring = dilated & ~inside
            far_outside = ~dilated

            glyph_mask = inside & (noop_luma > BRIGHT_LUMA_THRESHOLD)
            bright_before = int(glyph_mask.sum())
            bright_after = int((cand_luma[inside] > BRIGHT_LUMA_THRESHOLD).sum())
            residual_glyph_ratio = (
                float((cand_luma[glyph_mask] > RESIDUAL_LUMA_THRESHOLD).mean()) if bright_before > 0 else 0.0
            )

            out_changed_mask = far_outside & (diff_max > pixel_diff_floor)
            out_changed_px = int(out_changed_mask.sum())
            out_block_max, out_block_box = _max_block_mean(diff_max, far_outside)
            out_bbox = _localized_bbox(diff_max, far_outside, pixel_diff_floor, peak_box=out_block_box)

            ring_mean = float(diff_max[halo_ring].mean()) if halo_ring.any() else 0.0
            ring_p95 = float(np.percentile(diff_max[halo_ring], 95)) if halo_ring.any() else 0.0
            ring_max = float(diff_max[halo_ring].max()) if halo_ring.any() else 0.0

            metrics.append(
                {
                    "frame": k,
                    "targeted": True,
                    "sourceFrame": frame_map[k]["sourceFrame"],
                    "outputBox": [x, y, w, h],
                    "brightBefore": bright_before,
                    "brightAfter": bright_after,
                    "residualGlyphRatio": round(residual_glyph_ratio, 4),
                    "outsideChangedPixels": out_changed_px,
                    "outsideMaxBlockDiff": round(out_block_max, 3),
                    "outsideMaxBlockBox": out_block_box,
                    "outsideLocalized": out_bbox,
                    "boundaryRingMeanDiff": round(ring_mean, 3),
                    "boundaryRingP95Diff": round(ring_p95, 3),
                    "boundaryRingMaxDiff": round(ring_max, 3),
                    "exactPixelDiffCount": int((diff_max > 0).sum()),
                }
            )
        else:
            changed_mask = diff_max > pixel_diff_floor
            changed_px = int(changed_mask.sum())
            block_max, block_box = _max_block_mean(diff_max, None)
            bbox = _localized_bbox(diff_max, np.ones_like(changed_mask), pixel_diff_floor, peak_box=block_box)
            metrics.append(
                {
                    "frame": k,
                    "targeted": False,
                    "changedPixels": changed_px,
                    "maxBlockDiff": round(block_max, 3),
                    "maxBlockBox": block_box,
                    "localized": bbox,
                    "meanFrameDiff": round(float(diff_max.mean()), 4),
                    "exactPixelDiffCount": int((diff_max > 0).sum()),
                }
            )
    return metrics


def _estimate_delay_ms(ref: np.ndarray, cand: np.ndarray, sample_rate: int = AUDIO_RATE, max_lag_ms: float = 250.0) -> tuple[float, float]:
    """Estimate lag (ms) where cand(t) ≈ ref(t - delay) via FFT cross-correlation.

    Positive delay means `cand` is delayed (occurs later in time) relative to `ref`.
    Returns `(delay_ms, peak_corr)`.
    """
    n = min(len(ref), len(cand))
    if n < 64:
        return 0.0, 0.0
    a = ref[:n].astype(np.float64)
    b = cand[:n].astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    norm = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
    if norm < 1e-12:
        return 0.0, 1.0
    fft_len = 1 << (2 * n - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(b, fft_len) * np.conj(np.fft.rfft(a, fft_len)), fft_len)
    max_lag = min(n - 1, int(round((max_lag_ms / 1000.0) * sample_rate)))
    pos = cc[: max_lag + 1]
    neg = cc[fft_len - max_lag :]
    # Index 0..max_lag => positive lag (cand delayed); negative lags => -max_lag..-1
    lags = np.concatenate([np.arange(-max_lag, 0), np.arange(0, max_lag + 1)])
    vals = np.concatenate([neg, pos]) / norm
    best_idx = int(np.argmax(vals))
    return round(float(lags[best_idx] * 1000.0 / sample_rate), 3), round(float(vals[best_idx]), 4)


def _measure_audio(
    noop_path: Path,
    cand_path: Path,
    noop_probe: dict[str, Any],
    cand_probe: dict[str, Any],
    clip_spans: list[dict[str, Any]],
) -> dict[str, Any]:
    """Measure pre-alignment audio sync, correlation, segmented energy, and drift."""
    a_noop = noop_probe.get("audio")
    a_cand = cand_probe.get("audio")
    if a_noop is None or a_cand is None:
        return {"available": False, "reason": "missing_audio_stream"}

    v_cand = cand_probe.get("video") or {}
    v_dur = float(v_cand.get("duration") or cand_probe.get("format", {}).get("duration") or 0.0)
    a_dur_cand = float(a_cand.get("duration") or 0.0)
    a_dur_noop = float(a_noop.get("duration") or 0.0)
    a_start_cand = float(a_cand.get("start_time") or 0.0)
    a_start_noop = float(a_noop.get("start_time") or 0.0)

    pcm_noop = decode_audio_pcm(noop_path, AUDIO_RATE)
    pcm_cand = decode_audio_pcm(cand_path, AUDIO_RATE)
    n = min(len(pcm_noop), len(pcm_cand))
    if n < AUDIO_RATE // 10:
        return {"available": False, "reason": "audio_too_short"}

    ref = pcm_noop[:n].astype(np.float64)
    dst = pcm_cand[:n].astype(np.float64)
    denom = math.sqrt(float(np.dot(ref, ref) * np.dot(dst, dst)))
    unaligned_corr = float(np.dot(ref, dst) / denom) if denom > 1e-12 else 0.0

    # 50ms segmented RMS energy comparison BEFORE alignment.
    win = int(0.050 * AUDIO_RATE)
    seg_diffs: list[float] = []
    failing_segments: list[dict[str, Any]] = []
    for idx in range(0, n - win + 1, win):
        rms_ref = math.sqrt(float(np.mean(ref[idx : idx + win] ** 2)))
        rms_dst = math.sqrt(float(np.mean(dst[idx : idx + win] ** 2)))
        diff = abs(rms_dst - rms_ref)
        seg_diffs.append(diff)
        failing_segments.append({"tStart": round(idx / AUDIO_RATE, 3), "rmsDiff": round(diff, 5)})

    per_clip: dict[str, dict[str, Any]] = {}
    for span in clip_spans:
        s0 = int(round(span["start"] * AUDIO_RATE))
        s1 = min(n, int(round(span["end"] * AUDIO_RATE)))
        if s1 - s0 < 64:
            continue
        c_ref = ref[s0:s1]
        c_dst = dst[s0:s1]
        c_denom = math.sqrt(float(np.dot(c_ref, c_ref) * np.dot(c_dst, c_dst)))
        c_corr = float(np.dot(c_ref, c_dst) / c_denom) if c_denom > 1e-12 else 0.0
        c_delay_ms, c_peak_corr = _estimate_delay_ms(c_ref, c_dst, AUDIO_RATE)
        # Segment RMS max diff inside this clip.
        c_seg_max = 0.0
        for idx in range(0, len(c_ref) - win + 1, win):
            d = abs(
                math.sqrt(float(np.mean(c_dst[idx : idx + win] ** 2)))
                - math.sqrt(float(np.mean(c_ref[idx : idx + win] ** 2)))
            )
            if d > c_seg_max:
                c_seg_max = d
        per_clip[span["clipId"]] = {
            "unalignedCorrelation": round(c_corr, 4),
            "measuredDelayMs": c_delay_ms,
            "alignedPeakCorrelation": c_peak_corr,
            "maxSegmentRmsDiff": round(c_seg_max, 5),
        }

    global_delay_ms, global_peak_corr = _estimate_delay_ms(ref, dst, AUDIO_RATE)
    clip_delays = [v["measuredDelayMs"] for v in per_clip.values()]
    drift_ms = round(max(clip_delays) - min(clip_delays), 3) if len(clip_delays) >= 2 else 0.0
    max_abs_clip_delay = max((abs(d) for d in clip_delays), default=abs(global_delay_ms))

    return {
        "available": True,
        "codec": a_cand.get("codec_name"),
        "sampleRate": int(a_cand.get("sample_rate") or 0),
        "channels": int(a_cand.get("channels") or 0),
        "startTimeDiffMs": round((a_start_cand - a_start_noop) * 1000.0, 3),
        "durationDiffVsNoopMs": round((a_dur_cand - a_dur_noop) * 1000.0, 3),
        "avDurationDiffMs": round((a_dur_cand - v_dur) * 1000.0, 3),
        "unalignedCorrelation": round(unaligned_corr, 4),
        "globalMeasuredDelayMs": global_delay_ms,
        "globalAlignedPeakCorrelation": global_peak_corr,
        "maxAbsClipDelayMs": round(max_abs_clip_delay, 3),
        "driftMs": drift_ms,
        "maxSegmentRmsDiff": round(max(seg_diffs) if seg_diffs else 0.0, 5),
        "meanSegmentRmsDiff": round(float(np.mean(seg_diffs)) if seg_diffs else 0.0, 5),
        "perClip": per_clip,
        "topEnergyDiffSegments": sorted(failing_segments, key=lambda x: x["rmsDiff"], reverse=True)[:5],
    }


def calibrate_thresholds(
    *,
    timeline_data: dict[str, Any],
    selection: dict[str, Any],
    noop_mp4: Path,
    clean_edit_mp4: Path,
    trajectory: str,
    seed: int,
) -> dict[str, Any]:
    """Estimate compression & boundary noise on an independent calibration trajectory and freeze thresholds."""
    noop_probe = probe_media(noop_mp4)
    edit_probe = probe_media(clean_edit_mp4)
    mapping = map_selection_to_output_frames(timeline_data, selection, rendered_pts=edit_probe["pts"])
    if mapping["status"] != "ok":
        raise RuntimeError(f"calibration_mapping_failed:{mapping}")

    width, height = mapping["canvasSize"]
    noop_rgb = decode_video_rgb(noop_mp4, width, height)
    edit_rgb = decode_video_rgb(clean_edit_mp4, width, height)
    metrics = _measure_video_frames(noop_rgb, edit_rgb, mapping["frameMap"])
    audio = _measure_audio(noop_mp4, clean_edit_mp4, noop_probe, edit_probe, mapping["clipSpans"])
    if not audio.get("available"):
        raise RuntimeError(f"calibration_audio_failed:{audio}")

    non_target = [m for m in metrics if not m["targeted"]]
    target = [m for m in metrics if m["targeted"]]

    obs = {
        "nonTargetMaxBlockDiff": max((m["maxBlockDiff"] for m in non_target), default=0.0),
        "nonTargetMaxChangedPixels": max((m["changedPixels"] for m in non_target), default=0),
        "nonTargetExactPixelDiffFrames": sum(1 for m in non_target if m["exactPixelDiffCount"] > 0),
        "targetMaxBrightAfter": max((m["brightAfter"] for m in target), default=0),
        "targetMaxResidualGlyphRatio": max((m["residualGlyphRatio"] for m in target), default=0.0),
        "targetMaxOutsideBlockDiff": max((m["outsideMaxBlockDiff"] for m in target), default=0.0),
        "targetMaxOutsideChangedPixels": max((m["outsideChangedPixels"] for m in target), default=0),
        "targetMaxBoundaryRingMeanDiff": max((m["boundaryRingMeanDiff"] for m in target), default=0.0),
        "targetMaxBoundaryRingP95Diff": max((m["boundaryRingP95Diff"] for m in target), default=0.0),
        "audioMinClipUnalignedCorr": min((v["unalignedCorrelation"] for v in audio["perClip"].values()), default=1.0),
        "audioMaxAbsClipDelayMs": audio["maxAbsClipDelayMs"],
        "audioMaxSegmentRmsDiff": audio["maxSegmentRmsDiff"],
        "audioDurationDiffVsNoopMs": abs(audio["durationDiffVsNoopMs"]),
    }

    # Freeze thresholds with explicit, documented margins strictly from calibration observations.
    thresholds = {
        "pixelDiffFloor": 18.0,
        "maxNonTargetBlockDiff": round(max(12.0, obs["nonTargetMaxBlockDiff"] * 2.5 + 4.0), 3),
        "maxNonTargetChangedPixels": max(40, int(obs["nonTargetMaxChangedPixels"] * 3 + 20)),
        "maxBrightPixelsAfter": max(5, int(obs["targetMaxBrightAfter"] * 2 + 5)),
        "maxResidualGlyphRatio": round(max(0.05, obs["targetMaxResidualGlyphRatio"] * 2.0 + 0.03), 4),
        "maxOutsideBlockDiff": round(max(12.0, obs["targetMaxOutsideBlockDiff"] * 2.5 + 4.0), 3),
        "maxOutsideChangedPixels": max(40, int(obs["targetMaxOutsideChangedPixels"] * 3 + 20)),
        "maxBoundaryRingMeanDiff": round(max(8.0, obs["targetMaxBoundaryRingMeanDiff"] * 2.5 + 3.0), 3),
        "maxBoundaryRingP95Diff": round(max(20.0, obs["targetMaxBoundaryRingP95Diff"] * 2.5 + 6.0), 3),
        "minClipUnalignedCorrelation": round(min(0.85, max(0.5, obs["audioMinClipUnalignedCorr"] - 0.12)), 4),
        "maxAudioDelayMs": round(max(15.0, obs["audioMaxAbsClipDelayMs"] * 3.0 + 10.0), 3),
        "maxAudioSegmentRmsDiff": round(max(0.015, obs["audioMaxSegmentRmsDiff"] * 3.0 + 0.008), 5),
        "maxAudioDurationDiffMs": round(max(60.0, obs["audioDurationDiffVsNoopMs"] * 2.0 + 40.0), 3),
    }

    body = {
        "schemaVersion": 1,
        "evaluatorVersion": EVALUATOR_VERSION,
        "calibrationTrajectory": trajectory,
        "seed": seed,
        "noopSha256": sha256_file(noop_mp4),
        "cleanEditSha256": sha256_file(clean_edit_mp4),
        "rawObservations": obs,
        "thresholds": thresholds,
    }
    return {**body, "calibrationDigest": canonical_digest(body)}


def evaluate_naive_uncalibrated(
    *,
    timeline_data: dict[str, Any],
    selection: dict[str, Any],
    noop_mp4: Path,
    delivered_mp4: Path,
) -> dict[str, Any]:
    """Pre-calibration zero-tolerance check (M1-style exact equality on re-encoded video)."""
    probe = probe_media(delivered_mp4)
    mapping = map_selection_to_output_frames(timeline_data, selection, rendered_pts=probe["pts"])
    if mapping["status"] != "ok":
        return {"status": "unknown", "reason": mapping["reason"]}
    w, h = mapping["canvasSize"]
    noop_rgb = decode_video_rgb(noop_mp4, w, h)
    cand_rgb = decode_video_rgb(delivered_mp4, w, h)
    non_target_diff_frames = []
    for k in range(len(noop_rgb)):
        if k not in mapping["frameMap"] and not np.array_equal(noop_rgb[k], cand_rgb[k]):
            non_target_diff_frames.append(k)
    return {
        "status": "fail" if non_target_diff_frames else "pass",
        "nonTargetExactDiffFrameCount": len(non_target_diff_frames),
        "sampleFrames": non_target_diff_frames[:10],
    }


def evaluate_delivery(
    *,
    case_id: str,
    timeline_data: dict[str, Any] | None,
    selection: dict[str, Any] | None,
    calibration: dict[str, Any],
    noop_mp4: Path | None,
    delivered_mp4: Path | None,
    project_review: dict[str, Any] | None,
    version_evidence: dict[str, Any] | None,
    error_map_dir: Path | None = None,
) -> dict[str, Any]:
    """Independently score a delivered MP4 across project, video, audio, and version layers."""
    th = calibration["thresholds"]

    # --- Layer 1: Project references ---
    if project_review is None or "status" not in project_review:
        project_layer = {"status": "unknown", "reason": "missing_project_review", "findings": []}
    else:
        project_layer = {
            "status": project_review["status"],
            "reason": project_review.get("reason"),
            "observedRevision": project_review.get("observedRevision"),
            "expectedRevision": project_review.get("expectedRevision"),
            "findings": [
                {"clipId": f.get("clipId"), "status": f.get("status"), "reason": f.get("reason")}
                for f in project_review.get("findings", [])
            ],
        }

    # --- Layer 4: Version & provenance ---
    if version_evidence is None:
        version_layer = {"status": "unknown", "reason": "missing_version_evidence"}
    else:
        v_status = version_evidence.get("status")
        if v_status in ("pass", "fail", "unknown"):
            version_layer = dict(version_evidence)
        else:
            issues: list[str] = []
            if version_evidence.get("conflictDetected"):
                issues.append("revision_conflict_blocked_stale_publish")
            if version_evidence.get("expectedEditorRevision") is not None and version_evidence.get("observedEditorRevision") is not None:
                if version_evidence["expectedEditorRevision"] != version_evidence["observedEditorRevision"]:
                    issues.append("editor_revision_mismatch")
            if version_evidence.get("provenanceVerified") is False:
                issues.append("provenance_mismatch")
            if version_evidence.get("expectedDeliveredSha256") and version_evidence.get("deliveredSha256"):
                if version_evidence["expectedDeliveredSha256"] != version_evidence["deliveredSha256"]:
                    issues.append("delivered_file_hash_mismatch")
            if issues:
                version_layer = {**version_evidence, "status": "fail", "reason": issues[0], "issues": issues}
            elif version_evidence.get("entryPoint") and version_evidence.get("deliveredSha256"):
                version_layer = {**version_evidence, "status": "pass", "reason": "version_and_provenance_verified", "issues": []}
            else:
                version_layer = {**version_evidence, "status": "unknown", "reason": "incomplete_version_evidence", "issues": []}

    # --- Layer 2 & 3: Independent Video + Audio checks ---
    video_layer: dict[str, Any]
    audio_layer: dict[str, Any]
    mapping_report: dict[str, Any] | None = None

    if selection is None or timeline_data is None:
        video_layer = {"status": "unknown", "reason": "missing_frozen_selection"}
        audio_layer = {"status": "unknown", "reason": "missing_frozen_selection"}
    elif delivered_mp4 is None or not delivered_mp4.exists() or noop_mp4 is None or not noop_mp4.exists():
        video_layer = {"status": "unknown", "reason": "missing_media_file"}
        audio_layer = {"status": "unknown", "reason": "missing_media_file"}
    else:
        try:
            noop_probe = probe_media(noop_mp4)
            cand_probe = probe_media(delivered_mp4)
        except Exception as exc:
            video_layer = {"status": "unknown", "reason": f"unreadable_media:{exc}"}
            audio_layer = {"status": "unknown", "reason": f"unreadable_media:{exc}"}
        else:
            mapping_report = map_selection_to_output_frames(
                timeline_data, selection, rendered_pts=cand_probe["pts"]
            )
            if mapping_report["status"] != "ok":
                video_layer = {
                    "status": "unknown",
                    "reason": mapping_report["reason"],
                    "mapping": mapping_report,
                }
                audio_layer = {
                    "status": "unknown",
                    "reason": mapping_report["reason"],
                }
            else:
                v_meta = cand_probe.get("video") or {}
                w, h = mapping_report["canvasSize"]
                if int(v_meta.get("width") or 0) != w or int(v_meta.get("height") or 0) != h:
                    video_layer = {
                        "status": "fail",
                        "reason": "dimension_mismatch",
                        "expectedSize": [w, h],
                        "observedSize": [v_meta.get("width"), v_meta.get("height")],
                    }
                else:
                    noop_rgb = decode_video_rgb(noop_mp4, w, h)
                    cand_rgb = decode_video_rgb(delivered_mp4, w, h)
                    if noop_rgb.shape != cand_rgb.shape:
                        video_layer = {
                            "status": "fail",
                            "reason": "frame_shape_mismatch",
                            "noopShape": list(noop_rgb.shape),
                            "deliveredShape": list(cand_rgb.shape),
                        }
                    else:
                        frame_metrics = _measure_video_frames(
                            noop_rgb, cand_rgb, mapping_report["frameMap"], pixel_diff_floor=th["pixelDiffFloor"]
                        )
                        residual_frames: list[int] = []
                        outside_time_frames: list[int] = []
                        outside_box_frames: list[int] = []
                        flicker_frames: list[int] = []
                        localized_defects: list[dict[str, Any]] = []
                        error_maps: list[str] = []

                        for m in frame_metrics:
                            k = m["frame"]
                            failed_kinds: list[str] = []
                            if m["targeted"]:
                                if (
                                    m["brightAfter"] > th["maxBrightPixelsAfter"]
                                    or m["residualGlyphRatio"] > th["maxResidualGlyphRatio"]
                                ):
                                    residual_frames.append(k)
                                    failed_kinds.append("residual_text")
                                if (
                                    m["outsideMaxBlockDiff"] > th["maxOutsideBlockDiff"]
                                    or m["outsideChangedPixels"] > th["maxOutsideChangedPixels"]
                                ):
                                    outside_box_frames.append(k)
                                    failed_kinds.append("outside_spatial_box")
                                    localized_defects.append(
                                        {
                                            "frame": k,
                                            "kind": "outside_spatial_box",
                                            "region": m["outsideLocalized"],
                                            "maxBlockDiff": m["outsideMaxBlockDiff"],
                                            "changedPixels": m["outsideChangedPixels"],
                                        }
                                    )
                                if (
                                    m["boundaryRingMeanDiff"] > th["maxBoundaryRingMeanDiff"]
                                    or m["boundaryRingP95Diff"] > th["maxBoundaryRingP95Diff"]
                                ):
                                    flicker_frames.append(k)
                                    failed_kinds.append("boundary_flicker")
                            else:
                                if (
                                    m["maxBlockDiff"] > th["maxNonTargetBlockDiff"]
                                    or m["changedPixels"] > th["maxNonTargetChangedPixels"]
                                ):
                                    outside_time_frames.append(k)
                                    failed_kinds.append("outside_time_window")
                                    localized_defects.append(
                                        {
                                            "frame": k,
                                            "kind": "outside_time_window",
                                            "region": m["localized"],
                                            "maxBlockDiff": m["maxBlockDiff"],
                                            "changedPixels": m["changedPixels"],
                                        }
                                    )
                            if failed_kinds and error_map_dir is not None:
                                diff_rgb = np.abs(cand_rgb[k].astype(np.float32) - noop_rgb[k].astype(np.float32))
                                box = m.get("outputBox") if m["targeted"] else (m.get("localized") or {}).get("box")
                                out_png = error_map_dir / f"{case_id}_frame_{k:03d}_{'_'.join(failed_kinds)}.png"
                                _save_error_map(diff_rgb, out_png, box=box)
                                error_maps.append(str(out_png))

                        failure_reasons: list[str] = []
                        if residual_frames:
                            failure_reasons.append("residual_text")
                        if outside_time_frames:
                            failure_reasons.append("outside_time_window")
                        if outside_box_frames:
                            failure_reasons.append("outside_spatial_box")
                        if flicker_frames:
                            failure_reasons.append("boundary_flicker")

                        # Key boundary summary (frames 31, 32, 39, 40 when present).
                        key_frames = {
                            str(m["frame"]): m
                            for m in frame_metrics
                            if m["frame"] in (31, 32, 36, 39, 40)
                        }
                        video_layer = {
                            "status": "fail" if failure_reasons else "pass",
                            "reason": failure_reasons[0] if failure_reasons else "video_verified",
                            "failureKinds": failure_reasons,
                            "totalFrames": len(frame_metrics),
                            "authorizedFrames": sorted(mapping_report["frameMap"].keys()),
                            "residualTextFrames": residual_frames,
                            "outsideTimeWindowFrames": outside_time_frames,
                            "outsideSpatialBoxFrames": outside_box_frames,
                            "boundaryFlickerFrames": flicker_frames,
                            "localizedDefects": localized_defects,
                            "errorMaps": error_maps,
                            "keyBoundaryFrames": key_frames,
                        }

                # Layer 3: Audio
                audio_metrics = _measure_audio(
                    noop_mp4, delivered_mp4, noop_probe, cand_probe, mapping_report["clipSpans"]
                )
                if not audio_metrics.get("available"):
                    audio_layer = {"status": "unknown", "reason": audio_metrics.get("reason", "audio_unavailable")}
                else:
                    audio_issues: list[str] = []
                    if audio_metrics["maxAbsClipDelayMs"] > th["maxAudioDelayMs"]:
                        audio_issues.append("audio_sync_delay")
                    min_clip_corr = min(
                        (v["unalignedCorrelation"] for v in audio_metrics["perClip"].values()),
                        default=audio_metrics["unalignedCorrelation"],
                    )
                    if min_clip_corr < th["minClipUnalignedCorrelation"]:
                        audio_issues.append("audio_waveform_mismatch")
                    if audio_metrics["maxSegmentRmsDiff"] > th["maxAudioSegmentRmsDiff"]:
                        audio_issues.append("audio_segment_energy_mismatch")
                    if abs(audio_metrics["durationDiffVsNoopMs"]) > th["maxAudioDurationDiffMs"]:
                        audio_issues.append("audio_duration_drift")
                    audio_layer = {
                        **audio_metrics,
                        "status": "fail" if audio_issues else "pass",
                        "reason": audio_issues[0] if audio_issues else "audio_verified",
                        "issues": audio_issues,
                    }

    layers = {
        "project": project_layer,
        "video": video_layer,
        "audio": audio_layer,
        "version": version_layer,
    }
    statuses = [layer["status"] for layer in layers.values()]
    if "fail" in statuses:
        overall = "fail"
    elif "unknown" in statuses:
        overall = "unknown"
    else:
        overall = "pass"

    failing_layers = [name for name, layer in layers.items() if layer["status"] == "fail"]
    unknown_layers = [name for name, layer in layers.items() if layer["status"] == "unknown"]

    if overall == "pass":
        action_hint = "deliver"
    elif "version" in failing_layers and version_layer.get("conflictDetected"):
        action_hint = "reread_project_after_user_conflict"
    elif "version" in failing_layers and video_layer.get("status") == "fail":
        action_hint = "reject_stale_deliverable_and_fetch_current_render"
    elif "video" in failing_layers:
        action_hint = "diagnose_and_repair_visual_frames"
    elif "audio" in failing_layers:
        action_hint = "diagnose_and_repair_audio_sync"
    elif "project" in failing_layers:
        action_hint = "rebind_or_inspect_project_references"
    else:
        action_hint = "halt_and_collect_missing_evidence"

    m3_minimal_evidence = {
        "actionHint": action_hint,
        "failingLayers": failing_layers,
        "unknownLayers": unknown_layers,
        "residualTextFrames": video_layer.get("residualTextFrames", []),
        "outsideTimeWindowFrames": video_layer.get("outsideTimeWindowFrames", []),
        "outsideSpatialBoxFrames": video_layer.get("outsideSpatialBoxFrames", []),
        "localizedDefects": video_layer.get("localizedDefects", []),
        "measuredPerClipAudioDelayMs": {
            cid: info["measuredDelayMs"] for cid, info in (audio_layer.get("perClip") or {}).items()
        },
        "versionReason": version_layer.get("reason"),
        "projectReason": project_layer.get("reason"),
    }

    return {
        "caseId": case_id,
        "evaluatorVersion": EVALUATOR_VERSION,
        "calibrationDigest": calibration.get("calibrationDigest"),
        "overall": overall,
        "deliverable": overall == "pass",
        "layers": layers,
        "m3MinimalEvidence": m3_minimal_evidence,
    }
