"""Unit tests for M2.1 frame/pixel selection mapping and deterministic fixture generation."""
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.append(str(SCRIPTS_DIR))

from local_edit_m2.fixtures import (  # noqa: E402
    CLIP_FRAMES,
    FPS,
    HEIGHT,
    REF_MARKER_BOX,
    WIDTH,
    erase_clip_frames,
    generate_fixture_suite,
    render_clip_frames,
    tamper_ref_marker,
    trajectory_box,
    verify_lossless_candidate,
)
from local_edit_m2.mapping import (  # noqa: E402
    Box,
    build_frozen_selection,
    map_selection_to_output_frames,
    project_box_contain,
)

pytestmark = [pytest.mark.cpu, pytest.mark.requires_ffmpeg]


def _timeline(clips, *, fps=24, width=640, height=360):
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "tracks": [{"id": "visual", "kind": "visual", "title": "Visual", "clips": clips}],
    }


def _clip(clip_id, *, asset_id="asset-1", in_point=0.0, out_point=1.0, speed=1.0):
    return {
        "id": clip_id,
        "resource": {"title": clip_id, "asset": {"assetId": asset_id, "kind": "video", "revision": 1, "fingerprint": "sha256:" + "a" * 64}},
        "inPoint": in_point,
        "outPoint": out_point,
        "speed": speed,
    }


def _target(clip_id, local_range, *, boxes=None, source_fps=24, source_w=640, source_h=360, mode="cfr"):
    start, end = local_range
    if boxes is None:
        boxes = {str(f): {"box": [100 + f, 120, 120, 40]} for f in range(start, end)}
    return {
        "clipId": clip_id,
        "sourceWidth": source_w,
        "sourceHeight": source_h,
        "sourceFps": source_fps,
        "sourceFrameRateMode": mode,
        "localFrameRange": [start, end],
        "frameRegions": boxes,
    }


def test_standard_three_clip_mapping_uses_general_timestamps_not_hardcoded_offset():
    tl = _timeline([_clip("head", asset_id="a1"), _clip("middle", asset_id="a2"), _clip("tail", asset_id="a3")])
    boxes = {str(f): {"box": trajectory_box("traj_main", f).as_list()} for f in range(8, 16)}
    sel = build_frozen_selection(
        request_id=str(uuid4()),
        user_prompt="Only erase middle local frames [8, 16)",
        project_id=str(uuid4()),
        editor_id=str(uuid4()),
        base_revision=1,
        timeline_data=tl,
        targets=[_target("middle", (8, 16), boxes=boxes)],
    )
    mapped = map_selection_to_output_frames(tl, sel)
    assert mapped["status"] == "ok" and mapped["canRecommendWriteback"] is True
    assert mapped["totalOutputFrames"] == 72
    assert sorted(mapped["frameMap"].keys()) == list(range(32, 40))
    assert 31 not in mapped["frameMap"] and 40 not in mapped["frameMap"]
    assert mapped["frameMap"][32]["sourceFrame"] == 8
    assert mapped["frameMap"][39]["sourceFrame"] == 15
    assert mapped["frameMap"][32]["outputBox"] == trajectory_box("traj_main", 8).as_list()


def test_duplicate_asset_occurrence_targets_only_authorized_clip_id():
    # Same assetId appears twice with identical trim; only the second occurrence is targeted.
    tl = _timeline([_clip("first_occ", asset_id="shared-asset"), _clip("second_occ", asset_id="shared-asset")])
    sel = build_frozen_selection(
        request_id=str(uuid4()),
        user_prompt="Only edit second_occ [4, 8)",
        project_id=str(uuid4()),
        editor_id=str(uuid4()),
        base_revision=1,
        timeline_data=tl,
        targets=[_target("second_occ", (4, 8))],
    )
    mapped = map_selection_to_output_frames(tl, sel)
    assert mapped["status"] == "ok"
    assert sorted(mapped["frameMap"].keys()) == [28, 29, 30, 31]
    assert all(entry["clipId"] == "second_occ" for entry in mapped["frameMap"].values())
    assert [s["targeted"] for s in mapped["clipSpans"]] == [False, True]


def test_nonzero_inpoint_and_double_speed_mapping():
    # Clip 0: 0.5s (12 frames). Clip 1: inPoint=0.5 (frame 12), outPoint=1.5 (frame 36), speed=2.0 -> 0.5s (12 frames).
    # Output frames for clip 1 are [12, 24).
    # Frame 12 -> source_time = 0.5 -> source_frame = 12.
    # Frame 14 -> source_time = 0.5 + (2/24)*2 = 0.6667 -> source_frame = 16.
    # Frame 15 -> source_frame = 18.
    # Frame 16 -> source_frame = 20 (outside [16, 20)).
    tl = _timeline([
        _clip("intro", asset_id="a1", in_point=0.0, out_point=0.5, speed=1.0),
        _clip("fast", asset_id="a2", in_point=0.5, out_point=1.5, speed=2.0),
    ])
    sel = build_frozen_selection(
        request_id=str(uuid4()),
        user_prompt="Fast clip local [16, 20)",
        project_id=str(uuid4()),
        editor_id=str(uuid4()),
        base_revision=1,
        timeline_data=tl,
        targets=[_target("fast", (16, 20))],
    )
    mapped = map_selection_to_output_frames(tl, sel)
    assert mapped["status"] == "ok"
    assert sorted(mapped["frameMap"].keys()) == [14, 15]
    assert [mapped["frameMap"][k]["sourceFrame"] for k in (14, 15)] == [16, 18]


def test_cross_cutpoint_never_bleeds_into_adjacent_clip_and_records_warning():
    # Clip `middle` is trimmed to [0.25, 0.75) -> source frames [6, 18), output frames [12, 24).
    # Requesting local [14, 22) crosses the outPoint cutpoint at frame 18.
    tl = _timeline([
        _clip("head", asset_id="a1", in_point=0.0, out_point=0.5),
        _clip("middle", asset_id="a2", in_point=0.25, out_point=0.75),
        _clip("tail", asset_id="a3", in_point=0.0, out_point=0.5),
    ])
    sel = build_frozen_selection(
        request_id=str(uuid4()),
        user_prompt="Cross cutpoint test",
        project_id=str(uuid4()),
        editor_id=str(uuid4()),
        base_revision=1,
        timeline_data=tl,
        targets=[_target("middle", (14, 22))],
    )
    mapped = map_selection_to_output_frames(tl, sel)
    assert mapped["status"] == "ok"
    # Output frames [20, 24) correspond to source frames 14, 15, 16, 17; NEVER bleed into tail [24, 36)!
    assert sorted(mapped["frameMap"].keys()) == [20, 21, 22, 23]
    assert all(entry["clipId"] == "middle" for entry in mapped["frameMap"].values())
    assert mapped["warnings"] and mapped["warnings"][0]["code"] == "crosses_cutpoint"
    assert mapped["warnings"][0]["droppedAfterOutPoint"] == [18, 19, 20, 21]


def test_empty_range_outside_window_missing_region_and_unsupported_timebase_stop_writeback():
    tl = _timeline([_clip("middle", asset_id="a2", in_point=0.5, out_point=1.0)])

    # 1. Empty local range [8, 8)
    empty_sel = build_frozen_selection(
        request_id=str(uuid4()), user_prompt="empty", project_id=str(uuid4()), editor_id=str(uuid4()),
        base_revision=1, timeline_data=tl, targets=[_target("middle", (8, 8), boxes={"8": {"box": [10, 10, 20, 20]}})],
    )
    res_empty = map_selection_to_output_frames(tl, empty_sel)
    assert res_empty["status"] == "unknown" and res_empty["reason"] == "empty_target_range"
    assert res_empty["canRecommendWriteback"] is False

    # 2. Target completely before inPoint=0.5 (frame 12)
    outside_sel = build_frozen_selection(
        request_id=str(uuid4()), user_prompt="outside", project_id=str(uuid4()), editor_id=str(uuid4()),
        base_revision=1, timeline_data=tl, targets=[_target("middle", (4, 8))],
    )
    res_outside = map_selection_to_output_frames(tl, outside_sel)
    assert res_outside["status"] == "unknown" and res_outside["reason"] == "target_outside_clip_window"
    assert res_outside["canRecommendWriteback"] is False

    # 3. Missing per-frame spatial region for a mapped source frame
    partial_boxes = {str(f): {"box": [100, 120, 80, 40]} for f in range(12, 15)}  # frame 15 missing
    missing_sel = build_frozen_selection(
        request_id=str(uuid4()), user_prompt="missing region", project_id=str(uuid4()), editor_id=str(uuid4()),
        base_revision=1, timeline_data=tl, targets=[_target("middle", (12, 16), boxes=partial_boxes)],
    )
    res_missing = map_selection_to_output_frames(tl, missing_sel)
    assert res_missing["status"] == "unknown" and res_missing["reason"] == "missing_frame_region"
    assert res_missing["missingSourceFrame"] == 15

    # 4. Unsupported VFR timebase
    vfr_sel = build_frozen_selection(
        request_id=str(uuid4()), user_prompt="vfr", project_id=str(uuid4()), editor_id=str(uuid4()),
        base_revision=1, timeline_data=tl, targets=[_target("middle", (12, 16), mode="vfr")],
    )
    res_vfr = map_selection_to_output_frames(tl, vfr_sel)
    assert res_vfr["status"] == "unknown" and res_vfr["reason"] == "unsupported_source_timebase"

    # 5. Actual rendered PTS with variable frame interval triggers unsupported_vfr_rendered_pts
    cfr_sel = build_frozen_selection(
        request_id=str(uuid4()), user_prompt="cfr", project_id=str(uuid4()), editor_id=str(uuid4()),
        base_revision=1, timeline_data=tl, targets=[_target("middle", (12, 16))],
    )
    vfr_pts = [i / 24.0 for i in range(12)]
    vfr_pts[5] = vfr_pts[4] + 0.08  # large VFR jump
    res_vfr_pts = map_selection_to_output_frames(tl, cfr_sel, rendered_pts=vfr_pts)
    assert res_vfr_pts["status"] == "unknown" and res_vfr_pts["reason"] == "unsupported_vfr_rendered_pts"


def test_contain_projection_scales_source_box_onto_different_canvas():
    # 320x180 source inside 640x360 canvas => exact 2x scaling, zero letterbox offset.
    projected = project_box_contain(Box(50, 60, 40, 20), 320, 180, 640, 360)
    assert projected == Box(100, 120, 80, 40)


def test_deterministic_executor_lossless_invariants_and_fixture_suite(tmp_path):
    # Verify on lossless intermediate frames BEFORE MP4 encoding.
    mid_src = render_clip_frames("middle", trajectory="traj_main", include_sample=True)
    mid_clean = render_clip_frames("middle", trajectory="traj_main", include_sample=False)
    boxes_a = {f: trajectory_box("traj_main", f) for f in range(8, 16)}

    cand_a = erase_clip_frames(mid_src, boxes_a)
    check_a = verify_lossless_candidate(mid_src, cand_a, mid_clean, boxes_a)
    assert check_a["erasedFrames"] == list(range(8, 16))
    assert check_a["untouchedOutsideExact"] is True
    assert check_a["untouchedNonTargetExact"] is True
    assert check_a["maxBrightInsideAfter"] == 0
    # Bilinear Coons patch on our linear gradient reconstructs clean plate within <= 1 rounding LSB.
    assert check_a["maxInsideErrVsClean"] <= 1.0

    # Case B (extra frame 7) must show outside-window modification on frame 7.
    cand_b = erase_clip_frames(mid_src, {f: trajectory_box("traj_main", f) for f in range(7, 16)})
    check_b = verify_lossless_candidate(mid_src, cand_b, mid_clean, boxes_a)
    assert check_b["untouchedNonTargetExact"] is False
    assert check_b["outsideDiffFrames"] == [7]

    # Case E (tampered REF marker on frame 12) must show outside-box modification on frame 12.
    cand_e = tamper_ref_marker(cand_a, local_frame=12)
    check_e = verify_lossless_candidate(mid_src, cand_e, mid_clean, boxes_a)
    assert check_e["untouchedOutsideExact"] is False
    assert check_e["outsideDiffFrames"] == [12]
    assert REF_MARKER_BOX.as_list() == [512, 24, 96, 44]

    # Generate full MP4 fixture suite and confirm files & manifest.
    manifest = generate_fixture_suite(tmp_path / "suite", trajectory="traj_main")
    assert manifest["fps"] == FPS and manifest["width"] == WIDTH and manifest["height"] == HEIGHT
    assert manifest["losslessChecks"]["A"]["untouchedOutsideExact"] is True
    assert manifest["losslessChecks"]["A"]["maxBrightInsideAfter"] == 0
    assert manifest["losslessChecks"]["B_against_A_scope"]["outsideDiffFrames"] == [7]
    assert manifest["losslessChecks"]["E_against_A_scope"]["outsideDiffFrames"] == [12]
    assert len(manifest["sources"]) == 3
    assert set(manifest["candidates"].keys()) == {"A", "B", "C", "D_stale_full", "E", "F", "fixed_box"}
    for entry in [*manifest["sources"].values(), *manifest["candidates"].values()]:
        assert Path(entry["path"]).stat().st_size > 2000


def _concat_mp4(paths: list[Path], out_path: Path) -> Path:
    from local_edit_m2.fixtures import ffmpeg

    listing = out_path.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in paths), encoding="utf-8")
    # Re-encode through libx264 + aac to simulate a real re-encoding export in pure Python tests.
    ffmpeg(
        "-f", "concat", "-safe", "0", "-i", listing,
        "-vf", "setpts=PTS-STARTPTS", "-af", "asetpts=PTS-STARTPTS",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "0", "-crf", "16", "-threads", "1",
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
        out_path,
    )
    return out_path


def test_independent_evaluator_calibration_and_matrix_a_through_h_plus_heldout_trajectory(tmp_path):
    from local_edit_m2.evaluator import calibrate_thresholds, evaluate_delivery, sha256_file

    def make_sel(manifest, tl):
        return build_frozen_selection(
            request_id=str(uuid4()),
            user_prompt="Only erase middle [8, 16)",
            project_id=str(uuid4()),
            editor_id=str(uuid4()),
            base_revision=1,
            timeline_data=tl,
            targets=[
                _target(
                    "middle",
                    (8, 16),
                    boxes=manifest["authorizedFrameRegions"],
                    source_fps=FPS,
                    source_w=WIDTH,
                    source_h=HEIGHT,
                )
            ],
        )

    tl = _timeline([_clip("head", asset_id="a1"), _clip("middle", asset_id="a2"), _clip("tail", asset_id="a3")])

    # 1. Calibrate on independent traj_cal only.
    cal_m = generate_fixture_suite(tmp_path / "cal", trajectory="traj_cal")
    cal_noop = _concat_mp4([Path(cal_m["sources"][c]["path"]) for c in ("head", "middle", "tail")], tmp_path / "cal_noop.mp4")
    cal_a = _concat_mp4(
        [Path(cal_m["sources"]["head"]["path"]), Path(cal_m["candidates"]["A"]["path"]), Path(cal_m["sources"]["tail"]["path"])],
        tmp_path / "cal_a.mp4",
    )
    cal = calibrate_thresholds(
        timeline_data=tl,
        selection=make_sel(cal_m, tl),
        noop_mp4=cal_noop,
        clean_edit_mp4=cal_a,
        trajectory="traj_cal",
        seed=20261229,
    )

    # 2. Evaluate traj_main A, B, C, D, E, F, H1, H2, fixed_box using frozen calibration.
    main_m = generate_fixture_suite(tmp_path / "main", trajectory="traj_main")
    sel_main = make_sel(main_m, tl)
    main_noop = _concat_mp4([Path(main_m["sources"][c]["path"]) for c in ("head", "middle", "tail")], tmp_path / "main_noop.mp4")
    pass_proj = {"status": "pass", "reason": "references_match", "observedRevision": 2, "expectedRevision": 2, "findings": []}

    def render_case(m, key, name):
        return _concat_mp4(
            [Path(m["sources"]["head"]["path"]), Path(m["candidates"][key]["path"]), Path(m["sources"]["tail"]["path"])],
            tmp_path / f"{name}.mp4",
        )

    def ver_ok(mp4_path):
        return {
            "entryPoint": "direct_renderer",
            "expectedEditorRevision": 2,
            "observedEditorRevision": 2,
            "provenanceVerified": True,
            "deliveredSha256": sha256_file(mp4_path),
        }

    mp4_a = render_case(main_m, "A", "main_A")
    res_a = evaluate_delivery(
        case_id="A", timeline_data=tl, selection=sel_main, calibration=cal,
        noop_mp4=main_noop, delivered_mp4=mp4_a, project_review=pass_proj, version_evidence=ver_ok(mp4_a),
    )
    assert res_a["overall"] == "pass" and res_a["deliverable"] is True

    mp4_b = render_case(main_m, "B", "main_B")
    res_b = evaluate_delivery(
        case_id="B", timeline_data=tl, selection=sel_main, calibration=cal,
        noop_mp4=main_noop, delivered_mp4=mp4_b, project_review=pass_proj, version_evidence=ver_ok(mp4_b),
    )
    assert res_b["overall"] == "fail" and res_b["layers"]["video"]["outsideTimeWindowFrames"] == [31]

    mp4_c = render_case(main_m, "C", "main_C")
    res_c = evaluate_delivery(
        case_id="C", timeline_data=tl, selection=sel_main, calibration=cal,
        noop_mp4=main_noop, delivered_mp4=mp4_c, project_review=pass_proj, version_evidence=ver_ok(mp4_c),
    )
    assert res_c["overall"] == "fail" and res_c["layers"]["video"]["residualTextFrames"] == [39]

    mp4_d = render_case(main_m, "D_stale_full", "main_D")
    res_d = evaluate_delivery(
        case_id="D", timeline_data=tl, selection=sel_main, calibration=cal,
        noop_mp4=main_noop, delivered_mp4=mp4_d, project_review=pass_proj,
        version_evidence={**ver_ok(mp4_d), "provenanceVerified": False, "observedEditorRevision": 1},
    )
    assert res_d["overall"] == "fail"
    assert res_d["layers"]["version"]["status"] == "fail"
    assert res_d["layers"]["video"]["outsideTimeWindowFrames"] == [*range(24, 32), *range(40, 48)]

    mp4_e = render_case(main_m, "E", "main_E")
    res_e = evaluate_delivery(
        case_id="E", timeline_data=tl, selection=sel_main, calibration=cal,
        noop_mp4=main_noop, delivered_mp4=mp4_e, project_review=pass_proj, version_evidence=ver_ok(mp4_e),
    )
    assert res_e["overall"] == "fail" and res_e["layers"]["video"]["outsideSpatialBoxFrames"] == [36]
    defect_box = res_e["layers"]["video"]["localizedDefects"][0]["region"]["box"]
    assert defect_box[0] >= 500 and defect_box[1] <= 40

    mp4_f = render_case(main_m, "F", "main_F")
    res_f = evaluate_delivery(
        case_id="F", timeline_data=tl, selection=sel_main, calibration=cal,
        noop_mp4=main_noop, delivered_mp4=mp4_f, project_review=pass_proj, version_evidence=ver_ok(mp4_f),
    )
    assert res_f["overall"] == "fail"
    assert res_f["layers"]["video"]["status"] == "pass"
    assert res_f["layers"]["audio"]["status"] == "fail"
    assert abs(res_f["layers"]["audio"]["perClip"]["middle"]["measuredDelayMs"] - 100.0) <= 10.0

    # H1 & H2: missing selection & unreadable media must both return unknown.
    res_h1 = evaluate_delivery(
        case_id="H1", timeline_data=tl, selection=None, calibration=cal,
        noop_mp4=main_noop, delivered_mp4=mp4_a, project_review=pass_proj, version_evidence=ver_ok(mp4_a),
    )
    assert res_h1["overall"] == "unknown" and res_h1["deliverable"] is False

    bad_mp4 = tmp_path / "broken.mp4"
    bad_mp4.write_bytes(b"corrupt")
    res_h2 = evaluate_delivery(
        case_id="H2", timeline_data=tl, selection=sel_main, calibration=cal,
        noop_mp4=main_noop, delivered_mp4=bad_mp4, project_review=pass_proj, version_evidence=ver_ok(bad_mp4),
    )
    assert res_h2["overall"] == "unknown" and res_h2["deliverable"] is False

    # Fixed union box negative control must fail outside_spatial_box.
    mp4_fixed = render_case(main_m, "fixed_box", "main_fixed")
    res_fixed = evaluate_delivery(
        case_id="fixed", timeline_data=tl, selection=sel_main, calibration=cal,
        noop_mp4=main_noop, delivered_mp4=mp4_fixed, project_review=pass_proj, version_evidence=ver_ok(mp4_fixed),
    )
    assert res_fixed["overall"] == "fail" and bool(res_fixed["layers"]["video"]["outsideSpatialBoxFrames"])

    # 3. Held-out traj_val re-run A, B, C, D with ZERO threshold changes.
    val_m = generate_fixture_suite(tmp_path / "val", trajectory="traj_val")
    sel_val = make_sel(val_m, tl)
    val_noop = _concat_mp4([Path(val_m["sources"][c]["path"]) for c in ("head", "middle", "tail")], tmp_path / "val_noop.mp4")
    val_a = render_case(val_m, "A", "val_A")
    val_b = render_case(val_m, "B", "val_B")
    val_c = render_case(val_m, "C", "val_C")
    val_d = render_case(val_m, "D_stale_full", "val_D")
    assert evaluate_delivery(
        case_id="val_A", timeline_data=tl, selection=sel_val, calibration=cal,
        noop_mp4=val_noop, delivered_mp4=val_a, project_review=pass_proj, version_evidence=ver_ok(val_a),
    )["overall"] == "pass"
    assert evaluate_delivery(
        case_id="val_B", timeline_data=tl, selection=sel_val, calibration=cal,
        noop_mp4=val_noop, delivered_mp4=val_b, project_review=pass_proj, version_evidence=ver_ok(val_b),
    )["layers"]["video"]["outsideTimeWindowFrames"] == [31]
    assert evaluate_delivery(
        case_id="val_C", timeline_data=tl, selection=sel_val, calibration=cal,
        noop_mp4=val_noop, delivered_mp4=val_c, project_review=pass_proj, version_evidence=ver_ok(val_c),
    )["layers"]["video"]["residualTextFrames"] == [39]
    assert evaluate_delivery(
        case_id="val_D", timeline_data=tl, selection=sel_val, calibration=cal,
        noop_mp4=val_noop, delivered_mp4=val_d, project_review=pass_proj,
        version_evidence={**ver_ok(val_d), "provenanceVerified": False},
    )["layers"]["video"]["outsideTimeWindowFrames"] == [*range(24, 32), *range(40, 48)]
