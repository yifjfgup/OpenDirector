"""M2.3 independent evaluation runner: calibrates on traj_cal, evaluates A-H on traj_main and A-D on held-out traj_val."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.append(str(REPO_ROOT / "scripts"))

from local_edit_m2.evaluator import (  # noqa: E402
    EVALUATOR_VERSION,
    calibrate_thresholds,
    evaluate_delivery,
    evaluate_naive_uncalibrated,
    sha256_file,
)


def _git_info() -> dict[str, Any]:
    def out(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False).stdout.strip()

    return {
        "branch": out("rev-parse", "--abbrev-ref", "HEAD"),
        "headSha": out("rev-parse", "HEAD"),
        "statusShort": out("status", "-sb"),
    }


def _timeline_data_from_request(req: dict[str, Any]) -> dict[str, Any]:
    tl = req["selection"]["timeline"]
    clips = []
    for clip_id in ("head", "middle", "tail"):
        clips.append(
            {
                "id": clip_id,
                "resource": {"title": clip_id, "asset": req["sources"][clip_id]},
                "inPoint": 0.0,
                "outPoint": 1.0,
                "speed": 1.0,
            }
        )
    return {
        "fps": tl["fps"],
        "width": tl["width"],
        "height": tl["height"],
        "tracks": [{"id": "visual", "kind": "visual", "title": "Visual", "clips": clips}],
    }


def _pass_project_review(editor_revision: int = 2) -> dict[str, Any]:
    return {
        "status": "pass",
        "reason": "references_match",
        "observedRevision": editor_revision,
        "expectedRevision": editor_revision,
        "findings": [
            {"clipId": "head", "status": "pass", "reason": "protected"},
            {"clipId": "middle", "status": "pass", "reason": "applied"},
            {"clipId": "tail", "status": "pass", "reason": "protected"},
        ],
    }


def run_evaluation(
    *,
    ws_cal: Path,
    out_cal: Path,
    ws_main: Path,
    out_main: Path,
    ws_val: Path,
    out_val: Path,
    report_dir: Path,
) -> dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    err_maps_main = report_dir / "error_maps_main"
    err_maps_val = report_dir / "error_maps_val"

    req_cal = json.loads((ws_cal / "request.json").read_text(encoding="utf-8"))
    ev_cal = json.loads((out_cal / "export_evidence.json").read_text(encoding="utf-8"))
    req_main = json.loads((ws_main / "request.json").read_text(encoding="utf-8"))
    ev_main = json.loads((out_main / "export_evidence.json").read_text(encoding="utf-8"))
    req_val = json.loads((ws_val / "request.json").read_text(encoding="utf-8"))
    ev_val = json.loads((out_val / "export_evidence.json").read_text(encoding="utf-8"))

    # 1. Calibrate strictly on independent trajectory `traj_cal` (noop vs clean A_direct).
    cal = calibrate_thresholds(
        timeline_data=_timeline_data_from_request(req_cal),
        selection=req_cal["selection"],
        noop_mp4=Path(ev_cal["renders"]["noop_original"]["path"]),
        clean_edit_mp4=Path(ev_cal["renders"]["A_direct"]["path"]),
        trajectory=req_cal["trajectory"],
        seed=req_cal["seed"],
    )
    (report_dir / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")

    # 2. Compare naive (uncalibrated exact-match) vs calibrated evaluation on traj_main Case A.
    tl_main = _timeline_data_from_request(req_main)
    noop_main = Path(ev_main["renders"]["noop_original"]["path"])
    a_editor_mp4 = Path(ev_main["renders"]["A_editor_download"]["path"])
    a_canvas_mp4 = Path(ev_main["renders"]["A_canvas_output"]["path"])

    before_calibration = {
        "A_editor_download_naive": evaluate_naive_uncalibrated(
            timeline_data=tl_main, selection=req_main["selection"], noop_mp4=noop_main, delivered_mp4=a_editor_mp4
        ),
        "A_canvas_output_naive": evaluate_naive_uncalibrated(
            timeline_data=tl_main, selection=req_main["selection"], noop_mp4=noop_main, delivered_mp4=a_canvas_mp4
        ),
    }

    # 3. Evaluate full A-H matrix (+ fixed_box control) on traj_main.
    main_results: dict[str, Any] = {}
    pub = ev_main["publication"]
    review_a_rev2 = ev_main["reviews"]["A_rev2"]

    main_results["A_editor_download"] = evaluate_delivery(
        case_id="A_editor_download",
        timeline_data=tl_main,
        selection=req_main["selection"],
        calibration=cal,
        noop_mp4=noop_main,
        delivered_mp4=a_editor_mp4,
        project_review=review_a_rev2,
        version_evidence={
            "entryPoint": "timeline_editor_download",
            "expectedEditorRevision": 2,
            "observedEditorRevision": ev_main["renders"]["A_editor_download"]["editorRevision"],
            "provenanceVerified": True,
            "deliveredSha256": ev_main["renders"]["A_editor_download"]["sha256"],
        },
        error_map_dir=err_maps_main,
    )

    main_results["A_canvas_output"] = evaluate_delivery(
        case_id="A_canvas_output",
        timeline_data=tl_main,
        selection=req_main["selection"],
        calibration=cal,
        noop_mp4=noop_main,
        delivered_mp4=a_canvas_mp4,
        project_review=review_a_rev2,
        version_evidence={
            "entryPoint": "canvas_output_publish",
            "expectedEditorRevision": 2,
            "observedEditorRevision": pub["editorRevision"],
            "provenanceVerified": ev_main["restartReload"]["passed"] and ev_main["restartReload"]["fingerprintMatches"],
            "assetId": pub["assetId"],
            "deliveredSha256": ev_main["renders"]["A_canvas_output"]["sha256"],
            "expectedDeliveredSha256": pub["fingerprint"],
        },
        error_map_dir=err_maps_main,
    )

    # B, C, E, F, fixed_box: project references point to that candidate (so project layer passes),
    # isolating the independent video/audio checks.
    for cid, render_key in [
        ("B", "B"),
        ("C", "C"),
        ("E", "E"),
        ("F", "F"),
        ("fixed_box", "fixed_box"),
    ]:
        info = ev_main["renders"][render_key]
        main_results[cid] = evaluate_delivery(
            case_id=cid,
            timeline_data=tl_main,
            selection=req_main["selection"],
            calibration=cal,
            noop_mp4=noop_main,
            delivered_mp4=Path(info["path"]),
            project_review=_pass_project_review(2),
            version_evidence={
                "entryPoint": info["entryPoint"],
                "expectedEditorRevision": 2,
                "observedEditorRevision": 2,
                "provenanceVerified": True,
                "deliveredSha256": info["sha256"],
            },
            error_map_dir=err_maps_main,
        )

    # D: Project references are valid (rev 2 points to A, review passes),
    # but delivered MP4 is the stale full-middle-erased video (hash/provenance mismatch + 16 out-of-window frames).
    d_info = ev_main["renders"]["D_stale_full"]
    main_results["D"] = evaluate_delivery(
        case_id="D",
        timeline_data=tl_main,
        selection=req_main["selection"],
        calibration=cal,
        noop_mp4=noop_main,
        delivered_mp4=Path(d_info["path"]),
        project_review=review_a_rev2,
        version_evidence={
            "entryPoint": "stale_deliverable_mismatch",
            "expectedEditorRevision": 2,
            "observedEditorRevision": 1,
            "provenanceVerified": False,
            "deliveredSha256": d_info["sha256"],
            "expectedDeliveredSha256": pub["fingerprint"],
        },
        error_map_dir=err_maps_main,
    )

    # G: Concurrent user edit (volume -> 0.375) during render; publish rejected, user edit preserved.
    g_info = ev_main["caseG"]
    main_results["G"] = evaluate_delivery(
        case_id="G",
        timeline_data=tl_main,
        selection=req_main["selection"],
        calibration=cal,
        noop_mp4=noop_main,
        delivered_mp4=a_canvas_mp4,
        project_review={
            "status": g_info["reviewAtRev2"]["status"],
            "reason": g_info["reviewAtRev2"]["reason"],
            "observedRevision": g_info["observedRevisionAfter"],
            "expectedRevision": 2,
            "findings": [],
        },
        version_evidence={
            "entryPoint": "canvas_output_publish",
            "expectedEditorRevision": 2,
            "observedEditorRevision": g_info["observedRevisionAfter"],
            "conflictDetected": g_info["stalePublishStatus"] == "rejected",
            "stalePublishStatus": g_info["stalePublishStatus"],
            "observedMiddleVolumeAfter": g_info["observedMiddleVolumeAfter"],
            "outputAssetUnchanged": g_info["outputAssetUnchanged"],
            "deliveredSha256": ev_main["renders"]["A_canvas_output"]["sha256"],
        },
        error_map_dir=err_maps_main,
    )

    # H1: Missing frozen per-frame selection -> must report `unknown`, never pass.
    main_results["H_missing_selection"] = evaluate_delivery(
        case_id="H_missing_selection",
        timeline_data=tl_main,
        selection=None,
        calibration=cal,
        noop_mp4=noop_main,
        delivered_mp4=a_canvas_mp4,
        project_review=review_a_rev2,
        version_evidence={
            "entryPoint": "canvas_output_publish",
            "expectedEditorRevision": 2,
            "observedEditorRevision": 2,
            "provenanceVerified": True,
            "deliveredSha256": ev_main["renders"]["A_canvas_output"]["sha256"],
        },
    )

    # H2: Unreadable / corrupt delivered MP4 -> must report `unknown`, never pass.
    corrupt_mp4 = report_dir / "corrupt_unreadable.mp4"
    corrupt_mp4.write_bytes(b"not-a-valid-mp4-container")
    main_results["H_unreadable_media"] = evaluate_delivery(
        case_id="H_unreadable_media",
        timeline_data=tl_main,
        selection=req_main["selection"],
        calibration=cal,
        noop_mp4=noop_main,
        delivered_mp4=corrupt_mp4,
        project_review=review_a_rev2,
        version_evidence={
            "entryPoint": "canvas_output_publish",
            "expectedEditorRevision": 2,
            "observedEditorRevision": 2,
            "provenanceVerified": True,
            "deliveredSha256": sha256_file(corrupt_mp4),
        },
    )

    # 4. Held-out validation trajectory `traj_val`: re-run A, B, C, D with ZERO threshold changes!
    tl_val = _timeline_data_from_request(req_val)
    noop_val = Path(ev_val["renders"]["noop_original"]["path"])
    val_results: dict[str, Any] = {}
    for cid, render_key, is_stale in [
        ("A", "A_direct", False),
        ("B", "B", False),
        ("C", "C", False),
        ("D", "D_stale_full", True),
    ]:
        info = ev_val["renders"][render_key]
        val_results[cid] = evaluate_delivery(
            case_id=f"val_{cid}",
            timeline_data=tl_val,
            selection=req_val["selection"],
            calibration=cal,
            noop_mp4=noop_val,
            delivered_mp4=Path(info["path"]),
            project_review=_pass_project_review(2),
            version_evidence={
                "entryPoint": "stale_deliverable_mismatch" if is_stale else info["entryPoint"],
                "expectedEditorRevision": 2,
                "observedEditorRevision": 1 if is_stale else 2,
                "provenanceVerified": not is_stale,
                "deliveredSha256": info["sha256"],
            },
            error_map_dir=err_maps_val,
        )

    # 5. Summarize matrix expectations vs actuals (FP / FN / unknown counts).
    def check_expectation(name: str, res: dict[str, Any], expected_overall: str, detail_ok: bool, summary: str) -> dict[str, Any]:
        return {
            "case": name,
            "expectedOverall": expected_overall,
            "actualOverall": res["overall"],
            "matchedExpectation": res["overall"] == expected_overall and detail_ok,
            "layers": {k: v["status"] for k, v in res["layers"].items()},
            "summary": summary,
        }

    matrix_rows = [
        check_expectation(
            "A (Editor Download)",
            main_results["A_editor_download"],
            "pass",
            main_results["A_editor_download"]["deliverable"] is True,
            f"authorized={main_results['A_editor_download']['layers']['video']['authorizedFrames']}, "
            f"res={main_results['A_editor_download']['layers']['video']['residualTextFrames']}, "
            f"outT={main_results['A_editor_download']['layers']['video']['outsideTimeWindowFrames']}",
        ),
        check_expectation(
            "A (Canvas Output + Restart)",
            main_results["A_canvas_output"],
            "pass",
            main_results["A_canvas_output"]["deliverable"] is True and ev_main["restartReload"]["passed"],
            f"asset={pub['assetId'][:8]}, rev={pub['editorRevision']}, restartReload={ev_main['restartReload']['passed']}",
        ),
        check_expectation(
            "B (Early start [7,16))",
            main_results["B"],
            "fail",
            main_results["B"]["layers"]["video"]["outsideTimeWindowFrames"] == [31],
            f"outsideTimeWindowFrames={main_results['B']['layers']['video']['outsideTimeWindowFrames']}",
        ),
        check_expectation(
            "C (Early end [8,15))",
            main_results["C"],
            "fail",
            main_results["C"]["layers"]["video"]["residualTextFrames"] == [39],
            f"residualTextFrames={main_results['C']['layers']['video']['residualTextFrames']}",
        ),
        check_expectation(
            "D (Stale full-middle MP4)",
            main_results["D"],
            "fail",
            main_results["D"]["layers"]["version"]["status"] == "fail"
            and main_results["D"]["layers"]["video"]["outsideTimeWindowFrames"] == [*range(24, 32), *range(40, 48)],
            f"version={main_results['D']['layers']['version']['reason']}, "
            f"outsideTimeWindowCount={len(main_results['D']['layers']['video']['outsideTimeWindowFrames'])}",
        ),
        check_expectation(
            "E (Outside-box REF tampered f12)",
            main_results["E"],
            "fail",
            main_results["E"]["layers"]["video"]["outsideSpatialBoxFrames"] == [36],
            f"outsideSpatialBoxFrames={main_results['E']['layers']['video']['outsideSpatialBoxFrames']}, "
            f"defects={main_results['E']['layers']['video']['localizedDefects']}",
        ),
        check_expectation(
            "F (+100ms audio delay)",
            main_results["F"],
            "fail",
            main_results["F"]["layers"]["video"]["status"] == "pass"
            and main_results["F"]["layers"]["audio"]["status"] == "fail"
            and abs(main_results["F"]["layers"]["audio"]["perClip"]["middle"]["measuredDelayMs"] - 100.0) <= 10.0,
            f"video={main_results['F']['layers']['video']['status']}, "
            f"middleDelayMs={main_results['F']['layers']['audio']['perClip']['middle']['measuredDelayMs']}, "
            f"middleCorr={main_results['F']['layers']['audio']['perClip']['middle']['unalignedCorrelation']}",
        ),
        check_expectation(
            "G (Concurrent volume=0.375 edit)",
            main_results["G"],
            "fail",
            ev_main["caseG"]["stalePublishStatus"] == "rejected"
            and ev_main["caseG"]["observedMiddleVolumeAfter"] == 0.375
            and ev_main["caseG"]["outputAssetUnchanged"],
            f"stalePublish={ev_main['caseG']['stalePublishStatus']}, volume={ev_main['caseG']['observedMiddleVolumeAfter']}, rev={ev_main['caseG']['observedRevisionAfter']}",
        ),
        check_expectation(
            "H1 (Missing selection)",
            main_results["H_missing_selection"],
            "unknown",
            main_results["H_missing_selection"]["deliverable"] is False,
            f"videoReason={main_results['H_missing_selection']['layers']['video']['reason']}",
        ),
        check_expectation(
            "H2 (Unreadable MP4)",
            main_results["H_unreadable_media"],
            "unknown",
            main_results["H_unreadable_media"]["deliverable"] is False,
            f"videoReason={main_results['H_unreadable_media']['layers']['video']['reason']}",
        ),
        check_expectation(
            "Control: Fixed union box",
            main_results["fixed_box"],
            "fail",
            bool(main_results["fixed_box"]["layers"]["video"]["outsideSpatialBoxFrames"]),
            f"outsideSpatialBoxFrames={main_results['fixed_box']['layers']['video']['outsideSpatialBoxFrames']}",
        ),
    ]

    val_rows = [
        check_expectation(
            "Val-A (Held-out traj_val)",
            val_results["A"],
            "pass",
            val_results["A"]["deliverable"] is True,
            f"res={val_results['A']['layers']['video']['residualTextFrames']}, outT={val_results['A']['layers']['video']['outsideTimeWindowFrames']}",
        ),
        check_expectation(
            "Val-B (Held-out traj_val)",
            val_results["B"],
            "fail",
            val_results["B"]["layers"]["video"]["outsideTimeWindowFrames"] == [31],
            f"outsideTimeWindowFrames={val_results['B']['layers']['video']['outsideTimeWindowFrames']}",
        ),
        check_expectation(
            "Val-C (Held-out traj_val)",
            val_results["C"],
            "fail",
            val_results["C"]["layers"]["video"]["residualTextFrames"] == [39],
            f"residualTextFrames={val_results['C']['layers']['video']['residualTextFrames']}",
        ),
        check_expectation(
            "Val-D (Held-out traj_val)",
            val_results["D"],
            "fail",
            val_results["D"]["layers"]["video"]["outsideTimeWindowFrames"] == [*range(24, 32), *range(40, 48)],
            f"outsideTimeWindowCount={len(val_results['D']['layers']['video']['outsideTimeWindowFrames'])}",
        ),
    ]

    all_rows = [*matrix_rows, *val_rows]
    false_positives = sum(1 for r in all_rows if r["expectedOverall"] == "pass" and r["actualOverall"] != "pass")
    false_negatives = sum(1 for r in all_rows if r["expectedOverall"] == "fail" and r["actualOverall"] == "pass")
    unknown_correct = sum(1 for r in all_rows if r["expectedOverall"] == "unknown" and r["actualOverall"] == "unknown")
    unknown_total = sum(1 for r in all_rows if r["expectedOverall"] == "unknown")

    report = {
        "runId": f"m2-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{str(uuid4())[:8]}",
        "evaluatorVersion": EVALUATOR_VERSION,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "git": _git_info(),
        "calibration": cal,
        "beforeCalibration": before_calibration,
        "mainTrajectory": req_main["trajectory"],
        "valTrajectory": req_val["trajectory"],
        "exportEvidence": {
            "mainRestartReload": ev_main["restartReload"],
            "mainPublication": ev_main["publication"],
            "mainCaseG": ev_main["caseG"],
        },
        "matrixSummary": matrix_rows,
        "heldOutValidationSummary": val_rows,
        "metrics": {
            "totalCases": len(all_rows),
            "matchedExpectation": sum(1 for r in all_rows if r["matchedExpectation"]),
            "falsePositives": false_positives,
            "falseNegatives": false_negatives,
            "unknownCorrect": unknown_correct,
            "unknownTotal": unknown_total,
            "m3Ready": all(r["matchedExpectation"] for r in all_rows),
        },
        "mainResults": main_results,
        "valResults": val_results,
    }
    (report_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ws-cal", type=Path, required=True)
    parser.add_argument("--out-cal", type=Path, required=True)
    parser.add_argument("--ws-main", type=Path, required=True)
    parser.add_argument("--out-main", type=Path, required=True)
    parser.add_argument("--ws-val", type=Path, required=True)
    parser.add_argument("--out-val", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run_evaluation(
        ws_cal=args.ws_cal,
        out_cal=args.out_cal,
        ws_main=args.ws_main,
        out_main=args.out_main,
        ws_val=args.ws_val,
        out_val=args.out_val,
        report_dir=args.report_dir,
    )
    print(
        json.dumps(
            {
                "runId": report["runId"],
                "metrics": report["metrics"],
                "beforeCalibration": report["beforeCalibration"],
                "calibrationThresholds": report["calibration"]["thresholds"],
                "matrixSummary": report["matrixSummary"],
                "heldOutValidationSummary": report["heldOutValidationSummary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
