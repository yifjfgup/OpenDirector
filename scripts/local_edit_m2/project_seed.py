"""Seed an isolated OpenDirector project for M2 real-export experiments.

Imports the 3 source clips and deterministic candidates with real provenance,
creates the rev-1 timeline document and canvas item, and writes frozen
`request.json` so browser export & independent evaluation share one source of truth.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "apps/api/src", REPO_ROOT / "packages/core/src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.append(str(REPO_ROOT / "scripts"))

from opendirector.agent.tools import parse_query  # noqa: E402
from opendirector.application.creation.creation_canvas import CreationCanvas, asset_ref  # noqa: E402
from opendirector.application.media_tools.creation_tool_assets import CreationToolAssets  # noqa: E402
from opendirector.domain.creation.assets import AssetProvenance  # noqa: E402
from opendirector.domain.creation.commands import parse_command  # noqa: E402
from opendirector.infrastructure.creation_projects import CreationProjects  # noqa: E402
from opendirector.infrastructure.local_projects import LocalProjects  # noqa: E402
from opendirector.wiring import configure_runtime  # noqa: E402

from local_edit_m2.fixtures import CLIPS, FPS, HEIGHT, WIDTH, generate_fixture_suite  # noqa: E402
from local_edit_m2.mapping import build_frozen_selection  # noqa: E402


def seed_isolated_project(
    workspace_dir: Path,
    *,
    trajectory: str = "traj_main",
    seed: int = 20261229,
) -> dict[str, Any]:
    """Generate fixtures and seed a fresh isolated OpenDirector project root."""
    configure_runtime()
    workspace_dir = workspace_dir.resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    fixture_dir = workspace_dir / "fixtures"
    # creation_server.py enforces an isolated opendirector-creation-* root directly under system tempdir.
    project_root = Path(tempfile.mkdtemp(prefix=f"opendirector-creation-m2-{trajectory}-")).resolve()

    manifest = generate_fixture_suite(fixture_dir, trajectory=trajectory, seed=seed)

    pid = uuid4()
    editor_id = uuid4()
    item_id = uuid4()
    session = str(uuid4())
    request_id = str(uuid4())

    store = CreationProjects(LocalProjects(project_root))
    tools = CreationToolAssets(store)

    def execute(kind: str, versions: list[dict[str, Any]] = (), **payload: Any) -> dict[str, Any]:
        cmd = parse_command(
            dict(type=kind, projectId=pid, commandId=uuid4(), expectedVersions=list(versions), payload=payload)
        )
        if kind != "project.create":
            store.open(pid, session)
        receipt = store.execute(cmd, session=session if kind != "project.create" else None, source="agent")
        if receipt.status != "applied":
            raise RuntimeError(f"command {kind} failed: {receipt}")
        return receipt.model_dump(mode="json")

    execute("project.create", name=f"M2 Local Edit ({trajectory})")
    store.open(pid, session)

    source_refs: dict[str, dict[str, Any]] = {}
    clips: list[dict[str, Any]] = []
    for name in CLIPS:
        mp4 = Path(manifest["sources"][name]["path"])
        row = tools.import_file(
            pid,
            uuid4(),
            mp4.name,
            mp4.read_bytes(),
            session,
            provenance=AssetProvenance(source="upload"),
        )
        asset = tools.assets.get(pid, row["id"])
        ref_dict = asset_ref(asset).model_dump(mode="json")
        source_refs[name] = ref_dict
        clips.append(
            dict(
                id=name,
                resource=dict(title=name, asset=ref_dict, durationSeconds=1.0),
                inPoint=0.0,
                outPoint=1.0,
                speed=1.0,
                volume=1.0,
                muted=False,
            )
        )

    # Import every candidate with genuine edited provenance pointing back to `middle` source.
    middle_source_id = source_refs["middle"]["assetId"]
    candidate_refs: dict[str, dict[str, Any]] = {}
    tool_tasks: dict[str, str] = {}
    for label, info in manifest["candidates"].items():
        mp4 = Path(info["path"])
        task_id = str(uuid4())
        task = dict(id=task_id, projectId=str(pid), sourceAssetIds=[middle_source_id])
        row = tools.import_output(task, uuid4(), mp4.name, mp4.read_bytes())
        asset = tools.assets.get(pid, row["id"])
        candidate_refs[label] = asset_ref(asset).model_dump(mode="json")
        tool_tasks[label] = task_id

    timeline_data = dict(
        fps=FPS,
        width=WIDTH,
        height=HEIGHT,
        tracks=[dict(id="visual", kind="visual", title="Visual", muted=False, clips=clips)],
    )
    doc = dict(kind="timeline", projectId=pid, id=editor_id, data=timeline_data)
    execute(
        "creation.batch",
        operations=[
            dict(type="editor.create", payload=dict(document=doc)),
            dict(
                type="canvas.show",
                payload=dict(
                    item=dict(
                        id=item_id,
                        projectId=pid,
                        kind="timeline",
                        title=f"M2 Timeline ({trajectory})",
                        position=dict(x=160, y=140),
                        binding=dict(role="editor", objectRef=dict(id=editor_id, kind="timeline")),
                    )
                ),
            ),
        ],
    )

    # Verify M1 read-only query works at rev 1 (middle ready_not_applied).
    rev1_query = parse_query(
        pid,
        uuid4(),
        "seed-rev1-check",
        dict(
            type="timeline.reviewLocalEdit",
            editorId=str(editor_id),
            baseRevision=1,
            expectedRevision=1,
            targets=[dict(clipId="middle", candidate=candidate_refs["A"])],
        ),
    )
    rev1_review = asyncio.run(CreationCanvas(store).query(rev1_query))
    if rev1_review["status"] != "fail" or [r["reason"] for r in rev1_review["findings"]] != [
        "protected",
        "ready_not_applied",
        "protected",
    ]:
        raise RuntimeError(f"Unexpected rev-1 review: {rev1_review}")

    # Release seed session so the browser takes clean editing ownership immediately.
    store.local.release(session)

    selection = build_frozen_selection(
        request_id=request_id,
        user_prompt=(
            "Only erase the moving SAMPLE text in middle clip local frames [8, 16); "
            "protect head, tail, all other frames, outside-box pixels, and audio."
        ),
        project_id=str(pid),
        editor_id=str(editor_id),
        base_revision=1,
        timeline_data=timeline_data,
        targets=[
            {
                "clipId": "middle",
                "sourceAsset": source_refs["middle"],
                "sourceWidth": WIDTH,
                "sourceHeight": HEIGHT,
                "sourceFps": FPS,
                "sourceFrameRateMode": "cfr",
                "sourceWindow": [0.0, 1.0],
                "speed": 1.0,
                "localFrameRange": manifest["authorizedLocalRange"],
                "frameRegions": manifest["authorizedFrameRegions"],
            }
        ],
    )

    request_record = {
        "schemaVersion": 1,
        "requestId": request_id,
        "trajectory": trajectory,
        "seed": seed,
        "workspaceDir": str(workspace_dir),
        "projectRoot": str(project_root),
        "fixtureDir": str(fixture_dir),
        "projectId": str(pid),
        "editorId": str(editor_id),
        "itemId": str(item_id),
        "baseRevision": 1,
        "sources": source_refs,
        "candidates": candidate_refs,
        "toolTasks": tool_tasks,
        "rev1Review": rev1_review,
        "selection": selection,
    }
    (workspace_dir / "request.json").write_text(json.dumps(request_record, indent=2) + "\n", encoding="utf-8")
    return request_record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--trajectory", default="traj_main", choices=["traj_main", "traj_cal", "traj_val"])
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    record = seed_isolated_project(args.workspace, trajectory=args.trajectory, seed=args.seed)
    print(json.dumps({"projectId": record["projectId"], "editorId": record["editorId"], "selectionDigest": record["selection"]["selectionDigest"]}, indent=2))


if __name__ == "__main__":
    main()
