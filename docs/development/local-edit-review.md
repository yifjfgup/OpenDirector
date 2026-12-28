# Reviewing a local timeline edit

[中文](local-edit-review.zh-CN.md) · [Documentation](../README.md)

When a local edit finishes, the resulting asset can still be sitting in the library. The review checks which version the saved timeline actually uses. Fix the list of requested clip IDs before running the edit. Preserve the original user request separately. Generating a candidate never grants permission to change another clip.

## Run a local experiment

From the checkout, use Python 3.12 with the pinned dependencies, FFmpeg and ffprobe on PATH. The replay needs libx264, AAC, anoisesrc and delogo. For a source-only run on macOS or Linux with uv, start with a fresh environment and an unused output path.

```sh
uv venv --python 3.12 .venv &&
sed '/^-e \.$/d' requirements.txt > .venv/replay-requirements.txt &&
uv pip install --python .venv/bin/python --no-deps -r .venv/replay-requirements.txt
export PYTHONPATH="$PWD/packages/core/src:$PWD/apps/api/src"
.venv/bin/python scripts/bench_local_edit.py --output ../od-review-01
.venv/bin/python -m pytest -q tests/python/timeline/test_local_edit_review.py
```

The source-only commands omit the editable application build. For the full desktop and web setup, follow [packaging](packaging.md). Each run creates its own project. Pick a new output directory to keep the previous run.

## Request and response

Call the Agent’s `query` tool with the following shape. Replace the example editor and clip IDs with real IDs. This example requests diagnosis when the candidate remains unconfirmed.

```json
{
  "type": "timeline.reviewLocalEdit",
  "editorId": "2ac529d4-845d-4a9f-b265-8a8da029936c",
  "baseRevision": 1,
  "expectedRevision": 2,
  "targets": [{"clipId": "middle"}]
}
```

For a known output, set `candidate` in its target to the exact registered asset reference with `assetId`, `revision`, `fingerprint` and `kind`. See `report.json` → `trace` for complete HTTP payloads. The HTTP entry point is `POST /api/creation/projects/{projectId}/queries` with the usual request headers and additional `projectId` and fresh `queryId` fields. The Agent host supplies those two fields automatically.

- Use the saved timeline document ID. Both revisions refer to this document. Identify 1–100 distinct video occurrences. Unselected clips are protected even when they reuse a selected clip’s source.
- `pass` confirms adoption, matching clip settings, protected references and layout for this snapshot. Rendered content needs separate review.
- `fail` identifies a known mismatch. `inspect_execution` means a requested clip still uses its source and no candidate was provided. Check the actual job log before retrying. Only a complete set of `ready_not_applied` mismatches yields a nonempty `rebind` suggestion.
- `unknown` means the revision or required evidence could not be confirmed. Stop, refresh and reassess. Any earlier suggestion expires when its expected revision changes.

The query never writes or submits work. Only the replay applies suggestions in a disposable project via versioned `editor.save`. The service compares the direct source link and recorded tool task ID, or a successful generation job and its recorded input. A tool ID alone does not establish user consent or visual quality. The caller selects the exact candidate. Use full-source replacements on the same source clock. Matching duration and dimensions alone cannot prove synchronization. The review does not infer free-form intent, inspect masks, split clips, or detect semantic changes within a file.

## Reading the evidence

The runner creates three one-second MP4s. Compare `original.mp4`, `middle-only.mp4` and `all-three.mp4`. In revision 2 the middle-only request passes. A request for all three clips finds an existing head candidate and an unresolved tail. The fixture’s task log confirms only the tail needs a new FFmpeg call. Revision 3 passes after saving and reopening. The earlier middle-only request would now flag two protected changes.

A separate check scores the 72 decoded grayscale frames against the original and the requested regions. It also compares AAC packet data. When intentionally given the stale middle-only render for the all-three request, it flags zero-based frames 0–23 and 48–71. The accepted file goes through `timeline.publishRender`. The replay reopens the project and checks the bytes, source list and document revision.

This controlled renderer concatenates the three fixed clips with FFmpeg. The label check assumes bright text over a flat dark background. This run measures neither arbitrary footage quality nor native editor rendering, sound timing, trained model performance or end-to-end latency.
