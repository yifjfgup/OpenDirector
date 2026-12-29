/** M2.2 real browser MP4 export, canvas publication, restart reload, and Case G conflict harness.
 *
 * Uses isolated creation_server.py (explicit --root) + Vite dev server + headless Chrome.
 * All rendered MP4s come from OpenDirector's actual WebCodecs/Mediabunny pipeline.
 *
 * Required env:
 *   M2_WORKSPACE_DIR  directory seeded by scripts/local_edit_m2/project_seed.py
 *   M2_EXPORT_OUT     output directory for rendered MP4s and export_evidence.json
 * Optional env:
 *   M2_MODE           "full" (default: noop, A editor+canvas+restart, G conflict, B/C/D/E/F/fixed_box)
 *                     "matrix_ad" (noop, A_direct, B, C, D)
 *                     "calibration" (noop, A_direct)
 *   M2_API_PORT       default 8035
 *   M2_WEB_PORT       default 5195
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { launchBrowser } from "../engine.mjs";
import { spawnOwned as spawn, stopOwned, pythonExecutable, sourcePythonPath } from "../host.mjs";

const workspaceDir = process.env.M2_WORKSPACE_DIR;
const outDir = process.env.M2_EXPORT_OUT;
assert.ok(workspaceDir, "M2_WORKSPACE_DIR is required");
assert.ok(outDir, "M2_EXPORT_OUT is required");

const mode = process.env.M2_MODE ?? "full";
const apiPort = process.env.M2_API_PORT ?? "8035";
const webPort = process.env.M2_WEB_PORT ?? "5195";
const api = `http://127.0.0.1:${apiPort}`;
const base = `http://127.0.0.1:${webPort}`;

const request = JSON.parse(await readFile(join(workspaceDir, "request.json"), "utf8"));
const projectRoot = request.projectRoot;
const pid = request.projectId;
const editorId = request.editorId;
const itemId = request.itemId;

const rendersDir = join(outDir, "renders");
await mkdir(rendersDir, { recursive: true });

let server, web, browser;
let logs = "";

function sha256(buf) {
  return "sha256:" + createHash("sha256").update(buf).digest("hex");
}

function run(command, args, env = {}) {
  const child = spawn(command, args, {
    env: { ...process.env, ...env },
    stdio: ["ignore", "pipe", "pipe"],
  });
  child.stdout.on("data", (d) => (logs += d));
  child.stderr.on("data", (d) => (logs += d));
  return child;
}

async function until(check, timeoutMs = 40000) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try {
      const v = await check();
      if (v) return v;
    } catch {}
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error("Timed out waiting for condition");
}

async function startApi() {
  server = run(
    pythonExecutable(),
    ["tests/browser/creation_server.py", "--port", apiPort, "--root", projectRoot],
    { PYTHONPATH: sourcePythonPath(), TMPDIR: dirname(projectRoot) },
  );
  const health = await until(async () => {
    const r = await fetch(api + "/api/creation-test-health", {
      headers: { "X-OpenDirector-Request": "1" },
    });
    return r.ok ? r.json() : null;
  });
  assert.equal(health.isolated, true, "API server must be isolated");
  return health;
}

async function apiJson(path, { method = "GET", body, session } = {}) {
  const headers = {
    "X-OpenDirector-Request": "1",
    ...(body ? { "Content-Type": "application/json" } : {}),
    ...(session ? { "X-OpenDirector-Session": session } : {}),
  };
  const r = await fetch(api + path, {
    method,
    headers,
    ...(body ? { body: JSON.stringify(body) } : {}),
  });
  const text = await r.text();
  assert.ok(r.ok, `${method} ${path} failed (${r.status}): ${text}`);
  return JSON.parse(text);
}

async function apiBytes(path) {
  const r = await fetch(api + path, { headers: { "X-OpenDirector-Request": "1" } });
  assert.ok(r.ok, `GET ${path} failed (${r.status})`);
  return Buffer.from(await r.arrayBuffer());
}

async function queryReview(expectedRevision, targets) {
  return apiJson(`/api/creation/projects/${pid}/queries`, {
    method: "POST",
    body: {
      queryId: crypto.randomUUID(),
      projectId: pid,
      type: "timeline.reviewLocalEdit",
      editorId,
      baseRevision: 1,
      expectedRevision,
      targets,
    },
  });
}

async function saveMiddleAsset(session, candidateRef) {
  await apiJson(`/api/creation/projects/${pid}/open`, { method: "POST", body: {}, session });
  const snap = await apiJson(`/api/creation/projects/${pid}`);
  const doc = snap.editorDocuments.find((d) => d.id === editorId);
  assert.ok(doc, "timeline document must exist");
  const updated = structuredClone(doc);
  const middle = updated.data.tracks[0].clips.find((c) => c.id === "middle");
  middle.resource.asset = candidateRef;
  const receipt = await apiJson(`/api/creation/projects/${pid}/commands`, {
    method: "POST",
    session,
    body: {
      commandId: crypto.randomUUID(),
      projectId: pid,
      type: "editor.save",
      expectedVersions: [{ objectType: "editor_document", id: editorId, revision: doc.revision }],
      payload: { document: updated },
    },
  });
  return receipt;
}

async function releaseSession(session) {
  await fetch(api + `/api/creation/sessions/${session}`, {
    method: "DELETE",
    headers: { "X-OpenDirector-Request": "1" },
  });
}

async function renderDirectMp4(page, middleAssetId, outFilename) {
  const clipAssets = [
    { id: "head", assetId: request.sources.head.assetId },
    { id: "middle", assetId: middleAssetId },
    { id: "tail", assetId: request.sources.tail.assetId },
  ];
  const result = await page.evaluate(
    async ({ pid, clipAssets }) => {
      const { renderTimelineMp4 } = await import("/src/features/timeline/timelineRender.ts");
      const { creationClient } = await import("/src/backend/creationClient.ts");
      const client = creationClient(pid);
      const urls = [];
      try {
        const clips = [];
        for (const { id, assetId } of clipAssets) {
          const blob = await client.blob(assetId);
          const src = URL.createObjectURL(blob);
          urls.push(src);
          clips.push({
            id,
            resource: {
              id: `res-${id}`,
              kind: "video",
              title: id,
              src,
              durationSeconds: 1,
              width: 640,
              height: 360,
            },
            inPoint: 0,
            outPoint: 1,
            speed: 1,
            volume: 1,
            muted: false,
          });
        }
        const timeline = {
          fps: 24,
          width: 640,
          height: 360,
          tracks: [{ id: "visual", kind: "visual", title: "Visual", muted: false, clips }],
        };
        const started = performance.now();
        let lastProgress = 0;
        const blob = await renderTimelineMp4(timeline, new AbortController().signal, (p) => {
          lastProgress = p;
        });
        const renderMs = Math.round(performance.now() - started);
        const bytes = new Uint8Array(await blob.arrayBuffer());
        let binary = "";
        for (let i = 0; i < bytes.length; i += 0x8000) {
          binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
        }
        return { base64: btoa(binary), renderMs, lastProgress };
      } finally {
        for (const u of urls) URL.revokeObjectURL(u);
      }
    },
    { pid, clipAssets },
  );
  assert.equal(result.lastProgress, 1, "direct render progress must reach 1");
  const buf = Buffer.from(result.base64, "base64");
  const fullPath = join(rendersDir, outFilename);
  await writeFile(fullPath, buf);
  return {
    path: fullPath,
    bytes: buf.length,
    sha256: sha256(buf),
    renderMs: result.renderMs,
    entryPoint: "direct_renderer",
  };
}

const evidence = {
  schemaVersion: 1,
  mode,
  trajectory: request.trajectory,
  seed: request.seed,
  projectId: pid,
  editorId,
  itemId,
  renders: {},
  reviews: {},
  publication: null,
  restartReload: null,
  caseG: null,
};

try {
  const health = await startApi();
  evidence.initialHealth = { isolated: health.isolated, root: health.root };

  web = run(
    "node",
    ["node_modules/vite/bin/vite.js", "--host", "127.0.0.1", "--port", webPort, "--strictPort"],
    { OPENDIRECTOR_API_URL: api },
  );
  await until(async () => (await fetch(base)).ok);

  browser = await launchBrowser();
  const page = await browser.newPage({ locale: "en-US", viewport: { width: 1600, height: 1000 } });
  page.setDefaultTimeout(60000);
  const pageErrors = [];
  page.on("pageerror", (err) => pageErrors.push(err.message));
  await page.addInitScript(() => {
    try {
      localStorage.setItem("opendirector.modelSetup.v1", "dismissed");
      localStorage.setItem("opendirector.locale.v1", "en-US");
    } catch {}
  });

  // Use an empty bootstrap shell on `/` for direct renderer calls so the canvas UI does not
  // acquire an edit lease before explicit UI navigation.
  const bootstrapMatcher = (url) => url.origin === new URL(base).origin && url.pathname === "/";
  await page.route(bootstrapMatcher, (route) =>
    route.fulfill({ contentType: "text/html", body: "<!doctype html><html><body></body></html>" }),
  );
  await page.goto(base + "/", { waitUntil: "domcontentloaded" });

  // 1. Same-pipeline no-op baseline export of unedited original timeline.
  evidence.renders.noop_original = {
    ...(await renderDirectMp4(page, request.sources.middle.assetId, "noop_original.mp4")),
    editorRevision: 1,
    middleAssetId: request.sources.middle.assetId,
  };

  if (mode === "calibration" || mode === "matrix_ad") {
    evidence.renders.A_direct = {
      ...(await renderDirectMp4(page, request.candidates.A.assetId, "A_direct.mp4")),
      editorRevision: 1,
      middleAssetId: request.candidates.A.assetId,
    };
  }

  if (mode === "matrix_ad") {
    for (const [label, candKey] of [
      ["B", "B"],
      ["C", "C"],
      ["D_stale_full", "D_stale_full"],
    ]) {
      evidence.renders[label] = {
        ...(await renderDirectMp4(page, request.candidates[candKey].assetId, `${label}.mp4`)),
        middleAssetId: request.candidates[candKey].assetId,
      };
    }
  }

  if (mode === "full") {
    // 2. Apply candidate A via versioned editor.save (rev 1 -> rev 2) and run M1 reviewLocalEdit.
    const editSession = crypto.randomUUID();
    const saveAReceipt = await saveMiddleAsset(editSession, request.candidates.A);
    assert.equal(saveAReceipt.status, "applied", JSON.stringify(saveAReceipt));
    await releaseSession(editSession);

    const reviewA = await queryReview(2, [{ clipId: "middle", candidate: request.candidates.A }]);
    assert.equal(reviewA.status, "pass", JSON.stringify(reviewA));
    evidence.reviews.A_rev2 = reviewA;

    // 3. Open real canvas UI -> Timeline Editor -> Render MP4 -> Download MP4.
    await page.unroute(bootstrapMatcher);
    const canvasUrl = `${base}/ai-tool/ai-canvas/${pid}`;
    await page.goto(canvasUrl);
    await page.getByText("Saved on this device", { exact: true }).waitFor();
    await page.locator(".cw-workspace").focus();
    await page.keyboard.press("Shift+1");
    await page.waitForTimeout(300);

    const timelineNode = page.locator(`.react-flow__node[data-id="${itemId}"]`);
    await timelineNode.getByRole("button", { name: "Open timeline", exact: true }).click();
    await page.getByRole("button", { name: "Render MP4", exact: true }).waitFor();

    const editorRenderStart = Date.now();
    await page.getByRole("button", { name: "Render MP4", exact: true }).click();
    await page.getByRole("button", { name: "Download MP4", exact: true }).waitFor({ timeout: 120000 });
    const editorRenderMs = Date.now() - editorRenderStart;

    const dlPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: "Download MP4", exact: true }).click();
    const download = await dlPromise;
    const editorMp4Path = join(rendersDir, "A_editor_download.mp4");
    await download.saveAs(editorMp4Path);
    const editorMp4Buf = await readFile(editorMp4Path);

    evidence.renders.A_editor_download = {
      path: editorMp4Path,
      bytes: editorMp4Buf.length,
      sha256: sha256(editorMp4Buf),
      renderMs: editorRenderMs,
      entryPoint: "timeline_editor_download",
      editorRevision: 2,
      middleAssetId: request.candidates.A.assetId,
    };

    await page.getByRole("button", { name: "Close editor" }).click();
    await page.locator(".cw-timeline-dialog").waitFor({ state: "hidden" });

    // 4. Canvas Output video -> timeline.publishRender receipt & published asset.
    await page.locator(".cw-workspace").focus();
    await page.keyboard.press("Shift+1");
    await timelineNode.click();
    const toolbar = page.locator(".cw-selection-toolbar");
    await toolbar.waitFor();

    const publishRespPromise = page.waitForResponse(
      (resp) =>
        resp.request().method() === "POST" &&
        resp.request().url().endsWith("/commands") &&
        resp.request().postDataJSON()?.type === "timeline.publishRender",
      { timeout: 120000 },
    );
    const canvasStart = Date.now();
    await toolbar.getByRole("button", { name: "Output video", exact: true }).click();
    const publishResp = await publishRespPromise;
    const publishReceipt = await publishResp.json();
    const canvasRenderMs = Date.now() - canvasStart;
    assert.equal(publishReceipt.status, "applied", JSON.stringify(publishReceipt));
    await page.locator(".cw-timeline-pending").waitFor({ state: "hidden", timeout: 30000 });

    const snapAfterPublish = await apiJson(`/api/creation/projects/${pid}`);
    const publishedAssets = snapAfterPublish.assets.filter(
      (a) => a.provenance?.source === "rendered" && a.provenance?.editorDocumentId === editorId,
    );
    assert.equal(publishedAssets.length, 1, "must publish exactly one rendered asset");
    const publishedAsset = publishedAssets[0];
    assert.equal(publishedAsset.provenance.editorRevision, 2);
    assert.equal(publishedAsset.provenance.sources.length, 3);

    const canvasMp4Buf = await apiBytes(`/api/creation/projects/${pid}/assets/${publishedAsset.id}/content`);
    const canvasMp4Path = join(rendersDir, "A_canvas_output.mp4");
    await writeFile(canvasMp4Path, canvasMp4Buf);
    assert.equal(sha256(canvasMp4Buf), publishedAsset.fingerprint, "published bytes must match asset fingerprint");

    evidence.renders.A_canvas_output = {
      path: canvasMp4Path,
      bytes: canvasMp4Buf.length,
      sha256: sha256(canvasMp4Buf),
      renderMs: canvasRenderMs,
      entryPoint: "canvas_output_publish",
      editorRevision: publishedAsset.provenance.editorRevision,
      assetId: publishedAsset.id,
      middleAssetId: request.candidates.A.assetId,
    };
    evidence.publication = {
      commandId: publishReceipt.commandId,
      status: publishReceipt.status,
      assetId: publishedAsset.id,
      fingerprint: publishedAsset.fingerprint,
      editorRevision: publishedAsset.provenance.editorRevision,
      sources: publishedAsset.provenance.sources,
    };

    // 5. Restart isolated API server over the SAME projectRoot and verify persistence.
    await page.evaluate(async (id) => {
      (await import("/src/backend/creationClient.ts")).creationClient(id).close();
      await (await import("/src/backend/projects.ts")).releaseBackendProject();
    }, pid);
    await page.goto("about:blank");
    await stopOwned(server);
    server = null;

    await startApi();
    const snapReloaded = await apiJson(`/api/creation/projects/${pid}`);
    const reloadedAsset = snapReloaded.assets.find((a) => a.id === publishedAsset.id);
    assert.ok(reloadedAsset, "published asset must survive API restart");
    assert.equal(reloadedAsset.fingerprint, publishedAsset.fingerprint);
    assert.equal(reloadedAsset.provenance.editorRevision, 2);
    assert.deepEqual(reloadedAsset.provenance.sources, publishedAsset.provenance.sources);
    const reloadedBytes = await apiBytes(`/api/creation/projects/${pid}/assets/${publishedAsset.id}/content`);
    assert.equal(sha256(reloadedBytes), publishedAsset.fingerprint);
    const reviewAfterRestart = await queryReview(2, [{ clipId: "middle", candidate: request.candidates.A }]);
    assert.equal(reviewAfterRestart.status, "pass");

    evidence.restartReload = {
      passed: true,
      assetId: reloadedAsset.id,
      fingerprintMatches: sha256(reloadedBytes) === publishedAsset.fingerprint,
      editorRevision: reloadedAsset.provenance.editorRevision,
      sourcesCount: reloadedAsset.provenance.sources.length,
      reviewStatus: reviewAfterRestart.status,
    };

    // 6. Render Cases B, C, D_stale_full, E, F, fixed_box through the exact same real renderer.
    await page.route(bootstrapMatcher, (route) =>
      route.fulfill({ contentType: "text/html", body: "<!doctype html><html><body></body></html>" }),
    );
    await page.goto(base + "/", { waitUntil: "domcontentloaded" });
    for (const [label, candKey] of [
      ["B", "B"],
      ["C", "C"],
      ["D_stale_full", "D_stale_full"],
      ["E", "E"],
      ["F", "F"],
      ["fixed_box", "fixed_box"],
    ]) {
      evidence.renders[label] = {
        ...(await renderDirectMp4(page, request.candidates[candKey].assetId, `${label}.mp4`)),
        middleAssetId: request.candidates[candKey].assetId,
      };
    }

    // 7. Case G: Concurrent user hand-edit (volume -> 0.375) during canvas Output video render.
    await page.unroute(bootstrapMatcher);
    await page.goto(canvasUrl);
    await page.getByText("Saved on this device", { exact: true }).waitFor();
    await page.locator(".cw-workspace").focus();
    await page.keyboard.press("Shift+1");
    await timelineNode.click();
    await toolbar.waitFor();

    let releasePublishGate;
    const publishGate = new Promise((resolve) => {
      releasePublishGate = resolve;
    });
    let publishIntercepted;
    const interceptedPromise = new Promise((resolve) => {
      publishIntercepted = resolve;
    });

    await page.route("**/commands", async (route) => {
      const body = route.request().postDataJSON();
      if (body?.type === "timeline.publishRender") {
        publishIntercepted(body);
        await publishGate;
      }
      return route.continue();
    });

    const stalePublishRespPromise = page
      .waitForResponse(
        (resp) =>
          resp.request().method() === "POST" &&
          resp.request().url().endsWith("/commands") &&
          resp.request().postDataJSON()?.type === "timeline.publishRender",
        { timeout: 120000 },
      )
      .catch((err) => ({ __error: err }));

    await toolbar.getByRole("button", { name: "Output video", exact: true }).click();
    const interceptedCmd = await interceptedPromise;

    // While publishRender (which captured rev 2) is paused, mutate middle clip volume to 0.375 (rev 2 -> rev 3)
    // via storageRequest (bypassing client command queue, just like timeline_node_output.mjs).
    const volumeChangeReceipt = await page.evaluate(
      async ({ pid, editorId }) => {
        const { creationClient, objectVersion } = await import("/src/backend/creationClient.ts");
        const { storageRequest, json } = await import("/src/backend/api.ts");
        const client = creationClient(pid);
        const current = client.snapshot.editorDocuments.find((d) => d.id === editorId);
        const updated = structuredClone(current);
        updated.data.tracks[0].clips.find((c) => c.id === "middle").volume = 0.375;
        return storageRequest(
          `/creation/projects/${pid}/commands`,
          json("POST", {
            commandId: crypto.randomUUID(),
            projectId: pid,
            type: "editor.save",
            payload: { document: updated },
            expectedVersions: [objectVersion("editor_document", current)],
          }),
        );
      },
      { pid, editorId },
    );
    assert.equal(volumeChangeReceipt.status, "applied", JSON.stringify(volumeChangeReceipt));

    releasePublishGate();
    const stalePublishResp = await stalePublishRespPromise;
    if (stalePublishResp?.__error) throw stalePublishResp.__error;
    const stalePublishReceipt = await stalePublishResp.json();
    await page.unrouteAll({ behavior: "wait" });

    assert.equal(stalePublishReceipt.status, "rejected", JSON.stringify(stalePublishReceipt));
    const snapAfterG = await apiJson(`/api/creation/projects/${pid}`);
    const docAfterG = snapAfterG.editorDocuments.find((d) => d.id === editorId);
    const middleAfterG = docAfterG.data.tracks[0].clips.find((c) => c.id === "middle");
    const outputItemAfterG = snapAfterG.canvasItems.find((i) => i.kind === "video");
    assert.equal(docAfterG.revision, 3);
    assert.equal(middleAfterG.volume, 0.375);
    assert.equal(outputItemAfterG.binding.objectRef.assetId, publishedAsset.id, "stale render must not overwrite output");

    const reviewGStaleRev = await queryReview(2, [{ clipId: "middle", candidate: request.candidates.A }]);
    const reviewGCurrentRev = await queryReview(3, [{ clipId: "middle", candidate: request.candidates.A }]);
    assert.equal(reviewGStaleRev.status, "unknown");
    assert.equal(reviewGStaleRev.reason, "revision_changed");
    assert.equal(reviewGCurrentRev.status, "fail");
    assert.equal(reviewGCurrentRev.findings[1].reason, "clip_settings_changed");

    evidence.caseG = {
      passed: true,
      interceptedExpectedEditorVersion: interceptedCmd.expectedVersions.find(
        (v) => v.objectType === "editor_document",
      ),
      volumeChangeStatus: volumeChangeReceipt.status,
      stalePublishStatus: stalePublishReceipt.status,
      stalePublishIssues: stalePublishReceipt.issues,
      observedRevisionAfter: docAfterG.revision,
      observedMiddleVolumeAfter: middleAfterG.volume,
      outputAssetUnchanged: outputItemAfterG.binding.objectRef.assetId === publishedAsset.id,
      reviewAtRev2: { status: reviewGStaleRev.status, reason: reviewGStaleRev.reason },
      reviewAtRev3: {
        status: reviewGCurrentRev.status,
        reason: reviewGCurrentRev.reason,
        middleReason: reviewGCurrentRev.findings[1].reason,
      },
    };
  }

  assert.deepEqual(pageErrors, [], `unexpected page errors: ${pageErrors.join("; ")}`);
  evidence.pageErrors = pageErrors;
  await writeFile(join(outDir, "export_evidence.json"), JSON.stringify(evidence, null, 2) + "\n", "utf8");
  console.log(
    JSON.stringify({
      passed: true,
      mode,
      trajectory: request.trajectory,
      renders: Object.fromEntries(
        Object.entries(evidence.renders).map(([k, v]) => [
          k,
          { bytes: v.bytes, renderMs: v.renderMs, entryPoint: v.entryPoint },
        ]),
      ),
      restartReload: evidence.restartReload,
      caseG: evidence.caseG ? { passed: evidence.caseG.passed, stalePublishStatus: evidence.caseG.stalePublishStatus } : null,
    }),
  );
} catch (error) {
  await writeFile(join(outDir, "services.log"), logs, "utf8");
  console.error("M2 export failed:", error);
  console.error("Service log tail:", logs.slice(-8000));
  process.exitCode = 1;
} finally {
  await browser?.close();
  await stopOwned(web);
  await stopOwned(server);
}
