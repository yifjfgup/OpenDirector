"""CPU-only local-edit replay on a fresh, disposable OpenDirector project."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'packages/core/src'))

from opendirector.agent.tools import parse_query
from opendirector.application.creation.creation_canvas import CreationCanvas, asset_ref
from opendirector.application.media_tools.creation_tool_assets import CreationToolAssets
from opendirector.application.timeline.creation_timeline import timeline_source_refs
from opendirector.domain.creation.assets import AssetProvenance
from opendirector.domain.creation.commands import parse_command
from opendirector.infrastructure.creation_projects import CreationProjects
from opendirector.infrastructure.local_projects import LocalProjects
from opendirector.wiring import configure_runtime

FPS, WIDTH, HEIGHT = 24, 320, 180
NAMES = ('head', 'middle', 'tail')
BOX = (82, 115, 156, 44)


def ffmpeg(*args, data=None):
    return subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', *map(str, args)],
                          input=data, stdout=subprocess.PIPE, check=True).stdout


def make_source(path, number):
    image = Image.new('RGB', (WIDTH, HEIGHT), ['#133548', '#492457', '#134339'][number])
    draw = ImageDraw.Draw(image)
    draw.text((21, 21), f'0{number + 1}   {NAMES[number].upper()}', fill='white',
              font=ImageFont.load_default(size=27))
    draw.text((160, 137), 'SAMPLE', anchor='mm', fill='white', font=ImageFont.load_default(size=24))
    # A quiet, seeded noise signal makes audio-packet comparisons meaningful.
    ffmpeg('-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WIDTH}x{HEIGHT}', '-r', FPS, '-i', 'pipe:0',
           '-f', 'lavfi', '-i', f'anoisesrc=r=48000:d=1:a=0.002:s={number + 1}',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-threads', 1, '-crf', 10, '-c:a', 'aac', path,
           data=image.tobytes() * FPS)


def erase(source, output):
    x, y, w, h = BOX
    ffmpeg('-i', source, '-vf', f'delogo=x={x}:y={y}:w={w}:h={h}',
           '-c:v', 'libx264', '-threads', 1, '-crf', 10, '-c:a', 'copy', output)


def decode(path):
    data = ffmpeg('-i', path, '-map', '0:v:0', '-fps_mode', 'passthrough',
                  '-pix_fmt', 'gray', '-f', 'rawvideo', 'pipe:1')
    return np.frombuffer(data, np.uint8).reshape(-1, HEIGHT, WIDTH)


def audio_hash(path):
    return hashlib.sha256(ffmpeg('-i', path, '-map', '0:a:0', '-c:a', 'copy',
                                 '-f', 'adts', 'pipe:1')).hexdigest()


def check_media(original, edited):
    x, y, w, h = BOX
    before, after = decode(original), decode(edited)
    if len(before) != FPS or before.shape != after.shape:
        raise ValueError('unexpected_frame_count')
    region = np.zeros((HEIGHT, WIDTH), bool)
    region[y:y+h, x:x+w] = True
    drift = np.abs(after[:, ~region].astype(float) - before[:, ~region]).mean()
    # Only valid for the white test label on this controlled dark background.
    evidence = dict(frames=len(before), brightBefore=int((before[:, region] > 180).sum()),
                    brightAfter=int((after[:, region] > 180).sum()), outsideMeanDelta=round(float(drift), 4),
                    audioPacketsMatch=audio_hash(original) == audio_hash(edited))
    if not (evidence['brightBefore'] > 0 and evidence['brightAfter'] == 0
            and drift < 1 and evidence['audioPacketsMatch']):
        raise ValueError(evidence)
    return evidence


def audit_render(original, rendered, requested):
    """Score the exported file against the original and the frozen request alone."""
    before, after = decode(original), decode(rendered)
    if len(before) != FPS * len(NAMES) or before.shape != after.shape:
        raise ValueError('unexpected_render_length')
    x, y, w, h = BOX
    region = np.zeros((HEIGHT, WIDTH), bool)
    region[y:y+h, x:x+w] = True
    problems = []
    for index, name in enumerate(NAMES):
        start = index * FPS
        segment = slice(start, start + FPS)
        src, dst = before[segment], after[segment]
        if name in requested:
            # Every frame must lose the test label, with low error outside the box.
            missing = (dst[:, region] > 180).any(axis=1)
            delta = np.abs(dst[:, ~region].astype(float) - src[:, ~region]).mean(axis=1)
            bad = missing | (delta >= 1)
        else:
            bad = (src != dst).any(axis=(1, 2))
        if bad.any():
            problems.append(dict(clipId=name, frames=(start + np.flatnonzero(bad)).tolist()))
    same_audio = audio_hash(original) == audio_hash(rendered)
    return dict(status='fail' if problems or not same_audio else 'pass',
                targets=list(requested), audioPacketsMatch=same_audio, problems=problems)


def run(out):
    configure_runtime()
    out.mkdir(parents=True, exist_ok=False)
    pid, editor, session, task_id = uuid4(), uuid4(), str(uuid4()), uuid4()
    store = CreationProjects(LocalProjects(out / 'workspace'))
    tools = CreationToolAssets(store)
    media, candidates, checks, calls, trace, operations = {}, {}, {}, [], [], []

    def execute(kind, versions=(), **payload):
        command = parse_command(dict(type=kind, projectId=pid, commandId=uuid4(),
                                     expectedVersions=versions, payload=payload))
        if kind != 'project.create':
            store.open(pid, session)
        receipt = store.execute(command, session=session if kind != 'project.create' else None, source='agent')
        if receipt.status != 'applied':
            raise RuntimeError(receipt)
        operations.append(receipt.model_dump(mode='json'))

    execute('project.create', name='Local edit replay')
    store.open(pid, session)
    clips = []
    for i, name in enumerate(NAMES):
        path = out / f'{name}.mp4'
        make_source(path, i)
        row = tools.import_file(pid, uuid4(), path.name, path.read_bytes(), session,
                                provenance=AssetProvenance(source='upload'))
        asset = tools.assets.get(pid, row['id'])
        media[asset.id] = path
        clips.append(dict(id=name, resource=dict(title=name, asset=asset_ref(asset), durationSeconds=1),
                          inPoint=0, outPoint=1))
    doc = dict(kind='timeline', projectId=pid, id=editor,
               data=dict(fps=FPS, width=WIDTH, height=HEIGHT, tracks=[
                   dict(id='visual', kind='visual', title='Visual', clips=clips)]))
    execute('creation.batch', operations=[
        dict(type='editor.create', payload=dict(document=doc)),
        dict(type='canvas.show', payload=dict(item=dict(id=uuid4(), projectId=pid, kind='timeline',
             binding=dict(role='editor', objectRef=dict(id=editor, kind='timeline')))))])

    def prepare(name):
        ref = clips[NAMES.index(name)]['resource']['asset']
        result = out / f'{name}-clean.mp4'
        erase(media[ref.assetId], result)
        checks[name] = check_media(media[ref.assetId], result)
        task = dict(id=str(uuid4()), projectId=str(pid), sourceAssetIds=[str(ref.assetId)])
        row = tools.import_output(task, uuid4(), result.name, result.read_bytes())
        asset = tools.assets.get(pid, row['id'])
        media[asset.id] = result
        candidates[name] = asset_ref(asset).model_dump(mode='json')
        calls.append(dict(clipId=name, tool='ffmpeg.delogo', taskId=task['id'], output=candidates[name]))

    def review(names, revision, expected):
        # Keep the requested scope independent of the list of completed tools.
        args = dict(type='timeline.reviewLocalEdit', editorId=str(editor), baseRevision=1,
                    expectedRevision=revision, targets=[dict(clipId=n, candidate=candidates.get(n)) for n in names])
        query = parse_query(pid, task_id, f'review-{len(trace)}', args)
        result = asyncio.run(CreationCanvas(store).query(query))
        trace.append(dict(query=query.model_dump(mode='json'), result=result))
        if result['status'] != expected:
            raise RuntimeError(result)
        return result

    def apply(report):
        # Only exercise automated recovery on this disposable, pre-authorized fixture.
        live = store.snapshot(pid).editorDocuments[0]
        if live.revision != report['expectedRevision'] or not report['rebind']:
            raise ValueError('missing_or_stale_plan')
        data = live.model_dump(mode='json')
        approved = {r['clipId']: r['asset'] for r in report['rebind']}
        for item in data['data']['tracks'][0]['clips']:
            if item['id'] in approved:
                item['resource']['asset'] = approved[item['id']]
        execute('editor.save', [dict(id=editor, objectType='editor_document', revision=live.revision)],
                document=data)

    def preview(label):
        # Only for our 3 x 1s fixture. Read the stored references, not the proposed plan.
        saved = store.snapshot(pid).editorDocuments[0]
        paths = [media[c.resource.asset.assetId] for c in saved.data.tracks[0].clips]
        listing = out / f'{label}.txt'
        listing.write_text(''.join(f"file '{p.name}'\n" for p in paths), encoding='utf-8')
        target = out / f'{label}.mp4'
        ffmpeg('-f', 'concat', '-safe', 1, '-i', listing, '-c', 'copy', target)
        if not np.array_equal(decode(target), np.concatenate([decode(p) for p in paths])):
            raise ValueError('preview_frames_mismatch')

    preview('original')
    prepare('middle')
    apply(review(['middle'], 1, 'fail'))
    prepare('head')  # The worker finished, but the timeline still uses the original.
    preview('middle-only')
    review(['middle'], 2, 'pass')
    partial = review(NAMES, 2, 'fail')
    actions = {r['clipId']: r['reason'] for r in partial['findings']}
    if actions != dict(head='ready_not_applied', middle='applied', tail='inspect_execution'):
        raise RuntimeError(actions)
    # The controlled task log, not a missing asset alone, proves no tail job was launched.
    if not any(c['clipId'] == 'tail' for c in calls):
        prepare('tail')
    apply(review(NAMES, 2, 'fail'))
    store = CreationProjects(LocalProjects(out / 'workspace'))
    review(NAMES, 3, 'pass')
    review(['middle'], 3, 'fail')
    review(NAMES, 2, 'unknown')
    preview('all-three')

    # Preflight is independent of the timeline references. A stale, correctly
    # encoded file must fail even after the saved timeline passes review.
    original = out / 'original.mp4'
    middle, final = out / 'middle-only.mp4', out / 'all-three.mp4'
    audits = dict(middle=audit_render(original, middle, ['middle']),
                  stale=audit_render(original, middle, NAMES),
                  final=audit_render(original, final, NAMES))
    if ([a['status'] for a in audits.values()] != ['pass', 'fail', 'pass']
            or [p['clipId'] for p in audits['stale']['problems']] != ['head', 'tail']):
        raise ValueError(audits)

    # Use the actual publication command. Only the renderer is fixture-specific.
    assets = CreationToolAssets(store)
    row = assets.import_file(pid, uuid4(), final.name, final.read_bytes(), session,
                             provenance=AssetProvenance(source='upload'))
    output = assets.assets.get(pid, row['id'])
    state = store.snapshot(pid)
    item, saved = state.canvasItems[0], state.editorDocuments[0]
    versions = [dict(id=obj.id, objectType=kind, revision=obj.revision)
                for kind, obj in [('canvas_item', item), ('editor_document', saved), ('asset', output)]]
    execute('timeline.publishRender', versions, itemId=item.id, editorId=editor,
            asset=asset_ref(output), outputId=uuid4(), title='Local edit replay')
    reopened = CreationProjects(LocalProjects(out / 'workspace'))
    published = CreationToolAssets(reopened).assets
    stream, asset = published.open_media(pid, output.id)
    with stream:
        same_bytes = stream.read() == final.read_bytes()
    proof = asset.provenance
    if not (same_bytes and proof.source == 'rendered' and proof.editorDocumentId == editor
            and proof.editorRevision == saved.revision and proof.sources == timeline_source_refs(saved.data)):
        raise ValueError('published_render_mismatch')
    publication = dict(assetId=str(output.id), editorRevision=proof.editorRevision,
                       verifiedSources=len(proof.sources), bytesMatch=same_bytes)
    summary = dict(engine='ffmpeg.delogo', framesPerPreview=FPS * len(NAMES),
                   checks=[step['result']['status'] for step in trace], sameRevision=actions,
                   renderAudits=audits, publication=publication,
                   additionalToolCalls=[c['clipId'] for c in calls[2:]], mediaChecks=checks)
    (out / 'report.json').write_text(json.dumps(dict(taskId=str(task_id), summary=summary,
        tools=calls, receipts=operations, trace=trace), indent=2) + '\n', encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Fresh output directory')
    print(json.dumps(run(parser.parse_args().output.resolve()), indent=2))
