"""Regression tests for a read-only review of approved timeline replacements."""
import asyncio
from functools import lru_cache
import json
from pathlib import Path
import runpy
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from opendirector.agent.gateway import ToolGateway
from opendirector.agent.tools import parse_query, tools
from opendirector.application.creation.creation_canvas import CreationCanvas, asset_ref
from opendirector.application.media_tools.creation_tool_assets import CreationToolAssets
from opendirector.domain.creation.commands import TimelineEditReviewQuery
from opendirector.infrastructure.creation_projects import CreationProjects
from opendirector.infrastructure.local_projects import LocalProjects
from opendirector_api.main import create_app
from project_paths import project_dir
from test_agent_artifacts import make_publication_case
from test_creation_canvas_service import send, ver
from test_creation_timeline_render import clip

pytestmark = [pytest.mark.cpu, pytest.mark.requires_ffmpeg]

video = lru_cache(maxsize=4)(clip)


def register(project, color, parent=None, duration=2):
    store, pid, session = project
    files = CreationToolAssets(store)
    if parent is None:
        record = files.import_file(pid, uuid4(), color+'.mp4', video(duration, color=color), session)
    else:
        task = dict(id=str(uuid4()), projectId=str(pid), sourceAssetIds=[str(parent['assetId'])])
        record = files.import_output(task, uuid4(), color+'.mp4', video(duration, color=color))
    return asset_ref(files.assets.get(pid, record['id'])).model_dump(mode='json')


def setup_case(tmp_path):
    business, run, _ = make_publication_case(tmp_path)
    store, pid, session = project = business.projects, run.project_id, run.session
    source = register(project, 'blue')
    candidate = register(project, 'green', source)
    # Same source and trim used twice. Only the second occurrence may change.
    clips = [dict(id=name, resource=dict(asset=source, title=name), speed=2, inPoint=.5, outPoint=1.5)
             for name in ('keep', 'change')]
    doc = dict(id=uuid4(), projectId=pid, kind='timeline', data=dict(width=64, height=64, fps=24,
               tracks=[dict(kind='visual', id='v', title='video', clips=clips)]))
    store.open(pid, session)
    receipt = send(*project[:2], 'editor.create', session=session, document=doc)
    assert receipt.status == 'applied', receipt
    args = dict(type='timeline.reviewLocalEdit', editorId=str(doc['id']), baseRevision=1, expectedRevision=1,
                targets=[dict(clipId='change', candidate=candidate)])
    return business, run, args, source


def save(project, mutate, basis=None):
    store, pid, session = project
    current = basis or store.snapshot(pid).editorDocuments[0]
    data = current.model_dump(mode='json')
    mutate(data['data']['tracks'][0]['clips'])
    store.open(pid, session)
    return send(store, pid, 'editor.save', session=session, document=data,
                versions=[ver('editor_document', current)])


def check(store, pid, args, revision):
    query = parse_query(pid, uuid4(), 'review', dict(args, expectedRevision=revision))
    return asyncio.run(CreationCanvas(store).query(query))


def test_agent_and_http_share_read_only_review(tmp_path):
    business, run, args, _ = setup_case(tmp_path)
    pid, store = run.project_id, business.projects
    state = store.snapshot(pid)
    gateway = ToolGateway(business, run)
    result = asyncio.run(gateway.call('review', 'query', args))
    assert not result.error, result
    with TestClient(create_app(store.local), headers={'X-OpenDirector-Request': '1'}) as client:
        response = client.post(f'/api/creation/projects/{pid}/queries',
                               json=dict(args, projectId=str(pid), queryId=str(uuid4())))
        assert response.status_code == 200, response.text
        assert response.json() == result.value
    assert store.snapshot(pid) == state
    report = result.value
    assert report['status'] == 'fail'
    assert [r['reason'] for r in report['findings']] == ['protected', 'ready_not_applied']
    assert report['findings'][1]['timelineWindow'] == [.5, 1]
    assert report['findings'][1]['sourceWindow'] == [.5, 1.5]
    assert report['rebind'] == [dict(clipId='change', asset=args['targets'][0]['candidate'])]


def test_same_saved_revision_opposite_instructions_and_reopen(tmp_path):
    business, run, args, _ = setup_case(tmp_path)
    project = business.projects, run.project_id, run.session
    candidate = args['targets'][0]['candidate']
    assert save(project, lambda clips: clips[1]['resource'].update(asset=candidate)).status == 'applied'
    cold = CreationProjects(LocalProjects(business.projects.local.repository))
    assert check(cold, run.project_id, args, 2)['status'] == 'pass'
    both = dict(args, targets=[*args['targets'], dict(clipId='keep')])
    report = check(cold, run.project_id, both, 2)
    assert report['status'] == 'fail' and not report['rebind']
    assert report['findings'][0]['reason'] == 'inspect_execution'
    unknown = check(cold, run.project_id, dict(args, targets=[dict(clipId='change')]), 2)
    assert unknown['status'] == 'unknown' and not unknown['rebind']


def test_hand_edit_blocks_review_and_stale_save(tmp_path):
    business, run, args, _ = setup_case(tmp_path)
    store, pid, session = project = business.projects, run.project_id, run.session
    basis = store.snapshot(pid).editorDocuments[0]
    assert check(store, pid, args, 1)['rebind']
    assert save(project, lambda clips: clips[1].update(volume=.375)).status == 'applied'
    stale = check(store, pid, args, 1)
    assert stale['status'] == 'unknown' and stale['reason'] == 'revision_changed' and not stale['rebind']
    now = check(store, pid, args, 2)
    assert now['status'] == 'fail' and not now['rebind']
    assert now['findings'][1]['reason'] == 'clip_settings_changed'
    stale_write = save(project, lambda clips: clips[1]['resource'].update(asset=args['targets'][0]['candidate']), basis)
    assert stale_write.status == 'rejected'
    assert store.snapshot(pid).editorDocuments[0].data.tracks[0].clips[1].volume == .375


@pytest.mark.parametrize('change,reason', [
    ('other', 'protected_changed'), ('order', 'layout_changed'),
    ('trim', 'clip_settings_changed'), ('speed', 'clip_settings_changed'),
])
def test_protected_changes_suppress_recovery(tmp_path, change, reason):
    business, run, args, _ = setup_case(tmp_path)
    project = business.projects, run.project_id, run.session
    operations = dict(other=lambda c: c[0]['resource'].update(asset=args['targets'][0]['candidate']),
                      order=lambda c: c.reverse(), trim=lambda c: c[1].update(inPoint=0),
                      speed=lambda c: c[0].update(speed=1))
    assert save(project, operations[change]).status == 'applied'
    result = check(*project[:2], args, 2)
    assert result['status'] == 'fail' and not result['rebind']
    assert reason in [result['reason'], *(r['reason'] for r in result['findings'])]


def test_exact_versions_scope_provenance_duration_and_missing_bytes(tmp_path):
    business, run, args, src = setup_case(tmp_path)
    project = business.projects, run.project_id, run.session
    right = args['targets'][0]['candidate']

    def verify(reason, clip_id='change', **fields):
        target = dict(clipId=clip_id, candidate={**right, **fields})
        result = check(*project[:2], dict(args, targets=[target]), 1)
        assert result['status'] == 'unknown' and not result['rebind']
        assert reason in [result['reason'], *(r['reason'] for r in result['findings'])]

    verify('unbound_target', 'not-a-clip')
    verify('candidate_unavailable', revision=2)
    verify('candidate_unavailable', assetId=str(uuid4()))
    verify('candidate_unavailable', fingerprint='sha256:'+'7'*64)
    verify('unverified_source', **src)
    verify('unverified_source', **register(project, 'red', right))
    verify('incompatible_media', **register(project, 'green', src, duration=3))
    (project_dir(project[0], project[1]) / 'assets' / right['assetId']).unlink()
    verify('candidate_unavailable')


def test_query_schema_rejects_ambiguous_scope_and_keeps_nested_tool_fields():
    item = dict(clipId='target')
    args = dict(queryId=uuid4(), projectId=uuid4(), type='timeline.reviewLocalEdit',
                editorId=uuid4(), baseRevision=2, expectedRevision=2, targets=[item])
    for invalid in (dict(targets=[]), dict(targets=[item, item]), dict(expectedRevision=1),
                    dict(targets=[dict(item, extra=True)])):
        with pytest.raises(ValidationError):
            TimelineEditReviewQuery.model_validate({**args, **invalid})
    query = next(t['function']['parameters'] for t in tools() if t['function']['name'] == 'query')
    branch = query['$defs']['TimelineEditReviewQuery']
    assert not {'queryId', 'projectId'}.intersection(branch['properties'])
    assert {'editorId', 'baseRevision', 'expectedRevision', 'targets'} <= set(branch['required'])
    assert 'clipId' in query['$defs']['LocalEditTarget']['required']


def test_another_valid_candidate_cannot_replace_the_selected_one(tmp_path):
    business, run, args, source = setup_case(tmp_path)
    project = business.projects, run.project_id, run.session
    other = register(project, 'yellow', source)
    assert save(project, lambda clips: clips[1]['resource'].update(asset=other)).status == 'applied'
    result = check(*project[:2], args, 2)
    assert result['status'] == 'fail' and not result['rebind']
    assert result['findings'][1]['reason'] == 'different_replacement'
    # The same file passes only after explicit selection.
    changed = dict(args, targets=[dict(clipId='change', candidate=other)])
    assert check(*project[:2], changed, 2)['status'] == 'pass'


def test_tampered_media_cannot_produce_a_rebind_plan(tmp_path):
    business, run, args, _ = setup_case(tmp_path)
    store, pid = business.projects, run.project_id
    assert check(store, pid, args, 1)['rebind']
    candidate = project_dir(store, pid) / 'assets' / args['targets'][0]['candidate']['assetId']
    original = candidate.read_bytes()
    candidate.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    result = check(store, pid, args, 1)
    assert result['status'] == 'unknown' and not result['rebind']
    assert result['findings'][1]['reason'] == 'candidate_unavailable'


def test_three_real_clips_recover_only_the_missing_output(tmp_path):
    script = Path(__file__).resolve().parents[3] / 'scripts' / 'bench_local_edit.py'
    output = tmp_path / 'evidence'
    summary = runpy.run_path(str(script))['run'](output)
    assert summary['checks'] == ['fail', 'pass', 'fail', 'fail', 'pass', 'fail', 'unknown']
    assert summary['additionalToolCalls'] == ['tail']
    trace = json.loads((output / 'report.json').read_text())['trace']
    assert [r['clipId'] for r in trace[3]['result']['rebind']] == ['head', 'tail']
    assert trace[4]['result']['observedRevision'] == 3
    assert [r['reason'] for r in trace[5]['result']['findings']] == ['protected_changed', 'applied', 'protected_changed']
    assert all(r['audioPacketsMatch'] and r['brightAfter'] == 0 for r in summary['mediaChecks'].values())
    audits = summary['renderAudits']
    assert audits['middle']['status'] == audits['final']['status'] == 'pass'
    assert audits['stale']['status'] == 'fail'
    assert audits['stale']['problems'] == [dict(clipId='head', frames=list(range(24))),
                                         dict(clipId='tail', frames=list(range(48, 72)))]
    assert summary['publication']['editorRevision'] == 3
    assert summary['publication']['bytesMatch'] and summary['publication']['verifiedSources'] == 3
