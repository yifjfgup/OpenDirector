"""Read-only review of local, source-clock-preserving timeline replacements.

The caller supplies the authorized clip occurrences and already selected asset
versions. Neither membership in the library nor a tool receipt implies adoption.
"""
from functools import lru_cache

from opendirector.application.library.creation_assets import CreationAssets
from opendirector.application.timeline.creation_timeline import timeline_source_refs
from opendirector.domain.creation.assets import Asset, AssetRef
from opendirector.domain.creation.commands import TimelineEditReviewQuery
from opendirector.domain.creation.editors import TimelineDocument
from opendirector.domain.creation.project import ProjectSnapshot
from opendirector.domain.creation.validation import ContractError
from opendirector.domain.projects import ProjectError
from opendirector.domain.rule_facts import TIMELINE_DURATION_EPSILON


def _timeline(snapshot, editor_id):
    return next((doc for doc in snapshot.editorDocuments
                 if doc.id == editor_id and isinstance(doc, TimelineDocument)), None)


def _basis(projects, query, current):
    if current.revision == query.baseRevision:
        return current
    for record in projects.records(query.projectId):
        doc = _timeline(record.snapshot, query.editorId)
        if doc and doc.revision == query.baseRevision:
            return doc
    return None


def _visual(doc):
    return next(track for track in doc.data.tracks if track.kind == 'visual')


def _layout(doc):
    # Exclude the resource picker and titles. Protect timing, text, audio
    # tracks, track order and the identity of every visual occurrence.
    d = doc.data
    tracks = tuple((t.id, t.kind, t.muted, t.clips if t.kind == 'audio' else tuple(c.id for c in t.clips))
                   for t in d.tracks)
    return d.fps, d.width, d.height, d.fonts, d.overlays, tracks


def _source_link(source: AssetRef, ref: AssetRef, candidate: Asset, jobs) -> bool:
    proof = candidate.provenance
    if source not in proof.sources or ref.fingerprint == source.fingerprint:
        return False
    if proof.source == 'generated':
        job = jobs.get(proof.jobId)
        return bool(job and job.status == 'succeeded' and job.asset == ref
                    and job.inputFingerprint == proof.inputFingerprint
                    and any(r.asset == source for r in job.inputSnapshot.references))
    return proof.source in {'edited', 'manual'} and proof.toolTaskId is not None


def review_local_edit(projects, snapshot: ProjectSnapshot, query: TimelineEditReviewQuery):
    """Review pinned references, without writing or re-submitting a job."""
    current = _timeline(snapshot, query.editorId)
    report = dict(scope='timeline_references', projectId=query.projectId, editorId=query.editorId,
                  baseRevision=query.baseRevision, expectedRevision=query.expectedRevision,
                  observedRevision=current.revision if current else None, findings=[], rebind=[])

    def stop(reason, status='unknown'):
        return dict(report, status=status, reason=reason)

    if current is None:
        return stop('timeline_missing')
    if current.revision != query.expectedRevision:
        return stop('revision_changed')
    before = _basis(projects, query, current)
    if before is None:
        return stop('basis_missing')
    targets = {t.clipId: t.candidate for t in query.targets}
    original = _visual(before).clips
    if not targets.keys() <= {c.id for c in original if c.resource.asset.kind == 'video'}:
        return stop('unbound_target')
    if _layout(current) != _layout(before):
        return stop('layout_changed', 'fail')

    assets = {asset.id: asset for asset in snapshot.assets}
    jobs = {job.id: job for job in snapshot.jobs}
    files = CreationAssets(projects)
    try:
        read = files.snapshot_media_reader(snapshot)
    except (ProjectError, OSError):
        return stop('media_unavailable')
    connected = {c.slotId for c in current.inputConnections}

    @lru_cache(maxsize=None)
    def available(ref):
        asset = assets.get(ref.assetId)
        if not asset or (asset.kind, asset.revision, asset.fingerprint) != (ref.kind, ref.revision, ref.fingerprint):
            return False
        try:
            files.check_reference_media(*read(ref.assetId))
        except (ProjectError, ContractError, UnicodeError, OSError):
            return False
        return True

    if any(not available(ref) for ref in timeline_source_refs(current.data) if ref.kind != 'video'):
        return stop('dependency_unavailable')

    def check(old, new):
        source, used = old.resource.asset, new.resource.asset
        if old.model_copy(update={'resource': new.resource}) != new:
            return 'fail', 'clip_settings_changed'
        if old.id not in targets and used != source:
            return 'fail', 'protected_changed'
        if not available(source):
            return 'unknown', 'source_unavailable'
        if old.id not in targets:
            return 'pass', 'protected'
        ref = targets[old.id]
        if ref is None:
            if used == source:
                return 'fail', 'inspect_execution'
            return 'unknown', 'candidate_unconfirmed'
        if ref.kind != 'video' or not available(ref):
            return 'unknown', 'candidate_unavailable'
        output = assets[ref.assetId]
        if not _source_link(source, ref, output, jobs):
            return 'unknown', 'unverified_source'
        meta = output.metadata
        original_meta = assets[source.assetId].metadata
        if (meta.durationSeconds is None or original_meta.durationSeconds is None
                or None in (meta.width, meta.height, meta.hasAudio)
                or abs(meta.durationSeconds - original_meta.durationSeconds) > TIMELINE_DURATION_EPSILON
                or old.outPoint > meta.durationSeconds + TIMELINE_DURATION_EPSILON
                or (meta.width, meta.height, meta.hasAudio) !=
                (original_meta.width, original_meta.height, original_meta.hasAudio)):
            return 'unknown', 'incompatible_media'
        if used == ref:
            return 'pass', 'applied'
        if used != source:
            return 'fail', 'different_replacement'
        if old.id in connected:
            return 'unknown', 'connected_source'
        return 'fail', 'ready_not_applied'

    rows = report['findings']
    start = 0.0
    for old, new in zip(original, _visual(current).clips, strict=True):
        end = start + old.duration()
        status, reason = check(old, new)
        rows.append(dict(clipId=old.id, targeted=old.id in targets, status=status, reason=reason,
                         sourceWindow=[old.inPoint, old.outPoint], timelineWindow=[start, end],
                         source=old.resource.asset, used=new.resource.asset, candidate=targets.get(old.id)))
        start = end

    # Propose an all-or-nothing reference fix only when nothing else changed.
    unresolved = [r for r in rows if r['status'] != 'pass']
    if not unresolved:
        return stop('references_match', 'pass')
    if all(r['reason'] == 'ready_not_applied' for r in unresolved):
        report['rebind'] = [dict(clipId=r['clipId'], asset=r['candidate']) for r in unresolved]
    if any(r['status'] == 'unknown' for r in unresolved):
        return stop('evidence_incomplete')
    return stop('references_mismatch', 'fail')
