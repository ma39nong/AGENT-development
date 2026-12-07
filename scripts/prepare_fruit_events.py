"""Audit saved normal fine layers and export split-locked fruit-event data.

Cycle handoffs are reviewed annotation boundaries, NOT successful deliveries.
Missing event outcomes/timestamps remain null in the human review queue.
No model inference, training, source mutation, or held-out media decoding.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def jsonl(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def binding(coarse):
    rows = [{k: r[k] for k in ('start_frame', 'end_frame', 'label', 'reviewed')}
            for r in coarse['segments']]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def validate_fine(fine, coarse):
    source = fine['source']
    if any(source[k] != coarse['source'][k]
           for k in ('source_recording_id', 'episode_index', 'length', 'fps')):
        raise ValueError('fine/coarse identity mismatch')
    if not fine.get('saved_at') or fine.get('inherited'):
        raise ValueError('fine layer is not an explicit saved normal review')
    if fine.get('coarse_binding', {}).get('sha256') != binding(coarse):
        raise ValueError('stale coarse binding')
    if (not coarse.get('saved_at') or coarse.get('inherited') or
            [s['label'] for s in coarse['segments']] !=
            ['pickup', 'harvest', 'adjust', 'harvest', 'return']):
        raise ValueError('unsupported coarse review')
    for doc in (fine, coarse):
        end = 0
        for s in doc['segments']:
            a, b = s['start_frame'], s['end_frame']
            if (type(a) is not int or type(b) is not int or a != end or
                    not a < b <= source['length'] or s.get('reviewed') is not True):
                raise ValueError('unreviewed/noncontiguous/out-of-range segments')
            for key, frame in [('start_seconds', a), ('end_seconds', b)]:
                if key in s and abs(s[key] - frame / source['fps']) > 1e-6:
                    raise ValueError('seconds/frame clock mismatch')
            end = b
        if end != source['length']:
            raise ValueError('incomplete recording coverage')
    cycles = []
    for phase, parent in enumerate(coarse['segments'], 1):
        children = [s for s in fine['segments'] if s['start_frame'] < parent['end_frame']
                    and s['end_frame'] > parent['start_frame']]
        if any(s['label'] == 'harvest_wait' for s in children):
            raise ValueError('legacy harvest_wait needs review before current-cycle export')
        if (not children or children[0]['start_frame'] != parent['start_frame'] or
                children[-1]['end_frame'] != parent['end_frame'] or
                any(s['label'] != parent['label'] for s in children) or
                (parent['label'] != 'harvest' and len(children) != 1)):
            raise ValueError('fine layer differs from coarse ranges')
        if parent['label'] == 'harvest':
            for i, s in enumerate(children):
                cycles.append((phase, i + 1, i == len(children) - 1, s))
    return cycles


def sample_frames(cutoff, fps, seconds=8, count=16):
    """cutoff is exclusive; always include the last observable source frame."""
    first = max(0, cutoff - round(seconds * fps))
    last = cutoff - 1
    if cutoff < 1:
        raise ValueError('empty causal window')
    n = min(count, cutoff - first)
    return sorted({round(first + (last - first) * i / max(1, n - 1)) for i in range(n)})


def handoff_samples(rid, split, cycles, source, videos):
    """Only internal handoffs: final coarse endpoints are not release events."""
    fps = source['fps']
    boundaries = [(s['end_frame'], f'{rid}:p{p}:c{i}')
                  for p, i, last, s in cycles if not last]
    cutoffs = sorted({min(source['length'], max(1, b + round(delta * fps)))
                      for b, _ in boundaries for delta in (-1, 1, 2.5)})
    rows = []
    for cutoff in cutoffs:
        # Last two seconds refer to annotation handoffs, not physical releases.
        recent = [(b, event_id) for b, event_id in boundaries
                  if max(0, cutoff - round(2 * fps)) <= b < cutoff]
        frames = sample_frames(cutoff, fps)
        answer = {'cycle_handoffs': [
            {'seconds_before_cutoff': round((cutoff - b) / fps, 4)} for b, _ in recent]}
        prompt = ('观察按时间排序的头部与摘果手腕画面。只报告窗口结束前最近2秒内，'
                  '按人工逐颗周期定义发生的“上一颗处理结束并交接下一颗”的内部交接。'
                  '不把采摘轮次结束当作单颗交接，不推断成功入盘、实际释放时刻或累计成功数。'
                  '返回JSON：{"cycle_handoffs":[{"seconds_before_cutoff":数值}]}；没有则返回空数组。'
                  f'画面覆盖截止前{(cutoff-frames[0])/fps:.4f}秒，最后一帧距截止{1/fps:.4f}秒。')
        rows.append({'sample_id': f'{rid}:handoff:{cutoff}', 'source_recording_id': rid,
                     'split': split, 'task': 'reviewed_cycle_handoff_not_delivery',
                     'source_first_frame': frames[0], 'source_end_frame_exclusive': cutoff,
                     'source_frame_indices': frames, 'fps': fps, 'videos': videos,
                     'event_ids': [e for _, e in recent], 'prompt': prompt,
                     'answer': json.dumps(answer, ensure_ascii=False),
                     'history_items': [], 'success_count_supervision': False})
    return rows


def protected_files(repo, lock):
    files = [lock]
    files += list((repo / 'configs').glob('*.json'))
    files += list((repo / 'data/derived').glob('*/*.jsonl'))
    files += list((repo / 'data/derived').glob('*/summary.json'))
    files += list((repo / 'runs').glob('*/best/adapter_model.safetensors'))
    files += list((repo / 'runs').glob('*/best/adapter_config.json'))
    return {str(p.resolve()): digest(p) for p in sorted(set(files))}


def prepare(workspace, lock_path, output, repo, materialize=False):
    if output.exists():
        raise ValueError('output exists; use a new version directory')
    lock = json.loads(lock_path.read_text())
    locked = {r['source_recording_id']: r for r in lock['recordings']}
    if len(locked) != len(lock['recordings']):
        raise ValueError('duplicate ID in frozen split')
    if dict(Counter(r['split'] for r in locked.values())) != lock['counts']:
        raise ValueError('frozen split counts differ')
    protected = protected_files(repo, lock_path)
    selected = {}
    for p in sorted(workspace.glob('stages/*/coarse.json')):
        coarse = json.loads(p.read_text())
        remote = coarse['source'].get('remote_source', {}).get('dataset', '')
        if '/subtask-roi/' not in remote or not remote.endswith('_normal'):
            continue
        rid = coarse['source']['source_recording_id']
        if rid in selected:
            raise ValueError('duplicate active normal recording')
        selected[rid] = (p, coarse)
    if set(locked) - set(selected):
        raise ValueError('some frozen recording IDs are absent from workspace')
    extra = set(selected) - set(locked)
    if len(selected) != 209 or len(extra) != 5:
        raise ValueError(f'expected 204 locked plus 5 extra; got {len(selected)} and {len(extra)}')
    output.mkdir(parents=True)
    (output / 'snapshots').mkdir()
    rows, events, samples, issues = [], [], {'train': [], 'val': []}, []
    sources_before = {}
    for rid, (cp, coarse) in selected.items():
        source = coarse['source']
        split = locked[rid]['split'] if rid in locked else 'observational_holdout'
        if rid in locked and source['length'] != locked[rid]['length']:
            raise ValueError('locked frame count differs')
        fp = cp.parent / 'fine.json'
        sources_before[str(cp)] = digest(cp)
        row = {'source_recording_id': rid, 'split': split,
               'package': source['remote_source']['dataset'].split('/subtask-roi/')[-1],
               'episode_index': source['episode_index'], 'frames': source['length'],
               'fps': source['fps'], 'workspace_episode_id': cp.parent.name,
               'coarse_path': str(cp), 'coarse_sha256': digest(cp),
               'fine_path': str(fp), 'fine_saved': fp.exists()}
        if fp.exists():
            sources_before[str(fp)] = digest(fp)
            row['fine_sha256'] = sources_before[str(fp)]
        if split not in samples:
            row['audit_status'] = 'heldout_sealed_metadata_only'
            rows.append(row)
            continue
        if not fp.exists():
            row['audit_status'] = 'missing_saved_fine'
            proposal = workspace / 'fine-proposals' / (cp.parent.name + '.json')
            row['unreviewed_proposal_exists'] = proposal.exists()
            issues.append({**row, 'action': '审核并保存现有细草稿；不自动提升为人工真值'})
            rows.append(row)
            continue
        fine = json.loads(fp.read_text())
        try:
            cycles = validate_fine(fine, coarse)
        except (ValueError, KeyError, TypeError) as exc:
            row['audit_status'] = 'invalid_fine'
            row['error'] = str(exc)
            issues.append(row.copy())
            rows.append(row)
            continue
        (output / 'snapshots' / (rid + '.fine.json')).write_bytes(fp.read_bytes())
        (output / 'snapshots' / (rid + '.coarse.json')).write_bytes(cp.read_bytes())
        root = Path(source['dataset'])
        info = json.loads((root / 'meta/info.json').read_text())
        eps = [json.loads(s) for s in (root / 'meta/episodes.jsonl').read_text().splitlines() if s.strip()]
        episode = next(e for e in eps if e['episode_index'] == source['episode_index'])
        if (episode['source_recording_id'] != rid or episode['length'] != source['length'] or
                abs(info['fps'] - source['fps']) > 1e-6):
            raise ValueError('dataset metadata identity/frame clock mismatch')
        videos = {}
        for camera in ('cam0', 'cam2'):
            relative = info['video_path'].format(episode_chunk=source['episode_index'] // info.get('chunks_size', 1000),
                                                episode_index=source['episode_index'],
                                                video_key='observation.images.' + camera)
            vp = root / relative
            if not vp.resolve().is_relative_to(root.resolve()):
                raise ValueError('video path escapes dataset')
            expected = source['sha256'][relative]
            if digest(vp) != expected:
                raise ValueError('video SHA differs from annotation-bound bytes')
            videos[camera] = {'path': str(vp), 'sha256': expected}
        row.update(audit_status='reviewed_cycles_valid', cycle_count=len(cycles),
                   internal_handoff_count=sum(not last for _, _, last, _ in cycles),
                   videos=videos, video_hashes_verified=True)
        for phase, number, last, segment in cycles:
            # Saved layer has discarded raw model outcome fields. Do not recover
            # them from an unreviewed proposal or assign a successful outcome.
            event = {'event_id': f'{rid}:p{phase}:c{number}', 'source_recording_id': rid,
                     'split': split, 'coarse_phase_index': phase, 'cycle_index_in_phase': number,
                     'cycle_start_frame': segment['start_frame'], 'cycle_end_frame_exclusive': segment['end_frame'],
                     'last_cycle_in_phase': last, 'boundary_kind': 'coarse_endpoint' if last else 'reviewed_cycle_handoff',
                     'fps': source['fps'], 'annotation_sha256': row['fine_sha256'],
                     'cycle_reviewed': True, 'outcome': None, 'successful': None,
                     'delivery_frame': None, 'completion_frame': None,
                     'event_review_status': 'needs_outcome_and_completion_review',
                     'videos': videos, 'evidence_frames': [],
                     'review_note': '逐颗范围已人工保存；未保存逐颗结果与实际事件时间，不以周期终点代替释放。'}
            events.append(event)
        samples[split] += handoff_samples(rid, split, cycles, source, videos)
        rows.append(row)
        print(json.dumps({'audited': len(rows), 'recording': rid, 'split': split}), flush=True)
    # Source and old model/test files must be unchanged even if UI was active.
    changed = [p for p, sha in {**protected, **sources_before}.items() if digest(p) != sha]
    if changed:
        raise ValueError('files changed during preparation: ' + str(changed))
    if {r['source_recording_id'] for r in samples['train']} & {r['source_recording_id'] for r in samples['val']}:
        raise ValueError('cross-split leakage')
    dump(output / 'preservation.json', {'protected_sha256': protected,
                                      'source_annotations_sha256': sources_before,
                                      'all_unchanged': True})
    dump(output / 'split-lock.json', {'original_lock_path': str(lock_path), 'original_lock_sha256': digest(lock_path),
                                    'original_counts': lock['counts'], 'recordings': [
                                        {k: r[k] for k in ('source_recording_id', 'split', 'package', 'episode_index')}
                                        for r in rows]})
    jsonl(output / 'recordings.audit.jsonl', rows)
    jsonl(output / 'recording_issues.jsonl', issues)
    for split in samples:
        jsonl(output / f'{split}.cycle_handoff.jsonl', samples[split])
        jsonl(output / f'{split}.events.review.jsonl', [e for e in events if e['split'] == split])
        jsonl(output / f'{split}.delivery_sft.jsonl', [])
    summary = {'recordings_expected': 209, 'saved_fine_present': sum(r['fine_saved'] for r in rows),
               'split_counts': dict(Counter(r['split'] for r in rows)),
               'usable_recordings_by_split': dict(Counter(r['split'] for r in rows
                                                         if r['audit_status'] == 'reviewed_cycles_valid')),
               'audit_status_counts': dict(Counter(r['audit_status'] for r in rows)),
               'train_val_cycle_counts': dict(Counter(e['split'] for e in events)),
               'cycle_handoff_samples': {s: len(v) for s, v in samples.items()},
               'delivery_sft_samples': {'train': 0, 'val': 0},
               'event_review_required': len(events), 'recording_issues': len(issues),
               'source_annotations_and_old_artifacts_unchanged': True,
               'heldout_media_decoded': False, 'heldout_event_labels_exported': False,
               'extra5_policy': 'observational_holdout_not_pristine_test',
               'success_count_training_ready': False,
               'cycle_handoff_media_materialized': False,
               'limitations': ['周期交接不是成功投放；末颗粗终点不作投放真值',
                               '待补逐颗结果、完成时刻和可见证据；不从Qwen草稿冒充人工补齐',
                               '无抓空/仍持果/遮挡细标签，不生成这些类别的伪真值',
                               '仅检查已保存标注结构、来源和视频哈希，未逐条人工复看视频']}
    dump(output / 'summary.json', summary)
    if materialize:
        materialize_frames(output)
        verify_output(output)
    return json.loads((output / 'summary.json').read_text())


def materialize_frames(output):
    """Extract only exact selected train/val frames, no future ROI/crops."""
    import cv2
    rows = {s: [json.loads(x) for x in (output / f'{s}.cycle_handoff.jsonl').read_text().splitlines()]
            for s in ('train', 'val')}
    groups = {}
    for split, samples in rows.items():
        for row in samples:
            groups.setdefault((split, row['source_recording_id']), []).append(row)
    for (split, rid), samples in groups.items():
        indices = sorted({i for r in samples for i in r['source_frame_indices']})
        for camera, video in samples[0]['videos'].items():
            directory = output / 'frames' / rid / camera
            directory.mkdir(parents=True, exist_ok=False)
            cap = cv2.VideoCapture(video['path'])
            if (not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - samples[0]['fps']) > .01):
                raise ValueError('video unavailable or FPS mismatch')
            wanted = set(indices)
            for index in range(indices[-1] + 1):
                if not cap.grab():
                    raise ValueError('video truncated')
                if index in wanted:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError('source frame decode failure')
                    h, w = frame.shape[:2]
                    factor = min(1, 448 / max(h, w))
                    small = cv2.resize(frame, (round(w * factor), round(h * factor)))
                    dest = directory / f'{index:06d}.jpg'
                    if not cv2.imwrite(str(dest), small, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                        raise ValueError('frame write failure')
            cap.release()
        for row in samples:
            content = [{'type': 'text', 'text': row['prompt']}]
            image_refs = []
            for index in row['source_frame_indices']:
                for camera in row['videos']:
                    path = output / 'frames' / rid / camera / f'{index:06d}.jpg'
                    ref = {'camera': camera, 'source_frame': index,
                           'seconds_before_cutoff': (row['source_end_frame_exclusive'] - index) / row['fps'],
                           'path': str(path), 'sha256': digest(path)}
                    image_refs.append(ref)
                    content += [{'type': 'text', 'text': f'{camera}，距窗口截止{ref["seconds_before_cutoff"]:.4f}秒'},
                                {'type': 'image', 'image': str(path)}]
            row['images'] = image_refs
            row['messages'] = [{'role': 'user', 'content': content},
                               {'role': 'assistant', 'content': [{'type': 'text', 'text': row['answer']}]}]
        print(json.dumps({'frames_materialized': rid, 'split': split}), flush=True)
    for split, samples in rows.items():
        jsonl(output / f'{split}.cycle_handoff.materialized.jsonl', samples)
    summary = json.loads((output / 'summary.json').read_text())
    summary['cycle_handoff_media_materialized'] = True
    summary['materialized_jpeg_count'] = sum(1 for _ in (output / 'frames').rglob('*.jpg'))
    dump(output / 'summary.json', summary)


def verify_output(output):
    """Independently check split isolation, immutable artifacts and image bytes."""
    preservation = json.loads((output / 'preservation.json').read_text())
    for group in ('protected_sha256', 'source_annotations_sha256'):
        for path, expected in preservation[group].items():
            if digest(path) != expected:
                raise ValueError('preserved artifact changed: ' + path)
    lock = json.loads((output / 'split-lock.json').read_text())
    splits = {r['source_recording_id']: r['split'] for r in lock['recordings']}
    checked, counts, labels = {}, {}, {}
    for split in ('train', 'val'):
        path = output / f'{split}.cycle_handoff.materialized.jsonl'
        samples = [json.loads(s) for s in path.read_text().splitlines()]
        counts[split] = len(samples)
        labels[split] = Counter()
        for row in samples:
            rid = row['source_recording_id']
            if splits[rid] != split or row['split'] != split:
                raise ValueError('cross-split sample')
            cutoff = row['source_end_frame_exclusive']
            if row['source_frame_indices'] != sample_frames(cutoff, row['fps']):
                raise ValueError('sampling/cutoff differs')
            expected = {(c, i) for c in row['videos'] for i in row['source_frame_indices']}
            if expected != {(r['camera'], r['source_frame']) for r in row['images']}:
                raise ValueError('missing or misaligned multiview frame')
            for image in row['images']:
                path = image['path']
                if path not in checked:
                    checked[path] = digest(path)
                if checked[path] != image['sha256'] or image['source_frame'] >= cutoff:
                    raise ValueError('image changed or contains future frame')
            answer = json.loads(row['answer'])
            if set(answer) != {'cycle_handoffs'} or row['success_count_supervision']:
                raise ValueError('unexpected successful-delivery target')
            labels[split]['positive' if answer['cycle_handoffs'] else 'negative'] += 1
            for event in answer['cycle_handoffs']:
                if not 0 < event['seconds_before_cutoff'] <= 2:
                    raise ValueError('event outside recent causal horizon')
        if (output / f'{split}.delivery_sft.jsonl').read_text():
            raise ValueError('unreviewed successful-delivery targets were exported')
    result = {'counts': counts, 'positive_negative_counts': {s: dict(c) for s, c in labels.items()},
              'unique_image_sha256_verified': len(checked), 'cross_split_leaks': 0,
              'future_frames': 0, 'preserved_files_verified': sum(len(v) for v in preservation.values()
                                                               if isinstance(v, dict)),
              'preserved_artifacts_unchanged': True,
              'manifests_sha256': {p.name: digest(p) for p in output.glob('*.jsonl')}}
    dump(output / 'verification.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--source-lock', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--materialize', action='store_true')
    args = parser.parse_args()
    result = prepare(args.workspace.resolve(), args.source_lock.resolve(), args.output.resolve(),
                     Path(__file__).resolve().parents[1], args.materialize)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
