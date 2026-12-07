import copy
import json
import unittest

from scripts.prepare_fruit_events import binding, handoff_samples, sample_frames, validate_fine


def fixture():
    segments = []
    for a, b, label in [(0, 30, 'pickup'), (30, 150, 'harvest'),
                         (150, 180, 'adjust'), (180, 300, 'harvest'), (300, 330, 'return')]:
        segments.append({'start_frame': a, 'end_frame': b, 'label': label, 'reviewed': True})
    coarse = {'saved_at': 1, 'source': {'source_recording_id': 'abc', 'episode_index': 0,
                                      'length': 330, 'fps': 30}, 'segments': segments}
    fine = copy.deepcopy(coarse)
    fine['coarse_binding'] = {'sha256': binding(coarse)}
    fine['segments'][1:2] = [dict(segments[1], end_frame=90), dict(segments[1], start_frame=90)]
    fine['segments'][4:5] = [dict(segments[3], end_frame=240), dict(segments[3], start_frame=240)]
    return fine, coarse


class FruitEventTests(unittest.TestCase):
    def test_binding_is_semantic_not_file_bytes(self):
        fine, coarse = fixture()
        coarse['note'] = 'metadata change does not invalidate segment binding'
        self.assertEqual(len(validate_fine(fine, coarse)), 4)
        coarse['segments'][0]['end_frame'] = 31
        with self.assertRaisesRegex(ValueError, 'stale'):
            validate_fine(fine, coarse)

    def test_unreviewed_or_incomplete_layers_rejected(self):
        fine, coarse = fixture()
        fine['segments'][1]['reviewed'] = False
        with self.assertRaises(ValueError):
            validate_fine(fine, coarse)
        fine, coarse = fixture()
        fine['segments'][1]['start_frame'] += 1
        with self.assertRaises(ValueError):
            validate_fine(fine, coarse)

    def test_final_coarse_endpoints_are_never_delivery_events(self):
        fine, coarse = fixture()
        cycles = validate_fine(fine, coarse)
        rows = handoff_samples('abc', 'train', cycles, fine['source'], {})
        # Only internal cycle ends (90, 240), never parent ends (150, 300).
        ids = {e for r in rows for e in r['event_ids']}
        self.assertEqual(ids, {'abc:p2:c1', 'abc:p4:c1'})
        for row in rows:
            self.assertFalse(row['success_count_supervision'])
            self.assertNotIn('successful', json.loads(row['answer']))
            self.assertEqual(row['history_items'], [])

    def test_future_event_never_in_answer_or_input(self):
        fine, coarse = fixture()
        rows = handoff_samples('abc', 'val', validate_fine(fine, coarse), fine['source'], {})
        for row in rows:
            cutoff = row['source_end_frame_exclusive']
            self.assertLess(max(row['source_frame_indices']), cutoff)
            self.assertEqual(max(row['source_frame_indices']), cutoff - 1)
            for e in json.loads(row['answer'])['cycle_handoffs']:
                self.assertGreater(e['seconds_before_cutoff'], 0)
                self.assertLessEqual(e['seconds_before_cutoff'], 2)
        before_first = next(r for r in rows if r['source_end_frame_exclusive'] == 60)
        self.assertEqual(json.loads(before_first['answer'])['cycle_handoffs'], [])

    def test_short_and_long_windows_include_latest_without_future(self):
        for cutoff in (1, 2, 15, 90, 240, 3017):
            frames = sample_frames(cutoff, 30)
            self.assertEqual(frames[-1], cutoff - 1)
            self.assertEqual(frames, sorted(set(frames)))
            self.assertGreaterEqual(frames[0], max(0, cutoff - 240))
            self.assertLessEqual(len(frames), 16)


if __name__ == '__main__':
    unittest.main()
