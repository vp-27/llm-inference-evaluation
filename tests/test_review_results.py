import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.review_results import collect, read_predictions, summarize
from study.task import generate


class ReviewResultsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        (self.run / 'data').mkdir()
        (self.run / 'validation').mkdir()
        self.cases = generate()['validation'][:2]
        data = self.run / 'data/validation.json'
        data.write_text(json.dumps(self.cases))
        digest = hashlib.sha256(data.read_bytes()).hexdigest()
        (self.run / 'manifest.json').write_text(json.dumps({
            'data_sha256': {'validation.json': digest},
        }))
        self.records = [
            {**row, 'arm': 'cached', 'repeat': 0, 'prediction': row['expected'],
             'correct': True, 'seconds': 1.0, 'output_tokens': 20}
            for row in self.cases
        ]
        self.path = self.run / 'validation/base.jsonl'
        self.write_rows(self.records)

    def write_rows(self, rows):
        self.path.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def read(self):
        return read_predictions(self.run, 'validation', 'base.jsonl', {'cached'})

    def test_review_is_read_only_and_marks_partial_collection(self):
        before = self.path.read_bytes()
        result = summarize(self.read(), planned=24)
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['completed'], 2)
        self.assertFalse(result['complete'])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertIsNone(summarize([], planned=24)['mean_seconds'])

    def test_inconsistent_scores_and_duplicate_requests_are_rejected(self):
        self.write_rows([{**self.records[0], 'prediction': 'wrong'}])
        with self.assertRaisesRegex(ValueError, 'score'):
            self.read()
        self.write_rows([self.records[0], self.records[0]])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.read()

    def test_changed_data_and_corrupt_tail_are_rejected_without_repair(self):
        self.path.write_text(json.dumps(self.records[0]) + '\n{"unfinished":')
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.read()
        self.assertEqual(before, self.path.read_bytes())
        data = self.run / 'data/validation.json'
        data.write_text(data.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.read()

    def test_equal_counts_do_not_allow_unpaired_validation_comparisons(self):
        cases = generate()['validation']
        def records(arm):
            return [
                {**row, 'arm': arm, 'repeat': 0, 'correct': True,
                 'prediction': row['expected'], 'seconds': 1.0, 'output_tokens': 20}
                for row in cases
            ]
        base = records('context') + records('cached')
        original = records('lora')
        revised = records('lora')
        revised[0] = {**revised[0], 'id': 'different ticket in a different dataset'}
        with patch('scripts.review_results.read_predictions', side_effect=[base, original, revised]):
            with self.assertRaisesRegex(ValueError, 'same tickets'):
                collect(self.run)


if __name__ == '__main__':
    unittest.main()
