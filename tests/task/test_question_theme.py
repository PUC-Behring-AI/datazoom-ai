# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import QuestionTheme
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_run(self) -> None:
        census = CensusBR()
        themes = ['domicílio', 'pessoa']
        examples = [
            (census.Q('1980.2.2'), 'domicílio'),
            (census.Q('2010.6.56'), 'pessoa')]
        q1 = census.Q('2000.2.10')
        q2 = census.Q('2010.2.13')
        q3 = census.Q('1970.p2')
        task = QuestionTheme(
            [q1, q2, q3],
            themes=themes,
            ground_truth=[
                (q1, 'domicílio'),
                (q2, 'domicílio'),
                (q3, 'pessoa'),
            ],
            examples=examples,
            provider='ollama',
            model='llama3.2',
            temperature=0.,
            seed=0)
        self.assertEqual(task.input, [q1, q2, q3])
        self.assertFalse(task.cache)
        self.assertIsNone(task.cache_dir)
        self.assertIsNotNone(task.ground_truth)
        gt = task.ground_truth
        assert gt is not None
        self.assertEqual(gt[q1], 'domicílio')
        self.assertEqual(gt[q2], 'domicílio')
        self.assertEqual(gt[q3], 'pessoa')
        self.assertRaises(KeyError, gt.__getitem__, census.Q('1980.2.2'))
        self.assertIsNone(task.ground_truth_fallback_label)

        res = task.run()
        assert isinstance(res, QuestionTheme.Results)
        # We assume the run was successful (error is None).
        self.assertIsNotNone(res.output)
        assert res.output is not None
        self.assertEqual(len(res.output), 3)
        self.assertIsNone(res.error)
        assert res.labels is not None
        self.assertEqual(res.labels, ('domicílio', 'pessoa'))
        self.assertTrue(res.has_ground_truth)
        self.assertGreaterEqual(res.input_tokens, 0)
        self.assertGreaterEqual(res.output_tokens, 0)
        self.assertGreaterEqual(res.total_tokens, 0)
        self.assertEqual(len(res.predicted_labels), 3)
        # print(res.labels)
        # print(task._get_subtask_class().labels)
        self.assertEqual(len(res.predicted_indices), 3)
        self.assertTrue(all(map(
            lambda x: x in res.labels, res.predicted_labels)))  # type: ignore
        self.assertEqual(len(res.true_labels), 3)
        self.assertEqual(res.true_labels, ['domicílio', 'domicílio', 'pessoa'])
        self.assertEqual(len(res.true_indices), 3)
        self.assertGreaterEqual(res.accuracy_score(), 0)
        self.assertGreaterEqual(res.precision_score(), 0)
        self.assertGreaterEqual(res.recall_score(), 0)
        self.assertGreaterEqual(res.f1_score(), 0)
        precision, recall, fscore, _ =\
            res.precision_recall_fscore_support()
        self.assertEqual(precision, res.precision_score())
        self.assertEqual(recall, res.recall_score())
        self.assertEqual(fscore, res.f1_score())


if __name__ == '__main__':
    unittest.main()
