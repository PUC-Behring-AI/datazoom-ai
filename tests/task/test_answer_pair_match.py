# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import AnswerPairMatch
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_run(self) -> None:
        census = CensusBR()
        examples = [
            ((census.A('1980.2.3(2)'), census.A('1991.2.3(1)')), 'eq'),
            ((census.A('1980.2.3(4)'), census.A('1991.2.3(5)')), 'ne')]
        a1 = census.A('1980.2.3(0)')
        a2 = census.A('2010.2.02(9)')
        a3 = census.A('1991.2.3(3)')
        a4 = census.A('2010.2.02(5)')
        task = AnswerPairMatch(
            [(a1, a2), (a3, a4)],
            ground_truth=[
                ((a1, a2), 'sup'),
                ((a3, a4), 'eq'),
            ],
            examples=examples,
            provider='ollama',
            model='llama3.2',
            temperature=0.,
            seed=0)
        self.assertEqual(task.input, [(a1, a2), (a3, a4)])
        self.assertFalse(task.cache)
        self.assertIsNone(task.cache_dir)
        self.assertIsNotNone(task.ground_truth)
        gt = task.ground_truth
        assert gt is not None
        self.assertEqual(gt[(a1, a2)], 'sup')
        self.assertEqual(gt[(a3, a4)], 'eq')
        self.assertRaises(KeyError, gt.__getitem__, (a2, a3))
        self.assertIsNone(task.ground_truth_fallback_label)

        res = task.run()
        assert isinstance(res, AnswerPairMatch.Results)
        # We assume the run was successful (error is None).
        self.assertIsNotNone(res.output)
        assert res.output is not None
        self.assertEqual(len(res.output), 2)
        self.assertIsNone(res.error)
        assert res.labels is not None
        self.assertEqual(res.labels, ('sub', 'sup', 'eq', 'ne'))
        self.assertTrue(res.has_ground_truth)
        self.assertGreaterEqual(res.input_tokens, 0)
        self.assertGreaterEqual(res.output_tokens, 0)
        self.assertGreaterEqual(res.total_tokens, 0)
        self.assertEqual(len(res.predicted_labels), 2)
        self.assertEqual(len(res.predicted_indices), 2)
        self.assertTrue(all(map(
            lambda x: x in res.labels, res.predicted_labels)))  # type: ignore
        self.assertEqual(len(res.true_labels), 2)
        self.assertEqual(res.true_labels, ['sup', 'eq'])
        self.assertEqual(len(res.true_indices), 2)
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
