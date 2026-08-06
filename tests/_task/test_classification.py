# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai._task.classification import BooleanClassification as C


class Test(unittest.TestCase):

    def test_ground_truth(self) -> None:
        gt = C.GroundTruth[int].check({1: 'yes', 2: 'no', 3: 'yes'})
        self.assertEqual(
            C.GroundTruth[int]({1: 'yes', 2: 'no', 3: 'yes'}.items()), gt)
        self.assertNotEqual(gt, 0)

    def test_ground_truth_sample(self) -> None:
        gt = C.GroundTruth[int].check({
            1: 'yes',
            2: 'no',
            5: 'no',
            6: 'yes',
            7: 'yes',
        })
        self.assertIsInstance(gt, C.GroundTruth)
        self.assertEqual(len(gt), 5)
        self.assertEqual(gt[1], 'yes')
        self.assertEqual(gt[2], 'no')
        self.assertRaises(KeyError, gt.__getitem__, 3)
        self.assertEqual(gt[5], 'no')
        self.assertEqual(gt[7], 'yes')
        s = gt.sample()
        self.assertEqual(len(s), 1)
        s = gt.sample(3)
        self.assertEqual(len(s), 3)
        s = gt.sample({'yes': 3})
        self.assertIn((1, C.YES), s.items())
        self.assertIn((6, C.YES), s.items())
        self.assertIn((7, C.YES), s.items())
        self.assertRaises(ValueError, gt.sample, {'no': 3})
        self.assertRaises(ValueError, gt.sample, {'x': 1})
        s = gt.sample({'yes': 2, 'no': 1})
        num_yes, num_no = 0, 0
        for label in s.values():
            if label == 'yes':
                num_yes += 1
            if label == 'no':
                num_no += 1
        self.assertEqual(num_yes, 2)
        self.assertEqual(num_no, 1)

    def test_ground_truth_disjoint_samples(self) -> None:
        gt = C.GroundTruth[int].check({
            1: 'yes',
            2: 'no',
            5: 'no',
            6: 'yes',
            7: 'yes',
        })
        samples = gt.disjoint_samples([{'yes': 3, 'no': 1}, {'no': 1}])
        self.assertEqual(len(samples), 2)
        self.assertEqual(len(samples[0]), 4)
        self.assertEqual(len(samples[1]), 1)
        self.assertRaises(ValueError, gt.disjoint_samples, [4, 8])
        self.assertRaises(ValueError, gt.disjoint_samples, [2, 1, 3])


if __name__ == '__main__':
    unittest.main()
