# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_ground_truth_common_sense(self) -> None:
        census = CensusBR()
        gt_yes = census.QuestionYesNo1.common_sense_ground_truth()
        gt = census.QuestionYesNo1.common_sense_ground_truth(
            fallback_label='no')
        self.assertGreater(len(gt), len(gt_yes))
        for k, v in gt_yes.items():
            self.assertEqual(gt[k], v)
        self.assertRaises(KeyError, gt.__getitem__, census.Q('1980.1.6'))
        self.assertRaises(KeyError, gt_yes.__getitem__, census.Q('1980.1.6'))
        self.assertEqual(gt[census.Q('2000.4.28')], 'yes')
        self.assertEqual(gt_yes[census.Q('2000.4.28')], 'yes')
        self.assertEqual(gt[census.Q('2000.4.01')], 'no')
        self.assertRaises(KeyError, gt_yes.__getitem__, census.Q('2000.4.01'))


if __name__ == '__main__':
    unittest.main()
