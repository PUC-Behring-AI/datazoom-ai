# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import QuestionMatch1
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_ground_truth_common_sense(self) -> None:
        census = CensusBR()
        assert census
        gt_yes = QuestionMatch1.load_ground_truth('census-br:common-sense')
        gt = QuestionMatch1.load_ground_truth(
            'census-br:common-sense', fallback_label='no')
        self.assertGreater(len(gt), len(gt_yes))
        for k, v in gt_yes.items():
            self.assertEqual(gt[k], v)


if __name__ == '__main__':
    unittest.main()
