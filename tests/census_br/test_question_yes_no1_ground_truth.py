# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import QuestionYesNo1
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_ground_truth_common_sense(self) -> None:
        census = CensusBR()
        gt = QuestionYesNo1.load_ground_truth(
            'census-br:common-sense', patch=True)
        self.assertEqual(len(gt), len(census.questions))
        self.assertEqual(gt[census.Q('1980.1.6')], 'no')
        self.assertEqual(gt[census.Q('2000.4.28')], 'yes')
        self.assertEqual(gt[census.Q('2000.4.01')], 'no')


if __name__ == '__main__':
    unittest.main()
