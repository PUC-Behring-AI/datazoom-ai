# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import unittest

from dzai import QuestionMatch1
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_ground_truth_common_sense(self) -> None:
        census = CensusBR()
        gt = QuestionMatch1.load_ground_truth(
            'census-br:common-sense', patch=True)
        total = sum(len(x) * len(y) for x, y in itertools.combinations(
            census.by_year.values(), 2))
        self.assertEqual(len(gt), total)
        Q = census.Q
        self.assertEqual(gt[frozenset((Q('1970.d1'), Q('1980.4.5')))], 'yes')
        self.assertEqual(gt[frozenset((Q('1970.d1'), Q('1991.2.22')))], 'no')
        self.assertEqual(
            gt[frozenset((Q('2010.7.01'), Q('2022.16.01')))], 'yes')


if __name__ == '__main__':
    unittest.main()
