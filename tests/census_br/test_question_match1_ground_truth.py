# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tempfile
import unittest

from dzai import QuestionMatch1
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_common_sense(self) -> None:
        census = CensusBR()
        gt = QuestionMatch1.load_ground_truth('census-br:common-sense[patch]')
        self.assertEqual(len(gt), 25915)
        Q = census.Q
        self.assertEqual(gt[frozenset((Q('1970.d1'), Q('1980.4.5')))], 'yes')
        self.assertEqual(gt[frozenset((Q('1970.d1'), Q('1991.2.22')))], 'no')
        self.assertEqual(gt[frozenset((Q('1970.d1'), Q('2010.7.01')))], 'no')
        self.assertEqual(
            gt[frozenset((Q('2010.7.01'), Q('2022.16.01')))], 'yes')
        gt = gt.sample({'yes': 3, 'no': 3})
        path = tempfile.mktemp()
        try:
            gt.write_csv(path)
            gt1 = gt.read_csv(path)
            self.assertEqual(gt, gt1)
        finally:
            os.remove(path)


if __name__ == '__main__':
    unittest.main()
