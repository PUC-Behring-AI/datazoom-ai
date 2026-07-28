# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tempfile
import unittest

from dzai import AnswerMatch1
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_ground_truth_common_sense(self) -> None:
        census = CensusBR()
        gt = AnswerMatch1.load_ground_truth('census-br:common-sense[patch]')
        self.assertEqual(len(gt), 7197311)
        A, W = census.A, census.W
        self.assertEqual(
            gt[(A('2010.2.14(2)'), A('1991.2.24(0)'))], 'yes')
        self.assertEqual(
            gt[(W('1980.v522(7)'), W('1970.v028(5)'))], 'no')
        gt = gt.sample(3)
        path = tempfile.mktemp()
        try:
            gt.write_csv(path)
            gt1 = gt.read_csv(path)
            self.assertEqual(gt._map, gt1._map)
        finally:
            os.remove(path)


if __name__ == '__main__':
    unittest.main()
