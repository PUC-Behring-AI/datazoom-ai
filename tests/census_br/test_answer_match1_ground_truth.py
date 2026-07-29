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
        self.assertEqual(len(gt), 1918968)
        A = census.A
        self.assertEqual(
            gt[(A('2010.2.14(2)'), A('1991.2.23(0)'))], 'yes')
        self.assertEqual(
            gt[(A('1991.2.23(0)'), A('2010.2.14(2)'))], 'yes')
        self.assertEqual(
            gt[(A('2010.2.14(2)'), A('1991.2.24(1)'))], 'no')
        gt = gt.sample({"yes": 3, "no": 3})
        path = tempfile.mktemp()
        try:
            gt.write_csv(path)
            gt1 = gt.read_csv(path)
            for (l, r), v in gt1.items():
                print(l.full_label, r.full_label, v)
            self.assertEqual(gt._map, gt1._map)
        finally:
            os.remove(path)


if __name__ == '__main__':
    unittest.main()
