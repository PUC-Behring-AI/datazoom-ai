# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tempfile
import unittest

from dzai import QuestionTheme1
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_ground_truth_common_sense(self) -> None:
        census = CensusBR()
        gt = QuestionTheme1.load_ground_truth('census-br:common-sense')
        self.assertEqual(len(gt), len(census.questions))
        self.assertEqual(gt[census.Q('1980.1.6')], 'domicílio')
        self.assertEqual(gt[census.Q('2000.4.28')], 'pessoa')
        self.assertEqual(gt[census.Q('2000.4.01')], 'pessoa')
        gt = gt.sample({'domicílio': 3, 'pessoa': 3})
        path = tempfile.mktemp()
        try:
            gt.write_csv(path)
            gt1 = gt.read_csv(path)
            self.assertEqual(gt._map, gt1._map)
        finally:
            os.remove(path)


if __name__ == '__main__':
    unittest.main()
