# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tempfile
import unittest

from dzai import QuestionYesNo1
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_common_sense(self) -> None:
        census = CensusBR()
        gt = QuestionYesNo1.load_ground_truth(
            'census-br:common-sense[patch]')
        self.assertEqual(len(gt), len(census.questions))
        self.assertEqual(gt[census.Q('1980.1.6')], 'no')
        self.assertEqual(gt[census.Q('2000.4.28')], 'yes')
        self.assertEqual(gt[census.Q('2000.4.01')], 'no')
        gt = gt.sample({'yes': 3, 'no': 3})
        path = tempfile.mktemp()
        try:
            gt.write_csv(path)
            gt1 = gt.read_csv(path)
            self.assertEqual(gt._map, gt1._map)
        finally:
            os.remove(path)


if __name__ == '__main__':
    unittest.main()
