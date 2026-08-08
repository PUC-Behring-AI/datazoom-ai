# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tempfile
import unittest

from dzai import Question, QuestionTheme1, Variable
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_common_sense(self) -> None:
        CensusBR()
        gt = QuestionTheme1.load_ground_truth('census-br:common-sense')
        self.assertEqual(len(gt), 339)
        self.assertEqual(
            dict(gt.label_counts()),
            {'domicílio': 117,
             'pessoa': 222})
        for k, v in gt.items():
            self.assertIsInstance(k, Question)
            self.assertIsInstance(v, str)
            self.assertIn(v, ['domicílio', 'pessoa'])

    def test_common_sense_patch(self) -> None:
        gt = QuestionTheme1.load_ground_truth('census-br:common-sense')
        gt_patch = QuestionTheme1.load_ground_truth(
            'census-br:common-sense[patch]')
        self.assertEqual(gt, gt_patch)

    def test_common_sense_vars(self) -> None:
        gt = QuestionTheme1.load_ground_truth('census-br:common-sense-vars')
        self.assertEqual(len(gt), 256)
        self.assertEqual(
            dict(gt.label_counts()),
            {'domicílio': 98,
             'pessoa': 158})
        for k, v in gt.items():
            self.assertIsInstance(k, Variable)
            self.assertIsInstance(v, str)
            self.assertIn(v, ['domicílio', 'pessoa'])

    def test_write_csv(self) -> None:
        gt = QuestionTheme1.load_ground_truth(
            'census-br:common-sense').sample({'domicílio': 3, 'pessoa': 3})
        path = tempfile.mktemp()
        try:
            gt.write_csv(path)
            gt1 = gt.read_csv(path)
            self.assertEqual(gt._map, gt1._map)
        finally:
            os.remove(path)


if __name__ == '__main__':
    unittest.main()
