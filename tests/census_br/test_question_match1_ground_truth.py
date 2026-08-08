# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tempfile
import unittest

from dzai import Question, QuestionMatch1, QuestionTheme1, Variable
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_common_sense(self) -> None:
        cs = 'census-br:common-sense[patch]'
        th = QuestionTheme1.load_ground_truth(cs)
        gt = QuestionMatch1.load_ground_truth(cs)
        self.assertEqual(len(gt), 25573)
        self.assertEqual(dict(gt.label_counts()), {'yes': 582, 'no': 24991})
        for k, v in gt.items():
            self.assertIsInstance(k, frozenset)
            self.assertEqual(len(k), 2)
            l, r = sorted(k)
            self.assertIsInstance(l, Question)
            self.assertIsInstance(r, Question)
            self.assertNotEqual(l, r)
            # self.assertNotEqual(
            #     l.metadata['year'], r.metadata['year'],
            #     f'questions with same year {l.full_label}, {r.full_label}')
            self.assertIn(v, ['yes', 'no'])
            self.assertIn(l, th)
            self.assertIn(r, th)
            self.assertEqual(
                th[l], th[r],
                f'theme mismatch: {l.full_label}, {r.full_label}')
        Q = CensusBR().Q
        self.assertEqual(gt[frozenset((Q('1970.d1'), Q('1980.4.5')))], 'yes')
        self.assertEqual(gt[frozenset((Q('1970.d1'), Q('1991.2.22')))], 'no')
        self.assertEqual(gt[frozenset((Q('1970.d1'), Q('2010.7.01')))], 'no')
        self.assertEqual(
            gt[frozenset((Q('2010.7.01'), Q('2022.16.01')))], 'yes')

    def test_common_sense_vars(self) -> None:
        cs = 'census-br:common-sense-vars[patch]'
        th = QuestionTheme1.load_ground_truth(cs)
        gt = QuestionMatch1.load_ground_truth(cs)
        self.assertEqual(len(gt), 13399)
        self.assertEqual(dict(gt.label_counts()), {'yes': 344, 'no': 13055})
        for k, v in gt.items():
            self.assertIsInstance(k, frozenset)
            self.assertEqual(len(k), 2)
            l, r = sorted(k)
            self.assertIsInstance(l, Variable)
            self.assertIsInstance(r, Variable)
            self.assertNotEqual(l, r)
            self.assertIn(v, ['yes', 'no'])
            self.assertIn(l, th)
            self.assertIn(r, th)
            self.assertEqual(
                th[l], th[r],
                f'theme mismatch: {l.full_label}, {r.full_label}')
        V = CensusBR().V
        self.assertEqual(
            gt[frozenset((V('1991.v0309'), V('2010.v0606')))], 'yes')
        self.assertEqual(
            gt[frozenset((V('2010.v0631'), V('1991.v0309')))], 'no')

    def test_write_csv(self) -> None:
        gt = QuestionMatch1.load_ground_truth(
            'census-br:common-sense[patch]').sample({'yes': 3, 'no': 3})
        path = tempfile.mktemp()
        try:
            gt.write_csv(path)
            gt1 = gt.read_csv(path)
            self.assertEqual(gt, gt1)
        finally:
            os.remove(path)


if __name__ == '__main__':
    unittest.main()
