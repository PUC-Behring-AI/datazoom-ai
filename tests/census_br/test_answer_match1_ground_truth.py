# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tempfile
import unittest

from dzai import (
    AnswerMatch1,
    Question,
    QuestionMatch1,
    QuestionTheme1,
    Variable,
)
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_common_sense(self) -> None:
        cs = 'census-br:common-sense[patch]'
        th = QuestionTheme1.load_ground_truth(cs)
        qm = QuestionMatch1.load_ground_truth(cs)
        gt = AnswerMatch1.load_ground_truth(cs)
        self.assertEqual(len(gt), 24123)
        self.assertEqual(dict(gt.label_counts()), {'yes': 3695, 'no': 20428})
        for k, v in gt.items():
            self.assertIsInstance(k, tuple)
            self.assertEqual(len(k), 2)
            l, r = k
            self.assertIsInstance(l, Question.Answer)
            self.assertIsInstance(r, Question.Answer)
            self.assertNotEqual(l, r)
            assert l.parent is not None
            assert r.parent is not None
            # self.assertNotEqual(
            #     l.parent, r.parent,
            #     f'answers with same parent {l.full_label}, {r.full_label}')
            # self.assertNotEqual(
            #     l.parent.metadata['year'], r.parent.metadata['year'],
            #     f'questions with same year {l.full_label}, {r.full_label}')
            self.assertIn(v, ['yes', 'no'])
            self.assertIn(l.parent, th)
            self.assertIn(r.parent, th)
            self.assertEqual(
                th[l.parent], th[r.parent],  # type: ignore
                f'theme mismatch: {l.full_label}, {r.full_label}')
            pair = frozenset((l.parent, r.parent))
            self.assertIn(
                pair, qm,
                'answers with unmatched '
                f'parents {l.full_label}, {r.full_label}')
            self.assertEqual(
                qm[pair], 'yes',  # type: ignore
                'answers with unmatched '
                f'parents {l.full_label}, {r.full_label}')
            A = CensusBR().A
            self.assertEqual(
                gt[(A('1991.3.2(14)'), A('1970.p4(7)'))], 'yes')

    def test_common_sense_vars(self) -> None:
        cs = 'census-br:common-sense-vars[patch]'
        th = QuestionTheme1.load_ground_truth(cs)
        qm = QuestionMatch1.load_ground_truth(cs)
        gt = AnswerMatch1.load_ground_truth(cs)
        self.assertEqual(len(gt), 18969)
        self.assertEqual(dict(gt.label_counts()), {'yes': 2253, 'no': 16716})
        for k, v in gt.items():
            self.assertIsInstance(k, tuple)
            self.assertEqual(len(k), 2)
            l, r = k
            self.assertIsInstance(l, Variable.Value)
            self.assertIsInstance(r, Variable.Value)
            self.assertNotEqual(l, r)
            assert l.parent is not None
            assert r.parent is not None
            # self.assertNotEqual(
            #     l.parent, r.parent,
            #     f'answers with same parent {l.full_label}, {r.full_label}')
            # self.assertNotEqual(
            #     l.parent.metadata['year'], r.parent.metadata['year'],
            #     f'questions with same year {l.full_label}, {r.full_label}')
            self.assertIn(v, ['yes', 'no'])
            self.assertIn(l.parent, th)
            self.assertIn(r.parent, th)
            self.assertEqual(
                th[l.parent], th[r.parent],  # type: ignore
                f'theme mismatch: {l.full_label}, {r.full_label}')
            pair = frozenset((l.parent, r.parent))
            self.assertIn(
                pair, qm,
                'answers with unmatched '
                f'parents {l.full_label}, {r.full_label}')
            self.assertEqual(
                qm[pair], 'yes',  # type: ignore
                'answers with unmatched '
                f'parents {l.full_label}, {r.full_label}')

    def test_write_csv(self) -> None:
        gt = AnswerMatch1.load_ground_truth(
            'census-br:common-sense[patch]').sample({'yes': 3, 'no': 3})
        path = tempfile.mktemp()
        try:
            gt.write_csv(path)
            gt1 = gt.read_csv(path)
            self.assertEqual(gt._map, gt1._map)
        finally:
            os.remove(path)


if __name__ == '__main__':
    unittest.main()
