# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tempfile
import unittest

from dzai import QuestionMatch1
from dzai.census_br import CensusBR

Q = CensusBR().Q


class Test(unittest.TestCase):

    gt = QuestionMatch1.GroundTruth([
        ((Q('1970.p8'), Q('1980.4.11')), 'yes'),
        ((Q('1980.4.11'), Q('2000.4.19')), 'yes'),
        ((Q('1980.4.11'), Q('2000.4.18')), 'no')])

    def test_gt__init__(self) -> None:
        gt = self.gt
        self.assertEqual(
            gt[frozenset((Q('1970.p8'), Q('1980.4.11')))], 'yes')

    def test_gt_format(self) -> None:
        gt = self.gt
        input = frozenset((Q('1970.p8'), Q('2000.4.19')))
        self.assertEqual(gt.format(input), '1970.p8, 2000.4.19')
        self.assertEqual(gt.format(input, verbose=True), '''\
1970.p8. Nacionalidade? \
* Brasileiro nato \
* Naturalizado brasileiro \
* Estrangeiro
2000.4.19. QUAL É A SUA NACIONALIDADE? \
* BRASILEIRO NATO [Passe para o quesito 4.21] \
* NATURALIZADO BRASILEIRO * ESTRANGEIRO''')

    def test_gt_label_counts(self) -> None:
        gt = self.gt
        self.assertEqual(gt.label_counts(), {'yes': 2, 'no': 1})

    def test_gt_label_proportions(self) -> None:
        gt = self.gt
        self.assertAlmostEqual(
            gt.label_proportions()['yes'], 2 / 3.)  # type: ignore
        self.assertAlmostEqual(
            gt.label_proportions()['no'], 1 / 3.)  # type: ignore

    def test_read_write_csv(self) -> None:
        gt = self.gt
        path = tempfile.mktemp()
        try:
            gt.write_csv(path)
            gt1 = gt.read_csv(
                path, read_input=lambda t: iter(
                    (frozenset(CensusBR().Qs(*t)),)))
            self.assertEqual(gt, gt1)
        finally:
            os.remove(path)

    def test_run(self) -> None:
        census = CensusBR()
        task = QuestionMatch1(
            frozenset((census.Q('1991.2.8'), census.Q('2022.3.01'))),
            examples=None,
            language='pt',
            true_label='yes',
            temperature=0.,
            seed=0)
        res = task.run()
        assert isinstance(res, QuestionMatch1.Results)
        # We assume the run was successful (error is None).
        self.assertIsNotNone(res.output)
        self.assertIsNone(res.error)
        self.assertIn(res.output, ('no', 'yes'))
        self.assertIsInstance(res.model_dump, dict)
        self.assertEqual(res.language, 'pt')
        self.assertEqual(res.true_label, 'yes')
        self.assertIsInstance(res.message_model_dump, dict)
        self.assertIsNotNone(res.message_text)
        self.assertGreaterEqual(res.input_tokens, 0)
        self.assertGreaterEqual(res.output_tokens, 0)
        self.assertGreaterEqual(res.total_tokens, 0)
        self.assertEqual(res.left, census.Q('1991.2.8'))
        self.assertEqual(res.right, census.Q('2022.3.01'))


if __name__ == '__main__':
    unittest.main()
