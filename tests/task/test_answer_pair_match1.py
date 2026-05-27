# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import AnswerPairMatch1
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_run(self) -> None:
        census = CensusBR()
        task = AnswerPairMatch1(
            (census.A('1970.d3(0)'), census.A('1980.2.1(1)')),
            examples=None,
            language='pt',
            true_label='yes',
            provider='ollama',
            model='llama3.2',
            temperature=0.,
            seed=0)
        res = task.run()
        assert isinstance(res, AnswerPairMatch1.Results)
        # We assume the run was successful (error is None).
        self.assertIsNotNone(res.output)
        self.assertIsNone(res.error)
        self.assertIn(res.output, AnswerPairMatch1.labels)
        self.assertIsInstance(res.model_dump, dict)
        self.assertEqual(res.language, 'pt')
        self.assertEqual(res.true_label, 'yes')
        self.assertIsInstance(res.message_model_dump, dict)
        self.assertIsNotNone(res.message_text)
        self.assertEqual(res.model_provider, 'ollama')
        self.assertEqual(res.model_name, 'llama3.2')
        self.assertGreaterEqual(res.input_tokens, 0)
        self.assertGreaterEqual(res.output_tokens, 0)
        self.assertGreaterEqual(res.total_tokens, 0)
        self.assertEqual(res.left, census.A('1970.d3(0)'))
        self.assertEqual(res.right, census.A('1980.2.1(1)'))


if __name__ == '__main__':
    unittest.main()
