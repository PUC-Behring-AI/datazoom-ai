# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import QuestionTheme1
from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_run(self) -> None:
        census = CensusBR()
        themes = ['domicílio', 'pessoa']
        task = QuestionTheme1(
            census.Q('2000.2.10'),
            themes=themes,
            examples=None,
            language='pt',
            true_label='domicílio',
            provider='ollama',
            model='llama3.2',
            temperature=0.,
            seed=0)
        res = task.run()
        assert isinstance(res, QuestionTheme1.Results)
        # We assume the run was successful (error is None).
        self.assertIsNotNone(res.output)
        self.assertIsNone(res.error)
        self.assertIn(res.output, ('domicílio', 'pessoa'))
        self.assertIsInstance(res.model_dump, dict)
        self.assertEqual(res.language, 'pt')
        self.assertEqual(res.true_label, 'domicílio')
        self.assertIsInstance(res.message_model_dump, dict)
        self.assertIsNotNone(res.message_text)
        self.assertEqual(res.model_provider, 'ollama')
        self.assertEqual(res.model_name, 'llama3.2')
        self.assertGreaterEqual(res.input_tokens, 0)
        self.assertGreaterEqual(res.output_tokens, 0)
        self.assertGreaterEqual(res.total_tokens, 0)
        self.assertEqual(res.question, census.Q('2000.2.10'))


if __name__ == '__main__':
    unittest.main()
