# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import Question, Variable


class Test(unittest.TestCase):

    def test__init__(self) -> None:
        v = Variable('x', 'xyz')
        self.assertIsInstance(v, Question)
        self.assertIsInstance(v, Variable)
        self.assertFalse(v.comments)
        self.assertFalse(v.metadata)
        self.assertFalse(v.items)


if __name__ == '__main__':
    unittest.main()
