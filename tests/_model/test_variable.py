# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import Question, Variable

from .test_question import MD


class Test(unittest.TestCase):

    def test__init__(self) -> None:
        v = Variable('x', 'xyz')
        self.assertIsInstance(v, Question)
        self.assertIsInstance(v, Variable)
        self.assertFalse(v.comments)
        self.assertFalse(v.metadata)
        self.assertFalse(v.items)
        self.assertFalse(v.values)

    def test__eq__(self) -> None:
        self.assertEqual(Variable('a', 'b'), Variable('a', 'b'))
        self.assertNotEqual(Variable('b', 'a'), Variable('a', 'b'))
        self.assertNotEqual(Variable('a', 'b'), Question('a', 'b'))

    def test__hash__(self) -> None:
        self.assertRaises(TypeError, Variable.check, 0)
        self.assertEqual(
            Variable.check(Variable('a', 'b')),
            Variable('a', 'b'))
        # dict
        self.assertEqual(
            Variable.check({
                'label': 'a',
                'text': 'b',
                'comments': ['c'],
                'metadata': {'u': 1, 'v': 2}}),
            Variable('a', 'b', ['c']))

    def test_digest(self) -> None:
        v1 = Variable(
            label='abc',
            text='def',
            comments=['xyz', 'ijk'],
            metadata={'b': 2, 'a': 1})
        v2 = Variable(
            label='abc',
            text='def',
            comments=['uwx'])
        q3 = Question(
            label='abc',
            text='def',
            comments=['uwx'])
        self.assertEqual(v1.digest(), v2.digest())
        self.assertNotEqual(v1.digest(), q3.digest())

    def test_of_markdown(self) -> None:
        self.assertRaises(StopIteration, next, Variable.of_markdown(''))
        a1, a2 = Variable.of_markdown(MD)
        self.assertEqual(a1.label, 'v198')
        self.assertEqual(a1.text, 'Situação no domicílio')
        self.assertFalse(a1.comments)
        self.assertFalse(a1.metadata)
        self.assertEqual(len(a1.items), 4)
        self.assertEqual(
            a1.items[0], Variable.Value('1', 'cidade ou vila'))
        self.assertEqual(a1.items[0].parent, a1)
        self.assertEqual(
            a1.items[3], Variable.Value('7', 'zona rural'))
        self.assertEqual(a1.items[3].parent, a1)
        self.assertEqual(a2.label, 'v533')
        self.assertEqual(a2.text, 'Posição no estabelecimento')
        self.assertFalse(a2.comments)
        self.assertFalse(a2.metadata)
        self.assertEqual(len(a2.items), 10)
        assert isinstance(a2.items[0], Question.Answer)
        self.assertEqual(a2.answers[0].question, a2)
        self.assertEqual(a2.values[0].variable, a2)


if __name__ == '__main__':
    unittest.main()
