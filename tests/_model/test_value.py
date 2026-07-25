# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import Question, Variable


class Test(unittest.TestCase):

    def test__init__(self) -> None:
        a = Variable.Value('x', 'xyz')
        self.assertIsNone(a.parent)
        self.assertEqual(a.label, 'x')
        self.assertEqual(a.text, 'xyz')
        self.assertFalse(a.metadata)

    def test__eq__(self) -> None:
        self.assertEqual(
            Variable.Value('a', 'b'),
            Variable.Value('a', 'b'))
        self.assertNotEqual(
            Variable.Value('a', 'b'),
            Question.Answer('a', 'b'))
        self.assertNotEqual(
            Variable.Value('b', 'a'),
            Variable.Value('a', 'b'))

    def test__hash__(self) -> None:
        self.assertRaises(TypeError, Variable.Value.check, 0)
        self.assertEqual(
            Variable.Value.check(Variable.Value('a', 'b')),
            Variable.Value('a', 'b'))

    def test_digest(self) -> None:
        a = Variable.Value('a', 'a')
        b = Variable.Value('a', 'b')
        c = Variable.Value('a', 'a', metadata={'x': 'y'})
        q = Variable('a', 'b', [Variable.Value('a', 'a')])
        self.assertEqual(a.digest(), a.digest())
        self.assertEqual(a.digest(), c.digest())
        self.assertNotEqual(b.digest(), c.digest())
        self.assertNotEqual(a.digest(), q[0].digest())

    def test_of_dict(self) -> None:
        self.assertRaises(KeyError, Variable.Value.of_dict, {})
        self.assertEqual(
            Variable.Value('abc', 'def', metadata={'u': 0}),
            Variable.Value.of_dict(
                {'label': 'abc',
                 'text': 'def',
                 'metadata': {'u': 0}}))

    def test_to_dict(self) -> None:
        self.assertEqual(
            Variable.Value('abc', 'def', metadata={'u': 0}).to_dict(),
            {'type': 'Value',
             'label': 'abc',
             'text': 'def',
             'metadata': {'u': 0}})

    def test_to_text(self) -> None:
        self.assertEqual(
            Variable.Value(
                'abc', 'def', metadata={'u': 0}).to_text(),
            '(abc) def')

    def test_to_markdown(self) -> None:
        self.assertEqual(Variable.Value(
            'abc', 'def',
            metadata={'u': 0, 'footnotes': ['x', 'y']}).to_markdown(), '''\
* (abc) def [^1] [^2]

[^1]: x

[^2]: y
''')
        self.assertEqual(
            Variable.Value(
                'abc', 'def', metadata={
                    'u': 0,
                    'footnotes': ['x', 'y']}).to_markdown(quoted=True), '''\
> * (abc) def [^1] [^2]
>
> [^1]: x
>
> [^2]: y
''')


if __name__ == '__main__':
    unittest.main()
