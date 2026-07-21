# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import Question


class Test(unittest.TestCase):

    def test_parse_full_label(self) -> None:
        s, t = Question.Answer.parse_full_label('xyz')
        self.assertIsNone(s)
        self.assertEqual(t, 'xyz')
        s, t = Question.Answer.parse_full_label('abc(def)')
        self.assertEqual(s, 'abc')
        self.assertEqual(t, 'def')
        s, t = Question.Answer.parse_full_label('()')
        self.assertEqual(s, '')
        self.assertEqual(t, '')
        s, t = Question.Answer.parse_full_label('')
        self.assertIsNone(s)
        self.assertEqual(t, '')

    def test__init__(self) -> None:
        a = Question.Answer('x', 'xyz')
        self.assertIsNone(a.parent)
        self.assertEqual(a.label, 'x')
        self.assertEqual(a.text, 'xyz')
        self.assertFalse(a.comments)
        self.assertFalse(a.metadata)

    def test__eq__(self) -> None:
        self.assertEqual(
            Question.Answer('a', 'b'),
            Question.Answer('a', 'b'))
        self.assertNotEqual(
            Question.Answer('b', 'a'),
            Question.Answer('a', 'b'))

    def test__hash__(self) -> None:
        self.assertRaises(TypeError, Question.Answer.check, 0)
        self.assertEqual(
            Question.Answer.check(Question.Answer('a', 'b')),
            Question.Answer('a', 'b'))
        # dict
        self.assertEqual(
            Question.Answer.check({
                'label': 'a',
                'text': 'b',
                'comments': ['c'],
                'metadata': {'u': 1, 'v': 2}}),
            Question.Answer('a', 'b', ['c']))

    def test_full_label(self) -> None:
        a = Question.Answer('abc', 'def', ['x', 'y'], {'u': 0})
        self.assertEqual(a.full_label, a.label)
        q = Question('xyz', 'ijk', items=[a])
        self.assertEqual(q.items[0], a)
        self.assertEqual(a.full_label, 'xyz(abc)')

    def test_of_dict(self) -> None:
        self.assertRaises(KeyError, Question.Answer.of_dict, {})
        self.assertEqual(
            Question.Answer('abc', 'def', ['x', 'y'], {'u': 0}),
            Question.Answer.of_dict(
                {'label': 'abc',
                 'text': 'def',
                 'comments': ['x', 'y'],
                 'metadata': {'u': 0}}))

    def test_to_dict(self) -> None:
        self.assertEqual(
            Question.Answer('abc', 'def', ['x', 'y'], {'u': 0}).to_dict(),
            {'type': 'Answer',
             'label': 'abc',
             'text': 'def',
             'comments': ['x', 'y'],
             'metadata': {'u': 0}})

    def test_to_text(self) -> None:
        self.assertEqual(
            Question.Answer('abc', 'def', ['x', 'y'], {'u': 0}).to_text(),
            'def')

    def test_to_markdown(self) -> None:
        self.assertEqual(Question.Answer(
            'abc', 'def', ['x', 'y'], {'u': 0}).to_markdown(), '''\
* (abc) def [^1] [^2]

[^1]: x

[^2]: y
''')
        self.assertEqual(
            Question.Answer(
                'abc', 'def', ['x', 'y'],
                {'u': 0}).to_markdown(quoted=True), '''\
> * (abc) def [^1] [^2]
>
> [^1]: x
>
> [^2]: y
''')


if __name__ == '__main__':
    unittest.main()
