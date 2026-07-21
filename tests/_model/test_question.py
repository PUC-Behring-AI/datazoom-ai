# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import unittest

from dzai import Question

with open('tests/data/census.md', encoding='utf-8') as fp:
    MD = fp.read()


class Test(unittest.TestCase):

    def test__init__(self) -> None:
        q = Question('x', 'xyz')
        self.assertEqual(q.label, 'x')
        self.assertEqual(q.text, 'xyz')
        self.assertFalse(q.comments)
        self.assertFalse(q.metadata)
        self.assertFalse(q.items)
        q = Question(
            label='x',
            text='xyz',
            comments=['a', 'b', 'c'],
            metadata={'u': 1, 'v': 2, 'w': 3},
            items=[
                Question.Answer('a', 'aa'),
                {'label': 'b', 'text': 'bb'},  # type: ignore
                Question.Answer('c', 'cc')])
        self.assertEqual(q.label, 'x')
        self.assertEqual(q.text, 'xyz')
        self.assertEqual(q.comments, ['a', 'b', 'c'])
        self.assertEqual(q.metadata, {'u': 1, 'v': 2, 'w': 3})
        self.assertEqual(len(q.answers), 3)
        self.assertEqual(q.answers, q.items)
        self.assertIsInstance(q.items, tuple)
        self.assertEqual(q.items[0], Question.Answer('a', 'aa'))
        self.assertEqual(q.items[1], Question.Answer('b', 'bb'))
        self.assertEqual(q.items[2], Question.Answer('c', 'cc'))
        self.assertEqual(q.items[0].parent, q)
        self.assertEqual(q.items[1].parent, q)
        self.assertEqual(q.items[2].parent, q)
        assert isinstance(q.items[0], Question.Answer)
        self.assertEqual(q.items[0].question, q)

    def test__eq__(self) -> None:
        self.assertEqual(Question('a', 'b'), Question('a', 'b'))
        self.assertNotEqual(Question('b', 'a'), Question('a', 'b'))
        q1 = Question(
            'a', 'b', ['c', 'd'], {'u': 1, 'v': 2}, [
                Question.Answer('x', 'y', [], {'w': 3}),
                Question.Answer('i', 'j')])
        q2 = Question('a', 'b', items=[
            Question.Answer('x', 'y'),
            Question.Answer('i', 'j')])
        self.assertEqual(q1, q2)
        q3 = Question('a', 'b', items=[Question.Answer('i', 'j')])
        self.assertNotEqual(q1, q3)

    def test__hash__(self) -> None:
        self.assertIsInstance(hash(Question('a', 'b')), int)
        q1 = Question('a', 'b', ['c'])
        q2 = Question('a', 'b', ['d'], {'u': 1}, [])
        self.assertEqual(hash(q1), hash(q2))
        q3 = Question('a', 'b', items=[Question.Answer('c', 'd')])
        self.assertNotEqual(hash(q1), hash(q3))

    def test_digest(self) -> None:
        q1 = Question(
            label='abc',
            text='def',
            comments=['xyz', 'ijk'],
            metadata={'b': 2, 'a': 1})
        q2 = Question(
            label='abc',
            text='def',
            comments=['uwx'])
        q3 = Question(
            label='abX',
            text='def',
            comments=['xyz'])
        self.assertEqual(q1.digest(), q2.digest())
        self.assertNotEqual(q1.digest(), q3.digest())

    def test_check(self) -> None:
        self.assertRaises(TypeError, Question.check, 0)
        self.assertEqual(
            Question.check(Question('a', 'b')),
            Question('a', 'b'))
        # dict
        self.assertEqual(
            Question.check({
                'label': 'a',
                'text': 'b',
                'comments': ['c'],
                'items': [{'label': 'd', 'text': 'e'}]}),
            Question('a', 'b', ['c'], {}, [Question.Answer('d', 'e')]))
        # json
        self.assertEqual(
            Question.check(
                '{"label": "a", "text": "b",'
                ' "comment": ["c"], "items": '
                '[{"label": "d", "text": "e"}]}'),
            Question('a', 'b', ['c'], {}, [Question.Answer('d', 'e')]))

    def test_of_dict(self) -> None:
        self.assertRaises(KeyError, Question.of_dict, {})
        q = Question(
            label='abc',
            text='def',
            comments=['xyz', 'ijk'],
            metadata={'b': 2, 'a': 1})
        self.assertEqual(
            q,
            Question.of_dict(
                {'label': 'abc',
                 'text': 'def',
                 'comments': ['xyz', 'ijk'],
                 'metadata': {'a': 1, 'b': 2}}))
        q._add_item(Question.Answer(  # pyright: ignore
            label='1',
            text='first',
            comments=['1.1', '2.2']))
        q._add_item(Question.Answer(  # pyright: ignore
            label='2',
            text='second'))
        self.assertEqual(
            q,
            Question.of_dict(
                {'label': 'abc',
                 'text': 'def',
                 'comments': ['xyz', 'ijk'],
                 'metadata': {'b': 2, 'a': 1},
                 'items': [
                     {'label': '1',
                      'text': 'first',
                      'comments': ['1.1', '2.2']},
                     {'label': '2',
                      'text': 'second'}]}))

    def test_to_dict(self) -> None:
        q = Question(
            label='abc',
            text='def',
            comments=['xyz', 'ijk'],
            metadata={'a': 1, 'b': 2})
        self.assertEqual(
            q.to_dict(),
            {'type': 'Question',
             'label': 'abc',
             'text': 'def',
             'comments': ['xyz', 'ijk'],
             'metadata': {'b': 2, 'a': 1},
             'items': []})
        q._add_item(Question.Answer(  # pyright: ignore
            label='1',
            text='first',
            comments=['1.1', '2.2']))
        q._add_item(Question.Answer(  # pyright: ignore
            label='2',
            text='second'))
        self.assertEqual(
            q.to_dict(),
            {'type': 'Question',
             'label': 'abc',
             'text': 'def',
             'comments': ['xyz', 'ijk'],
             'metadata': {'b': 2, 'a': 1},
             'items': [
                 {'type': 'Answer',
                  'metadata': {},
                  'label': '1',
                  'text': 'first',
                  'comments': ['1.1', '2.2']},
                 {'type': 'Answer',
                  'label': '2',
                  'metadata': {},
                  'comments': [],
                  'text': 'second'}]})
        self.assertEqual(q, Question.of_dict(q.to_dict()))

    def test_to_text(self) -> None:
        q = Question(
            'a', 'b', ['c', 'd'], {'u': 1, 'v': 2}, [
                Question.Answer('x', 'y', ['abc'], {'w': 3}),
                Question.Answer('i', 'j')])
        self.assertEqual(q.to_text(), 'b? * y * j')

    def test_to_json(self) -> None:
        q = Question(
            'a', 'b', ['c', 'd'], {'u': 1, 'v': 2}, [
                Question.Answer('x', 'y', ['abc'], {'w': 3}),
                Question.Answer('i', 'j')])
        self.assertEqual(q.to_json(), json.dumps(q.to_dict()))

    def test_of_markdown(self) -> None:
        self.assertRaises(StopIteration, next, Question.of_markdown(''))
        q1, q2 = Question.of_markdown(MD)
        self.assertIsInstance(q1, Question)
        self.assertEqual(q1.label, '1.6')
        self.assertEqual(q1.text, 'SITUAÇÃO DO DOMICÍLIO')
        self.assertEqual(len(q1.items), 3)
        self.assertEqual(q1.items[0].parent, q1)
        self.assertIsInstance(q1.items[0], Question.Answer)
        self.assertEqual(q1.items[1].parent, q1)
        self.assertIsInstance(q1.items[1], Question.Answer)
        self.assertEqual(q1.items[1].label, '3')
        self.assertEqual(q1.items[1].text, 'Suburbana')
        self.assertEqual(q1.items[2].parent, q1)
        self.assertIsInstance(q1.items[2], Question.Answer)
        self.assertEqual(q1.items[2].label, '5')
        self.assertEqual(q1.items[2].text, 'Rural')
        self.assertEqual(
            q1.items[2].comments,
            ['Características do domicílio'])
        self.assertIsInstance(q2, Question)
        self.assertEqual(q2.label, '4.55')
        self.assertTrue(q2.text.startswith('NO PERÍODO DE 30 DE JUNHO'))
        self.assertEqual(len(q2.items), 2)
        self.assertEqual(q2.items[1].label, '2')
        self.assertEqual(q2.items[1].text, 'NÃO')
        self.assertEqual(q2.comments[0], 'CARACTERÍSTICAS DO MORADOR')

    def test_of_markdown_file(self) -> None:
        self.assertRaises(
            FileNotFoundError, list,
            Question.of_markdown_file('-nonexistent-'))
        qs = list(Question.of_markdown_file('tests/data/census.md'))
        self.assertEqual(len(qs), 2)

    def test_to_markdown(self) -> None:
        q = Question('a', 'b', ['c'], {'u': 1, 'v': 2}, [
            Question.Answer('x', 'y', ['a'], {'w': 3}),
            Question.Answer('z', 'w', [], {'k': -1})])
        self.assertEqual(q.to_markdown(), '''\
# Question a. b [^1]
* (x) y [^2]
* (z) w

[^1]: c

[^2]: a
''')
        self.assertEqual(q.to_markdown(quoted=True), '''\
> # Question a. b [^1]
> * (x) y [^2]
> * (z) w
>
> [^1]: c
>
> [^2]: a
''')

        self.assertEqual(q.to_markdown(heading=0), '''\
**Question a. b** [^1]
* (x) y [^2]
* (z) w

[^1]: c

[^2]: a
''')


if __name__ == '__main__':
    unittest.main()
