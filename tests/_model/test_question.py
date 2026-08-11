# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import pathlib
import unittest

from dzai import Question, Variable

with open('tests/data/census.md', encoding='utf-8') as fp:
    MD = fp.read()


class Test(unittest.TestCase):

    def test_check(self) -> None:
        self.assertRaises(TypeError, Question.check, 0)
        self.assertEqual(
            Question.check(Question('a', 'b')), Question('a', 'b'))
        self.assertEqual(Question.check(['a', 'b']), Question('a', 'b'))
        self.assertEqual(
            Question.check({'label': 'a', 'text': 'b'}),
            Question('a', 'b'))
        ###
        # TODO: It is possible to add a Value child to a Question.  Is this
        # a problem?  Note that we cannot add an Answer child to Variable
        # though.
        ###
        self.assertTrue(Question('a', 'b', [Variable.Value('a', 'b')]))

    def test__init__(self) -> None:
        q = Question('x', 'xyz')
        self.assertEqual(q.label, 'x')
        self.assertEqual(q.text, 'xyz')
        self.assertFalse(q.children)
        self.assertFalse(q.metadata)
        q = Question(
            label='x',
            text='xyz',
            children=[
                Question.Answer('a', 'aa'),
                {'label': 'b', 'text': 'bb'},  # type: ignore
                ['c', 'cc']],                  # type: ignore
            metadata={'u': 1, 'v': 2, 'w': 3})
        self.assertEqual(q.label, 'x')
        self.assertEqual(q.text, 'xyz')
        self.assertEqual(q.metadata, {'u': 1, 'v': 2, 'w': 3})
        self.assertEqual(len(q.answers), 3)
        self.assertEqual(q.answers, q.children)
        self.assertIsInstance(q.children, tuple)
        self.assertEqual(
            q.children[0].copy(parent=None),  # pyright: ignore
            Question.Answer('a', 'aa'))
        self.assertEqual(q[1].label, 'b')  # pyright: ignore
        self.assertEqual(q[2].label, 'c')  # pyright: ignore
        self.assertEqual(q[0].parent, q)  # pyright: ignore
        self.assertEqual(q[1].parent, q)  # pyright: ignore
        self.assertEqual(q[2].parent, q)  # pyright: ignore
        assert isinstance(q[0], Question.Answer)
        self.assertEqual(q[0].question, q)  # pyright: ignore

    def test__eq__(self) -> None:
        self.assertEqual(Question('a', 'b'), Question('a', 'b'))
        self.assertNotEqual(Question('b', 'a'), Question('a', 'b'))
        q1 = Question(
            'a', 'b', [
                Question.Answer('x', 'y', metadata={'w': 3}),
                Question.Answer('i', 'j')], metadata={'u': 1, 'v': 2})
        q2 = Question('a', 'b', [
            Question.Answer('x', 'y'),
            Question.Answer('i', 'j')])
        self.assertEqual(q1, q2)
        q3 = Question('a', 'b', [Question.Answer('i', 'j')])
        self.assertEqual(q1, q3)

    def test__getitem__(self) -> None:
        q = Question('a', 'b', [('x', 'y'), ('z', 'w')])  # type: ignore
        self.assertEqual(q[0], q.children[0])
        self.assertEqual(q[-1], q.children[1])
        self.assertEqual(q['x'], q.children[0])
        self.assertRaises(KeyError, q.__getitem__, 'w')

    def test__hash__(self) -> None:
        self.assertIsInstance(hash(Question('a', 'b')), int)
        q1 = Question('a', 'b')
        q2 = Question('a', 'b', [], metadata={'u': 1})
        self.assertEqual(hash(q1), hash(q2))
        q3 = Question('a', 'b', [Question.Answer('c', 'd')])
        self.assertEqual(hash(q1), hash(q3))

    def test__iter__(self) -> None:
        q = Question('a', 'b', [('x', 'y'), ('z', 'w')])  # type: ignore
        it = iter(q)
        self.assertEqual(list(it), list(q.children))

    def test__lt__(self) -> None:
        q = Question('a', 'b')
        v = Variable('c', 'd')
        self.assertLess(q, v)
        self.assertLessEqual(q, v)  # type: ignore
        self.assertGreater(v, q)
        self.assertGreaterEqual(v, q)  # type: ignore
        self.assertNotEqual(q, v)
        self.assertNotEqual(v, q)

    def test_copy(self) -> None:
        q = Question(
            'a', 'a', [
                Question.Answer('a1', 'a1', metadata={'i': 0}),
                Question.Answer('a2', 'a2', metadata={'i': 1})],
            metadata={'abc': 'def'})
        p = q.copy()
        self.assertEqual(p, q)
        self.assertIsNot(p, q)
        self.assertEqual(p.children, q.children)
        self.assertIsNot(p.children, q.children)
        self.assertEqual(p.children[0], q.children[0])
        self.assertIsNot(p.children[0], q.children[0])
        self.assertEqual(p.children[1], q.children[1])
        self.assertIsNot(p.children[1], q.children[1])
        self.assertIs(p.metadata, q.metadata)
        # replace
        p = q.copy(label='b')
        self.assertEqual(
            p, Question('b', 'a', q.children, metadata=q.metadata))
        self.assertIsNot(p.children, q.children)
        self.assertIsNot(p.children[0], q.children[0])
        p = q.copy(metadata={'def': 'ghi'})
        self.assertEqual(
            p, Question(q.label, q.text, q.children, metadata=p.metadata))
        self.assertIsNot(p.metadata, q.metadata)
        self.assertIsNot(p.children, q.children)
        self.assertIsNot(p.children[0], q.children[0])
        p = q.copy(children=[Question.Answer('a3', 'a3')])
        self.assertEqual(
            p, Question(q.label, q.text, p.children, metadata=p.metadata))
        self.assertIs(p.metadata, q.metadata)
        self.assertIsNot(p.children, q.children)
        self.assertIsNot(p.children[0], q.children[0])
        # update
        q = Question('a', 'a', [
            Question.Answer('a1', 'a1', metadata={'x': 0})])
        self.assertEqual(q[0].metadata['x'], 0)
        p = q.copy()
        p[0].metadata['x'] = 1
        self.assertEqual(p[0].metadata['x'], 1)
        self.assertEqual(q[0].metadata['x'], 1)

    def test_deepcopy(self) -> None:
        q = Question(
            'a', 'a', [
                Question.Answer('a1', 'a1', metadata={'i': 0}),
                Question.Answer('a2', 'a2', metadata={'i': 1})],
            metadata={'abc': 'def'})
        p = q.deepcopy()
        self.assertEqual(p, q)
        self.assertIsNot(p, q)
        self.assertEqual(p.children, q.children)
        self.assertIsNot(p.children, q.children)
        self.assertEqual(p.children[0], q.children[0])
        self.assertIsNot(p.children[0], q.children[0])
        self.assertIsNot(p.children[0].metadata, q.children[0].metadata)
        self.assertEqual(p.children[1], q.children[1])
        self.assertIsNot(p.children[1], q.children[1])
        self.assertEqual(p.metadata, q.metadata)
        self.assertIsNot(p.metadata, q.metadata)
        # replace
        p = q.deepcopy(label='b')
        self.assertEqual(
            p, Question('b', 'a', q.children, metadata=q.metadata))
        self.assertIsNot(p.children, q.children)
        self.assertIsNot(p.children[0], q.children[0])
        p = q.deepcopy(metadata={'def': 'ghi'})
        self.assertEqual(
            p, Question(q.label, q.text, q.children, metadata=p.metadata))
        self.assertIsNot(p.metadata, q.metadata)
        self.assertIsNot(p.children, q.children)
        self.assertIsNot(p.children[0], q.children[0])
        p = q.deepcopy(children=[Question.Answer('a3', 'a3')])
        self.assertEqual(
            p, Question(q.label, q.text, p.children, metadata=p.metadata))
        self.assertIsNot(p.metadata, q.metadata)
        self.assertIsNot(p.children, q.children)
        self.assertIsNot(p.children[0], q.children[0])
        # update
        q = Question('a', 'a', [
            Question.Answer('a1', 'a1', metadata={'x': 0})])
        self.assertEqual(q[0].metadata['x'], 0)
        p = q.deepcopy()
        p[0].metadata['x'] = 1
        self.assertEqual(p[0].metadata['x'], 1)
        self.assertEqual(q[0].metadata['x'], 0)

    def test_digest(self) -> None:
        q1 = Question('abc', 'def', metadata={'b': 2, 'a': 1})
        q2 = Question('abc', 'def')
        q3 = Question('abX', 'def')
        q4 = Question('abc', 'def', [('a', 'b')])  # type: ignore
        q5 = Question('abc', 'def', [('b', 'a'), ('a', 'b')])  # type: ignore
        q6 = Question('abc', 'def', [('a', 'b'), ('b', 'a')])  # type: ignore
        q7 = Question('abc', 'def', [
            ('a', 'b'),                                      # type: ignore
            Question.Answer('b', 'a', metadata={'x': 'z'})])
        self.assertEqual(q1.digest(), q2.digest())
        self.assertNotEqual(q1.digest(), q3.digest())
        self.assertEqual(q1.digest(), q4.digest())
        self.assertEqual(q5.digest(), q6.digest())
        self.assertEqual(q6.digest(), q7.digest())

    def test_of_dict(self) -> None:
        self.assertRaises(KeyError, Question.of_dict, {})
        self.assertRaises(ValueError, Question.of_dict, {'type': 'xyz'})
        q = Question(
            label='abc',
            text='def',
            metadata={'b': 2, 'a': 1})
        self.assertEqual(
            q,
            Question.of_dict(
                {'label': 'abc',
                 'text': 'def',
                 'metadata': {'a': 1, 'b': 2}}))
        q = q.copy(children=[
            Question.Answer('1', 'first', metadata={'i': 1}),
            Question.Answer('2', 'second')])
        self.assertEqual(
            q,
            Question.of_dict(
                {'label': 'abc',
                 'text': 'def',
                 'metadata': {'b': 2, 'a': 1},
                 'children': [
                     {'label': '1',
                      'text': 'first'},
                     {'label': '2',
                      'text': 'second'}]}))

    def test_to_dict(self) -> None:
        q = Question(
            label='abc',
            text='def',
            metadata={'a': 1, 'b': 2})
        self.assertEqual(
            q.to_dict(),
            {'type': 'Question',
             'label': 'abc',
             'text': 'def',
             'metadata': {'b': 2, 'a': 1},
             'children': []})
        q = q.copy(children=[
            Question.Answer('1', 'first'),
            Question.Answer('2', 'second')])
        self.assertEqual(
            q.to_dict(),
            {'type': 'Question',
             'label': 'abc',
             'text': 'def',
             'metadata': {'b': 2, 'a': 1},
             'children': [
                 {'type': 'Answer',
                  'metadata': {},
                  'label': '1',
                  'text': 'first'},
                 {'type': 'Answer',
                  'label': '2',
                  'metadata': {},
                  'text': 'second'}]})
        self.assertEqual(q, Question.of_dict(q.to_dict()))

    def test_to_text(self) -> None:
        q = Question(
            'a', 'b', [
                Question.Answer('x', 'y', metadata={'w': 3}),
                Question.Answer('i', 'j')],
            metadata={'u': 1, 'v': 2})
        self.assertEqual(q.to_text(), 'a. b?\n* y\n* j')
        self.assertEqual(q.to_text(text=False), '* y\n* j')
        self.assertEqual(q.to_text(text=False, sep=' '), '* y * j')
        self.assertEqual(q.to_text(children=False), 'a. b?')
        self.assertEqual(q.to_text(label=False, children=False), 'b?')
        self.assertEqual(q.to_text(text=False, children=False), '')
        self.assertEqual(q.to_text(text_suffix='|'), 'a. b|\n* y\n* j')
        self.assertEqual(q.to_text(
            labels=False, children=False, text_suffix=lambda s: '#'), 'b#')

    def test_to_json(self) -> None:
        q = Question(
            'a', 'b', [
                Question.Answer('x', 'y', metadata={'w': 3}),
                Question.Answer('i', 'j')],
            metadata={'u': 1, 'v': 2})
        self.assertEqual(q.to_json(), json.dumps(q.to_dict()))

    def test_of_markdown(self) -> None:
        self.assertRaises(StopIteration, next, Question.of_markdown(''))
        q1, q2 = Question.of_markdown(MD)
        self.assertIsInstance(q1, Question)
        self.assertEqual(q1.label, '1.6')
        self.assertEqual(q1.text, 'SITUAÇÃO DO DOMICÍLIO')
        self.assertEqual(len(q1), 3)
        self.assertEqual(q1[0].parent, q1)
        self.assertIsInstance(q1[0], Question.Answer)
        self.assertEqual(q1[1].parent, q1)
        self.assertIsInstance(q1[1], Question.Answer)
        self.assertEqual(q1[1].label, '3')
        self.assertEqual(q1[1].text, 'Suburbana')
        self.assertFalse(q1[1].metadata)
        self.assertEqual(q1[2].parent, q1)
        self.assertIsInstance(q1[2], Question.Answer)
        self.assertEqual(q1[2].label, '5')
        self.assertEqual(q1[2].text, 'Rural')
        self.assertEqual(
            q1[2].metadata['footnotes'],
            ['Características do domicílio'])
        self.assertIsInstance(q2, Question)
        self.assertEqual(q2.label, '4.55')
        self.assertTrue(q2.text.startswith('NO PERÍODO DE 30 DE JUNHO'))
        self.assertEqual(len(q2), 2)
        self.assertEqual(q2[1].label, '2')
        self.assertEqual(q2[1].text, 'NÃO')
        self.assertEqual(
            q2.metadata['footnotes'][0], 'CARACTERÍSTICAS DO MORADOR')
        # file
        self.assertRaises(
            FileNotFoundError, list,
            Question.of_markdown(path='-nonexistent-'))
        qs = list(Question.of_markdown(path='tests/data/census.md'))
        self.assertEqual(len(qs), 2)
        self.assertEqual(list(Question.of_markdown(
            pathlib.Path('tests/data/census.md'))), qs)
        self.assertRaises(TypeError, list, Question.of_markdown, {})
        # dir
        qs = list(Question.of_markdown(path='tests/data'))
        self.assertEqual(len(qs), 3)

    def test_to_markdown(self) -> None:
        q = Question(
            'a', 'b', [
                Question.Answer(
                    'x', 'y', metadata={'w': 3, 'footnotes': ['a']}),
                Question.Answer('z', 'w', metadata={'k': -1})],
            metadata={'u': 1, 'footnotes': ['c'], 'v': 2})
        self.assertEqual(q.to_markdown(), '''\
# Question a. b [^1] [^2]
* (x) y [^3] [^4]
* (z) w [^5]

[^1]: c

[^2]: {"u": 1, "v": 2}

[^3]: a

[^4]: {"w": 3}

[^5]: {"k": -1}
''')
        self.assertEqual(q.to_markdown(quoted=True), '''\
> # Question a. b [^1] [^2]
> * (x) y [^3] [^4]
> * (z) w [^5]
>
> [^1]: c
>
> [^2]: {"u": 1, "v": 2}
>
> [^3]: a
>
> [^4]: {"w": 3}
>
> [^5]: {"k": -1}
''')

        self.assertEqual(q.to_markdown(heading=0), '''\
**Question a. b** [^1] [^2]
* (x) y [^3] [^4]
* (z) w [^5]

[^1]: c

[^2]: {"u": 1, "v": 2}

[^3]: a

[^4]: {"w": 3}

[^5]: {"k": -1}
''')


if __name__ == '__main__':
    unittest.main()
