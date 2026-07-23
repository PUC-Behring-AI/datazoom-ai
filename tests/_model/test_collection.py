# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import unittest

from typing_extensions import assert_type

from dzai import Collection, Question, Variable


class Test(unittest.TestCase):

    def test_check(self) -> None:
        self.assertRaises(TypeError, Collection.check, 0)
        self.assertEqual(
            Collection.check([Question('a', 'a'), Question('b', 'b')]),
            Collection.check(
                Collection([Question('a', 'a'), Question('b', 'b')])))

    def test_combined_product(self) -> None:
        a = Question('a', 'a')
        b = Question('b', 'b')
        c = Variable('c', 'c')
        d = Question('d', 'd')
        e = Variable('e', 'e')
        x = Collection([a, b])
        y = Collection([c])
        z = Collection([d, e])
        self.assertEqual(
            [(a, b) for a, b in sorted(
                Collection.combined_product([x, y, z]))],
            sorted([
                (a, c),
                (a, d),
                (a, e),
                (b, c),
                (b, d),
                (b, e),
                (c, d),
                (c, e)]))

    def test_combined_answer_product(self) -> None:
        a = Question('a', 'a', [
            Question.Answer('a1', 'a1'),
            Question.Answer('a2', 'a2')])
        b = Variable('b', 'b', [
            Variable.Value('b1', 'b1'),
            Variable.Value('b2', 'b2'),
            Variable.Value('b3', 'b3')])
        c = Variable('c', 'c', children=[Variable.Value('c1', 'c1')])
        d = Variable('d', 'd', [Variable.Value('d1', 'd1')])
        x = Collection([a, b])
        y = Collection([c])
        z = Collection([d])
        A = sorted(Collection.combined_answer_product([x, y, z]))
        B = sorted([
                (a[0], c[0]),
                (a[0], d[0]),
                (a[1], c[0]),
                (a[1], d[0]),
                (b[0], c[0]),
                (b[0], d[0]),
                (b[1], c[0]),
                (b[1], d[0]),
                (b[2], c[0]),
                (b[2], d[0]),
                (c[0], d[0])])
        self.assertEqual(A, B)
        C = sorted(Collection.combined_answer_product(
            [x, y, z], include_swap=True))
        self.assertEqual(C, sorted(B + [(v, u) for u, v in B]))

    def test__init__(self) -> None:
        x = Collection()
        self.assertEqual(x.children, [])
        self.assertEqual(len(x), 0)
        self.assertEqual(list(x), [])
        self.assertIs(x, x.questions)
        assert_type(x.questions, Collection[Question])
        self.assertIs(x, x.variables)
        assert_type(x.variables, Collection[Variable])
        x = Collection([
            Question('a', 'a'),
            Question('a', 'b'),
            Variable('a', 'a'),
            Variable('b', 'b'),
            Question('c', 'c'),
            Variable('d', 'd')])
        self.assertEqual(
            x.questions,
            Collection([
                Question('a', 'a'),
                Question('a', 'b'),
                Question('c', 'c')]))
        self.assertEqual(
            x.variables,
            Collection([
                Variable('a', 'a'),
                Variable('b', 'b'),
                Variable('d', 'd')]))
        # preprocess
        x = Collection(
            [Question('a', 'a'), Variable('a', 'b')],
            preprocess=lambda x: None)
        self.assertEqual(len(x), 0)
        self.assertEqual(x, Collection([]))

    def test__eq__(self) -> None:
        self.assertEqual(
            Collection([Variable('a', 'b'), Variable('b', 'a')]),
            Collection([Variable('b', 'a'), Variable('a', 'b')]))
        self.assertNotEqual(
            Collection([Variable('a', 'b'), Variable('b', 'a')]),
            Collection([Variable('b', 'a'), Variable('a', 'a')]))

    def test__lt__(self) -> None:
        self.assertLess(
            Collection([Question('a', 'a'), Question('b', 'b')]),
            Collection([Question('b', 'b')]))
        self.assertLess(
            Collection([Question('b', 'b'), Question('b', 'b')]),
            Collection([Variable('a', 'a')]))
        self.assertGreater(
            Collection([Variable('a', 'a'), Question('b', 'b')]),
            Collection([Question('b', 'b')]))

    def test__getitem__(self) -> None:
        a, b = Question('a', 'a'), Variable('b', 'b')
        x = Collection([a, b, a])
        self.assertEqual(x[0], a)
        self.assertEqual(x[-1], b)
        self.assertEqual(x[:1], [a])
        self.assertEqual(x['a'], a)
        self.assertEqual(x['b'], b)
        self.assertRaises(KeyError, x.__getitem__, 'c')
        self.assertEqual(x.questions['a'], a)
        self.assertRaises(KeyError, x.questions.__getitem__, 'b')
        self.assertEqual(x.variables['b'], b)
        self.assertRaises(KeyError, x.variables.__getitem__, 'a')

    def test_digest(self) -> None:
        a = Question('a', 'abc')
        b = Question('b', 'def')
        x = Collection([a, b])
        y = Collection([b, a, Question('a', 'abc', metadata={'a': 'b'})])
        self.assertEqual(x, y)
        self.assertEqual(x.digest(), y.digest())

    def test_of_dict(self) -> None:
        a = Question('a', 'aa')
        b = Question('b', 'bb')
        v = Variable('v', 'vv')
        self.assertEqual(
            Collection.of_dict(
                {'children': [
                    a.to_dict(), b.to_dict(), v.to_dict(), a.to_dict()]}),
            Collection.check([v, b, a]))

    def test_to_dict(self) -> None:
        a = Question('a', 'aa', [Question.Answer('u', 'uu')])
        x = Collection(
            [a], metadata={'abc': 33, 'def': [1, 2, 3]})
        self.assertDictEqual(
            x.to_dict(),
            {'type': 'Collection',
             'children': [
                 {'type': 'Question',
                  'label': 'a',
                  'text': 'aa',
                  'children': [
                      {'type': 'Answer',
                       'label': 'u',
                       'text': 'uu',
                       'metadata': {}}],
                  'metadata': {}}],
             'metadata': {
                 'abc': 33,
                 'def': [1, 2, 3],
             }})

    def test_of_json(self) -> None:
        a = Question('a', 'aa', metadata={'x': 123})
        b = Question('b', 'bb')
        v = Variable('v', 'vv')
        x = Collection([a, v, b, v], metadata={'x': 1})
        self.assertEqual(x, Collection.of_json(json.dumps(x.to_dict())))

    def test_to_json(self) -> None:
        a = Question('a', 'aa', metadata={'x': 123})
        b = Question('b', 'bb')
        v = Variable('v', 'vv')
        x = Collection([a, v, b, v], metadata={'x': 1})
        self.assertEqual(x.to_json(), json.dumps(x.to_dict()))


if __name__ == '__main__':
    unittest.main()
