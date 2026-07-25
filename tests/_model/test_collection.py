# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import unittest

from typing_extensions import assert_type

from dzai import Collection, Graph, Question, Variable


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
        self.assertEqual(len(x), 6)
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

    def test_maps_to(self) -> None:
        a = Question(
            'a', 'a', [
                Question.Answer('1', '1', metadata={'maps-to': ['a(2)', 'c']}),
                Question.Answer('2', '2', metadata={'maps-to': ['a(1)']})])
        b = Variable(
            'b', 'b', [Variable.Value('1', '1', metadata={
                'maps-from': ['c'], 'maps-to': 'a(2)'})],
            metadata={'maps-to': ['a', 'b(1)', 'w']})
        c = Question('c', 'c', metadata={'maps-from': 'c'})
        x = Collection([a, b, c]).resolve_maps_to()
        self.assertEqual(x.maps_to, Graph({
            a['1']: {a['2'], c},
            a['2']: {a['1']},
            c: {b['1'], c},
            b: {b['1'], a},
            b['1']: {a['2']}}))
        self.assertEqual(x.questions.maps_to, Graph({
            a['1']: {a['2'], c},
            a['2']: {a['1']},
            c: {c}}))
        self.assertEqual(x.variables.maps_to, Graph({b: {b['1']}}))
        self.assertTrue(x.resolve_maps_to(mode='strict', force=False))
        self.assertRaises(
            KeyError, x.resolve_maps_to, mode='strict', force=True)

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

    def test_of_markdown(self) -> None:
        from .test_question import MD
        x = Collection.of_markdown(MD)
        self.assertEqual(len(x), 4)
        self.assertEqual(len(x.questions), 2)
        self.assertEqual(len(x.variables), 2)
        self.assertEqual(x[0].label, '1.6')
        self.assertEqual(
            x.A('1.6(5)').metadata['footnotes'],
            ['Características do domicílio'])
        self.assertEqual(x[-1].label, 'v533')
        # file
        self.assertRaises(
            FileNotFoundError, Collection.of_markdown, path='-nonexistent-')
        x = Collection.of_markdown(path='tests/data/census.md')
        self.assertEqual(len(x), 4)
        # dir
        x = Collection.of_markdown(path='tests/data')
        self.assertEqual(len(x), 6)

    def test_to_markdown(self) -> None:
        x = Collection()
        self.assertEqual(x.to_markdown(), '')
        a, b, c = (
            Question('a', 'a', [
                Question.Answer('a1', 'a1', metadata={'footnotes': ['aaa']}),
                Question.Answer('a2', 'a2')]),
            Variable('b', 'b', [Variable.Value('b1', 'b1')]),
            Question('c', 'c', [Question.Answer('c1', 'c1')],
                     metadata={'footnotes': ['bbb', 'ccc']}))
        x = Collection([a, b, c])
        self.assertEqual(x.to_markdown(), '''\
# Question a. a
* (a1) a1 [^1]
* (a2) a2

[^1]: aaa

# Question c. c [^2] [^3]
* (c1) c1

[^2]: bbb

[^3]: ccc

# Variable b. b
* (b1) b1
''')
        self.assertEqual(Collection([b]).to_markdown(), '''\
# Variable b. b
* (b1) b1
''')

    def test_lookup(self) -> None:
        a, b, c = (
            Question('a', 'a', [
                Question.Answer('a1', 'a1'),
                Question.Answer('a2', 'a2')]),
            Variable('b', 'b', [Variable.Value('b1', 'b1')]),
            Question('c', 'c', [Question.Answer('c1', 'c1')]))
        x = Collection([a, b, c])
        self.assertEqual(x.lookup('a'), a)
        self.assertEqual(x.lookup('a(a1)'), a['a1'])
        self.assertRaises(KeyError, x.lookup, 'x')
        self.assertRaises(KeyError, x.lookup, 'x(y)')
        self.assertEqual(x.lookup('b(b1)'), b['b1'])

    def test_Q(self) -> None:
        a, b, c = Question('a', 'a'), Variable('b', 'b'), Question('c', 'c')
        x = Collection([a, b, c])
        self.assertEqual(x.Q('a'), a)
        self.assertRaises(KeyError, x.Q, 'b')
        self.assertEqual(x.Q('c'), c)
        self.assertRaises(KeyError, x.Q, 'z')

    def test_Qs(self) -> None:
        a, b, c = Question('a', 'a'), Variable('b', 'b'), Question('c', 'c')
        x = Collection([a, b, c])
        self.assertEqual(list(x.Qs('a', 'c')), [a, c])
        self.assertRaises(KeyError, list, x.Qs('b'))
        self.assertRaises(KeyError, list, x.Qs('z'))

    def test_A(self) -> None:
        a, b, c = (
            Question('a', 'a', [
                Question.Answer('a1', 'a1'),
                Question.Answer('a2', 'a2')]),
            Variable('b', 'b', [Variable.Value('b1', 'b1')]),
            Question('c', 'c', [Question.Answer('c1', 'c1')]))
        x = Collection([a, b, c])
        self.assertEqual(x.A('a(a2)'), a[1])
        self.assertRaises(KeyError, x.A, 'b(b1)')
        self.assertEqual(x.A('c(c1)'), c[0])
        self.assertRaises(KeyError, x.A, 'z(z0)')
        self.assertRaises(ValueError, x.A, 'z')

    def test_As(self) -> None:
        a, b, c = (
            Question('a', 'a', [
                Question.Answer('a1', 'a1'),
                Question.Answer('a2', 'a2')]),
            Variable('b', 'b', [Variable.Value('b1', 'b1')]),
            Question('c', 'c', [Question.Answer('c1', 'c1')]))
        x = Collection([a, b, c])
        self.assertEqual(list(x.As('a(a2)', 'c(c1)')), [a[1], c[0]])
        self.assertRaises(KeyError, list, x.As('b(b1)'))
        self.assertRaises(KeyError, list, x.As('z(z0)'))
        self.assertRaises(ValueError, list, x.As('z'))

    def test_V(self) -> None:
        a, b, c = Variable('a', 'a'), Question('b', 'b'), Variable('c', 'c')
        x = Collection([a, b, c])
        self.assertEqual(x.V('a'), a)
        self.assertRaises(KeyError, x.V, 'b')
        self.assertEqual(x.V('c'), c)
        self.assertRaises(KeyError, x.V, 'z')

    def test_Vs(self) -> None:
        a, b, c = Variable('a', 'a'), Question('b', 'b'), Variable('c', 'c')
        x = Collection([a, b, c])
        self.assertEqual(list(x.Vs('a', 'c')), [a, c])
        self.assertRaises(KeyError, list, x.Vs('b'))
        self.assertRaises(KeyError, list, x.Vs('z'))

    def test_W(self) -> None:
        a, b, c = (
            Variable('a', 'a', [
                Variable.Value('a1', 'a1'),
                Variable.Value('a2', 'a2')]),
            Question('b', 'b', [Question.Answer('b1', 'b1')]),
            Variable('c', 'c', [Variable.Value('c1', 'c1')]))
        x = Collection([a, b, c])
        self.assertEqual(x.W('a(a2)'), a[1])
        self.assertRaises(KeyError, x.W, 'b(b1)')
        self.assertEqual(x.W('c(c1)'), c[0])
        self.assertRaises(KeyError, x.W, 'z(z0)')
        self.assertRaises(ValueError, x.W, 'z')

    def test_Ws(self) -> None:
        a, b, c = (
            Variable('a', 'a', [
                Variable.Value('a1', 'a1'),
                Variable.Value('a2', 'a2')]),
            Question('b', 'b', [Question.Answer('b1', 'b1')]),
            Variable('c', 'c', [Variable.Value('c1', 'c1')]))
        x = Collection([a, b, c])
        self.assertEqual(list(x.Ws('a(a2)', 'c(c1)')), [a[1], c[0]])
        self.assertRaises(KeyError, list, x.Ws('b(b1)'))
        self.assertRaises(KeyError, list, x.Ws('z(z0)'))
        self.assertRaises(ValueError, list, x.Ws('z'))


if __name__ == '__main__':
    unittest.main()
