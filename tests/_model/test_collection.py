# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import unittest

from dzai import Collection, Question, Variable


class Test(unittest.TestCase):

    def test_check(self) -> None:
        self.assertRaises(TypeError, Collection.check, 0)
        self.assertEqual(
            Collection.check([Question('a', 'a'), Question('b', 'b')]),
            Collection.check(
                Collection({Question('a', 'a'), Question('b', 'b')})))

    def test__init__(self) -> None:
        x = Collection()
        self.assertEqual(x.data, set())
        self.assertEqual(len(x), 0)
        self.assertEqual(list(x), [])

    def test__eq__(self) -> None:
        self.assertEqual(
            Collection({Variable('a', 'b'), Variable('b', 'a')}),
            Collection({Variable('b', 'a'), Variable('a', 'b')}))
        self.assertNotEqual(
            Collection({Variable('a', 'b'), Variable('b', 'a')}),
            Collection({Variable('b', 'a'), Variable('a', 'a')}))

    def test__hash__(self) -> None:
        self.assertEqual(
            hash(Collection({Variable('a', 'b'), Variable('b', 'a')})),
            hash(Collection({Variable('b', 'a'), Variable('a', 'b')})))

    def test_digest(self) -> None:
        a = Question('a', 'abc')
        b = Question('b', 'def')
        x = Collection({a, b})
        y = Collection([b, a, Question('a', 'abc', ['def'])])  # type: ignore
        self.assertEqual(x, y)
        self.assertEqual(x.digest(), y.digest())

    def test_of_dict(self) -> None:
        a = Question('a', 'aa')
        b = Question('b', 'bb')
        v = Variable('v', 'vv')
        self.assertEqual(
            Collection.of_dict(
                {'data': [
                    a.to_dict(), b.to_dict(), v.to_dict(), a.to_dict()]}),
            Collection.check([v, b, a]))

    def test_to_dict(self) -> None:
        a = Question('a', 'aa', items=[Question.Answer('u', 'uu')])
        x = Collection({a}, metadata={'abc': 33, 'def': [1, 2, 3]})
        self.assertDictEqual(
            x.to_dict(),
            {'type': 'Collection',
             'data': [
                 {'type': 'Question',
                  'label': 'a',
                  'text': 'aa',
                  'items': [
                      {'type': 'Answer',
                       'label': 'u',
                       'text': 'uu',
                       'comments': [],
                       'metadata': {}}],
                  'comments': [],
                  'metadata': {}}],
             'metadata': {
                 'abc': 33,
                 'def': [1, 2, 3],
             }})

    def test_of_json(self) -> None:
        a = Question('a', 'aa', metadata={'x': 123})
        b = Question('b', 'bb', comments=['aaa'])
        v = Variable('v', 'vv')
        x = Collection({a, v, b, v}, metadata={'x': 1})
        self.assertEqual(x, Collection.of_json(json.dumps(x.to_dict())))

    def test_to_json(self) -> None:
        a = Question('a', 'aa', metadata={'x': 123})
        b = Question('b', 'bb', comments=['aaa'])
        v = Variable('v', 'vv')
        x = Collection({a, v, b, v}, metadata={'x': 1})
        self.assertEqual(x.to_json(), json.dumps(x.to_dict()))


if __name__ == '__main__':
    unittest.main()
