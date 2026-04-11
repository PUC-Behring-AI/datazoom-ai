# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import Variable


class Test(unittest.TestCase):

    def test_of_dict(self) -> None:
        self.assertRaises(KeyError, Variable.of_dict, {})
        var = Variable(
            label='abc',
            text='def',
            comments=['xyz', 'ijk'],
            metadata={'b': 2, 'a': 1})
        self.assertEqual(
            var,
            Variable.of_dict(
                {'label': 'abc',
                 'text': 'def',
                 'comments': ['xyz', 'ijk'],
                 'metadata': {'a': 1, 'b': 2}}))
        var.add_child(Variable.Value(
            label='1',
            text='first',
            comments=['1.1', '2.2']))
        var.add_child(Variable.Value(
            label='2',
            text='second'))
        self.assertEqual(
            var,
            Variable.of_dict(
                {'label': 'abc',
                 'text': 'def',
                 'comments': ['xyz', 'ijk'],
                 'metadata': {'b': 2, 'a': 1},
                 'children': [
                     {'label': '1',
                      'text': 'first',
                      'comments': ['1.1', '2.2']},
                     {'label': '2',
                      'text': 'second'}]}))

    def test_to_dict(self) -> None:
        var = Variable(
            label='abc',
            text='def',
            comments=['xyz', 'ijk'],
            metadata={'a': 1, 'b': 2})
        self.assertEqual(
            var.to_dict(),
            {'type': 'Variable',
             'label': 'abc',
             'text': 'def',
             'comments': ['xyz', 'ijk'],
             'metadata': {'b': 2, 'a': 1},
             'children': []})
        var.add_child(Variable.Value(
            label='1',
            text='first',
            comments=['1.1', '2.2']))
        var.add_child(Variable.Value(
            label='2',
            text='second'))
        self.assertEqual(
            var.to_dict(),
            {'type': 'Variable',
             'label': 'abc',
             'text': 'def',
             'comments': ['xyz', 'ijk'],
             'metadata': {'b': 2, 'a': 1},
             'children': [
                 {'type': 'Value',
                  'metadata': {},
                  'label': '1',
                  'text': 'first',
                  'comments': ['1.1', '2.2']},
                 {'type': 'Value',
                  'label': '2',
                  'metadata': {},
                  'comments': [],
                  'text': 'second'}]})
        self.assertEqual(var, Variable.of_dict(var.to_dict()))


if __name__ == '__main__':
    unittest.main()
