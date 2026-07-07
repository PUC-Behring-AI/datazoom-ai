# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import Variable


class Test(unittest.TestCase):

    def test_of_dict(self) -> None:
        self.assertRaises(KeyError, Variable.of_dict, {})
        v = Variable(
            label='abc',
            text='def',
            comments=['xyz', 'ijk'],
            metadata={'b': 2, 'a': 1})
        self.assertEqual(
            v,
            Variable.of_dict(
                {'label': 'abc',
                 'text': 'def',
                 'comments': ['xyz', 'ijk'],
                 'metadata': {'a': 1, 'b': 2}}))
        v._add_item(Variable.Value(  # pyright: ignore
            label='1',
            text='first',
            comments=['1.1', '2.2']))
        v._add_item(Variable.Value(  # pyright: ignore
            label='2',
            text='second'))
        self.assertEqual(
            v,
            Variable.of_dict(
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
        v = Variable(
            label='abc',
            text='def',
            comments=['xyz', 'ijk'],
            metadata={'a': 1, 'b': 2})
        self.assertEqual(
            v.to_dict(),
            {'type': 'Variable',
             'label': 'abc',
             'text': 'def',
             'comments': ['xyz', 'ijk'],
             'metadata': {'b': 2, 'a': 1},
             'items': []})
        v._add_item(Variable.Value(  # pyright: ignore
            label='1',
            text='first',
            comments=['1.1', '2.2']))
        v._add_item(Variable.Value(  # pyright: ignore
            label='2',
            text='second'))
        self.assertEqual(
            v.to_dict(),
            {'type': 'Variable',
             'label': 'abc',
             'text': 'def',
             'comments': ['xyz', 'ijk'],
             'metadata': {'b': 2, 'a': 1},
             'items': [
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
        self.assertEqual(v, Variable.of_dict(v.to_dict()))

    def test_of_markdown(self) -> None:
        u, v = Variable.of_markdown('''
# Question 1.6. SITUAÇÃO DO DOMICÍLIO
* (1) Urbana
* (3) Suburbana
* (5) Rural

## Variable v198. Situação no domicílio
* (1:=1) cidade ou vila
* (3:=3) área urbana isolada
* (5:=5) aglomerado rural
* (7:=5) zona rural

This is some unrelated text.

# Variable v533. Posição no estabelecimento
* (0) sem remuneração
* (1) trabalhador agrícola volante – com intermediário
* (2) trabalhador agrícola volante – sem intermediário
* (3) parceiro ou empregado
* (4) parceiro ou empregador
* (5) parceiro ou conta própria
* (6) empregado
* (7) empregador
* (8) conta própria
* (9) sem declaração
        ''')
        self.assertIsInstance(u, Variable)
        self.assertEqual(u.label, 'v198')
        self.assertEqual(u.text, 'Situação no domicílio')
        self.assertEqual(len(u.items), 4)
        self.assertEqual(u.items[-1].label, '7')
        self.assertEqual(u.items[-1].text, 'zona rural')
        self.assertEqual(u.items[-1].metadata['map'], '1.6(5)')
        self.assertIsInstance(v, Variable)
        self.assertEqual(v.label, 'v533')
        self.assertEqual(v.text, 'Posição no estabelecimento')
        self.assertEqual(len(v.items), 10)


if __name__ == '__main__':
    unittest.main()
