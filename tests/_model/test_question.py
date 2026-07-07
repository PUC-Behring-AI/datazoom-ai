# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from dzai import Question


class Test(unittest.TestCase):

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

    def test_of_markdown(self) -> None:
        self.assertRaises(StopIteration, next, Question.of_markdown(''))
        q1, q2 = Question.of_markdown('''
# Question 1.6. SITUAÇÃO DO DOMICÍLIO
* (1) Urbana
* (3) Suburbana
* (5) Rural

## Variable v198. Situação no domicílio
* (1:=1) cidade ou vila
* (3:=3) área urbana isolada
* (5:=5) aglomerado rural
* (7:=5) zona rural

# Question 4.55. NO PERÍODO DE 30 DE JUNHO A 29 DE JULHO DE 2000, \
TOMOU ALGUMA PROVIDÊNCIA PARA CONSEGUIR ALGUM TRABALHO? [^1] [^2]
* (1) SIM
* (2) NÃO

[^1]: CARACTERÍSTICAS DO MORADOR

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
        self.assertIsInstance(q1, Question)
        self.assertEqual(q1.label, '1.6')
        self.assertEqual(q1.text, 'SITUAÇÃO DO DOMICÍLIO')
        self.assertEqual(len(q1.items), 3)
        self.assertEqual(q1.items[1].label, '3')
        self.assertEqual(q1.items[1].text, 'Suburbana')
        self.assertIsInstance(q2, Question)
        self.assertEqual(q2.label, '4.55')
        self.assertTrue(q2.text.startswith('NO PERÍODO DE 30 DE JUNHO'))
        self.assertEqual(len(q2.items), 2)
        self.assertEqual(q2.items[1].label, '2')
        self.assertEqual(q2.items[1].text, 'NÃO')
        self.assertEqual(q2.comments[0], 'CARACTERÍSTICAS DO MORADOR')


if __name__ == '__main__':
    unittest.main()
