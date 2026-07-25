# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import unittest

from dzai.census_br import CensusBR


class Test(unittest.TestCase):

    def test_instance(self) -> None:
        x = CensusBR()
        y = CensusBR()
        self.assertEqual(x, y)
        self.assertEqual(x, x.instance())

    def test__init__(self) -> None:
        x = CensusBR()
        self.assertEqual(len(x), 339 + 256)
        self.assertEqual(len(x.questions), 339)
        self.assertEqual(len(x.variables), 256)

    def test_by_year(self) -> None:
        x = CensusBR()
        years = {1970, 1980, 1991, 2000, 2010, 2022}
        self.assertEqual(set(x.by_year), years)
        self.assertEqual(sum(map(len, x.by_year.values())), len(x))
        for year in years:
            self.assertEqual(
                len(getattr(x, 'Q' + str(year))),
                len([q for q in x.questions if q.metadata['year'] == year]))
            self.assertEqual(
                len(getattr(x, 'V' + str(year))),
                len([v for v in x.variables if v.metadata['year'] == year]))

if __name__ == '__main__':
    unittest.main()
