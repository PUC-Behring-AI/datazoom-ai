# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import dataclasses
import logging
import re

from ..model import Itemization, Question, Variable
from ..typing import ClassVar, Final, Iterator, Self, Sequence

_logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclasses.dataclass
class CensusBR:

    #: All questions.
    questions: Sequence[Question] = dataclasses.field(default_factory=list)

    #: Questions by label.
    questions_by_label: dict[str, Question] =\
        dataclasses.field(default_factory=dict)

    #: Questions by year.
    questions_by_year: dict[int, Sequence[Question]] =\
        dataclasses.field(
            default_factory=lambda: collections.defaultdict(list))

    #: All variables.
    variables: Sequence[Question] = dataclasses.field(default_factory=list)

    #: Variables by label.
    variables_by_label: dict[str, Variable] =\
        dataclasses.field(default_factory=dict)

    #: Variables by year.
    variables_by_year: dict[int, Sequence[Variable]] =\
        dataclasses.field(
            default_factory=lambda: collections.defaultdict(list))

    _re_split_label: ClassVar[re.Pattern] = re.compile(r'^(\d+)\.(.*)')

    @classmethod
    def load(cls) -> Self:
        """Loads Census BR data."""
        import importlib
        census = cls()
        with importlib.resources.path(  # pyright: ignore
                'dzai.census_br.data') as dir:
            for obj in Itemization.of_markdown_dir(dir):
                if isinstance(obj, Question):
                    census.questions.append(obj)  # type: ignore
                    census.questions_by_label[obj.label] = obj
                elif isinstance(obj, Variable):
                    census.variables.append(obj)  # type: ignore
                    census.variables_by_label[obj.label] = obj
                else:
                    _logger.warn(
                        'unexpected itemization type: %s', type(obj))
                    continue
                m = cls._re_split_label.match(obj.label)
                if m is None:
                    _logger.warn('cannot determine year of %s', obj)
                    continue
                year = int(m.group(1))
                obj.metadata['year'] = int(year)
                if isinstance(obj, Question):
                    census.questions_by_year[year].append(obj)  # type: ignore
                elif isinstance(obj, Variable):
                    census.variables_by_year[year].append(obj)  # type: ignore
                else:
                    raise RuntimeError('should not get here')
        return census

    def Q(self, label: str) -> Question:
        """The question with the given label."""
        return self.questions_by_label[label]

    @property
    def Q1970(self) -> Sequence[Question]:
        """The 1970 questions."""
        return self.questions_by_year[1970]

    @property
    def Q1980(self) -> Sequence[Question]:
        """The 1980 questions."""
        return self.questions_by_year[1980]

    @property
    def Q1991(self) -> Sequence[Question]:
        """The 1991 questions."""
        return self.questions_by_year[1991]

    @property
    def Q2000(self) -> Sequence[Question]:
        """The 2000 questions."""
        return self.questions_by_year[2000]

    @property
    def Q2010(self) -> Sequence[Question]:
        """The 2010 questions."""
        return self.questions_by_year[2010]

    @property
    def Q2022(self) -> Sequence[Question]:
        """The 2022 questions."""
        return self.questions_by_year[2022]

    def V(self, label: str) -> Variable:
        """The variable with the given label."""
        return self.variables_by_label[label]

    @property
    def V1970(self) -> Sequence[Variable]:
        """The 1970 variables."""
        return self.variables_by_year[1970]

    @property
    def V1980(self) -> Sequence[Variable]:
        """The 1980 variables."""
        return self.variables_by_year[1980]

    @property
    def V1991(self) -> Sequence[Variable]:
        """The 1991 variables."""
        return self.variables_by_year[1991]

    @property
    def V2000(self) -> Sequence[Variable]:
        """The 2000 variables."""
        return self.variables_by_year[2000]

    @property
    def V2010(self) -> Sequence[Variable]:
        """The 2010 variables."""
        return self.variables_by_year[2010]

    @property
    def V2022(self) -> Sequence[Variable]:
        """The 2022 variables."""
        return self.variables_by_year[2022]

    def print_statistics(self) -> None:
        """Print general statistics about the Census BR dataset."""
        import pandas

        def it() -> Iterator[dict[str, int | float]]:
            for year in self.questions_by_year:
                qs = self.questions_by_year[year]
                vs = self.variables_by_year[year]
                num_qs = len(qs)
                num_vs = len(vs)
                num_as = sum(len(q.items) for q in qs)
                num_ws = sum(len(v.items) for v in vs)
                yield {
                    'year': year,
                    'questions': num_qs,
                    'answers': num_as,
                    'answers/question': num_as/num_qs,
                    'variables': num_vs,
                    'values': num_ws,
                    'values/variable': (num_ws/num_vs
                                        if num_vs > 0 else float('nan'))}
        df = pandas.DataFrame(list(it()))
        print('== STATS ==')
        print(df)
        print()
        print('-- TOTAL --')
        print(df[['questions', 'answers', 'variables', 'values']].sum())
        print()
        print('-- MEAN --')
        print(df[['questions', 'answers', 'answers/question',
                  'variables', 'values', 'values/variable']].mean())
