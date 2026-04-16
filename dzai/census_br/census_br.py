# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import dataclasses
import importlib
import logging
import pathlib
import re

import pandas

from ..model import Itemization, Question, Variable
from ..task import QuestionMatch
from ..typing import (
    Any,
    Callable,
    cast,
    ClassVar,
    Final,
    Iterable,
    Iterator,
    Self,
    Sequence,
    Set,
    TypeVar,
)

_logger: Final[logging.Logger] = logging.getLogger(__name__)


T = TypeVar('T')

with importlib.resources.path('dzai.census_br') as dir:  # pyright: ignore
    _DATA_DIR: Final[pathlib.Path] = dir / 'data'


@dataclasses.dataclass
class CensusBR:
    """The Census BR dataset."""

    #: Singleton instance.
    _instance: ClassVar[CensusBR | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        assert cls._instance is not None
        return cast(Self, cls._instance)

    #: All questions.
    questions: Sequence[Question]

    #: Questions by label.
    questions_by_label: dict[str, Question]

    #: Questions by year.
    questions_by_year: dict[int, Sequence[Question]]

    #: All variables.
    variables: Sequence[Question]

    #: Variables by label.
    variables_by_label: dict[str, Variable]

    #: Variables by year.
    variables_by_year: dict[int, Sequence[Variable]]

    _re_split_label: ClassVar[re.Pattern] = re.compile(r'^(\d+)\.(.*)')

    def __init__(self) -> None:
        self.questions = []
        self.questions_by_label = dict()
        self.questions_by_year = collections.defaultdict(list)
        self.variables = []
        self.variables_by_label = dict()
        self.variables_by_year = collections.defaultdict(list)
        for obj in Itemization.of_markdown_dir(_DATA_DIR):
            if isinstance(obj, Question):
                self.questions.append(obj)  # type: ignore
                self.questions_by_label[obj.label] = obj
            elif isinstance(obj, Variable):
                self.variables.append(obj)  # type: ignore
                self.variables_by_label[obj.label] = obj
            else:
                _logger.warn(
                    'unexpected itemization type: %s', type(obj))
                continue
            m = self._re_split_label.match(obj.label)
            if m is None:
                _logger.warn('cannot determine year of %s', obj)
                continue
            year = int(m.group(1))
            obj.metadata['year'] = int(year)
            if isinstance(obj, Question):
                self.questions_by_year[year].append(obj)  # type: ignore
            elif isinstance(obj, Variable):
                self.variables_by_year[year].append(obj)  # type: ignore
            else:
                raise RuntimeError('should not get here')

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

    def _get_summary_dataframes(
            self
    ) -> tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]:
        """Census BR summary dataframes."""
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
        df_sum = df[[
            'questions', 'answers',
            'variables', 'values']].sum().to_frame(name='sum')
        df_mean = df[[
            'questions', 'answers', 'answers/question',
            'variables', 'values', 'values/variable']].mean().to_frame(
                name='mean')
        return df, df_sum, df_mean

    def __str__(self) -> str:
        f = (lambda x: f'{x:.1f}')

        def it() -> Iterator[str]:
            stats, count, mean = self._get_summary_dataframes()
            yield stats.to_string(index=False, float_format=f)
            yield ''
            yield count.to_string(float_format=f)
            yield ''
            yield mean.to_string(float_format=f)
        return '\n'.join(it())

    def to_markdown(self) -> str:
        def it() -> Iterator[str]:
            stats, count, mean = self._get_summary_dataframes()
            yield stats.to_markdown(
                index=False,
                floatfmt=('.0f', '.0f', '.0f', '.1f', '.0f', '.0f', '.1f'))
            yield ''
            yield count.to_markdown()
            yield ''
            yield mean.to_markdown(floatfmt=(None, '.1f'))
        return '\n'.join(it())

    def _repr_markdown_(self) -> str:
        return self.to_markdown()

    def print_summary(self) -> None:
        """Prints Census BR summary."""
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
        with pandas.option_context('display.float_format', '{:.1f}'.format):
            df = pandas.DataFrame(list(it()))
            print('== STATS ==')
            print(df.to_string(index=False))
            print()
            print('-- COUNT --')
            print(df[[
                'questions', 'answers',
                'variables', 'values']].sum().to_string())
            print()
            print('-- MEAN --')
            print(df[
                ['questions', 'answers', 'answers/question',
                 'variables', 'values', 'values/variable']].mean().to_string())

    @classmethod
    def _load_gold(cls, filename: str, f: Callable[[pathlib.Path], T]) -> T:
        return f(_DATA_DIR / 'gold' / filename)

    class QuestionMatch(QuestionMatch):
        """Census BR question match."""

        @classmethod
        def load_gold_common_sense(cls) -> Set[Set[Question]]:
            """Loads the 'common-sense' gold question match results."""
            return frozenset(CensusBR._load_gold(
                'question-pair-match-common-sense.csv',
                cls._load_gold_csv))

        @classmethod
        def _load_gold_csv(
                cls,
                path: pathlib.Path
        ) -> Iterator[Set[Question]]:
            import csv
            cs = CensusBR()
            with open(path, 'r', encoding='utf-8') as fp:
                for left, right, comment in csv.reader(fp):
                    if left and right:
                        yield frozenset((cs.Q(left), cs.Q(right)))

        def __init__(
                self,
                collections: Iterable[Iterable[Question]] | None,
                **kwargs: Any
        ) -> None:
            if collections is None:
                collections = CensusBR().questions_by_year.values()
            assert collections is not None
            super().__init__(collections, **kwargs)
