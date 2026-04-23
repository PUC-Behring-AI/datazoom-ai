# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import dataclasses
import importlib
import logging
import pathlib
import random
import re

import pandas

from ..model import Itemization, Question, Variable
from ..task import PairwiseQuestionMatch as _PairwiseQuestionMatch
from ..task import QuestionPairMatch1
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

    #: Flag that indicates whether singleton instance was initialized.
    _instance_init_called: ClassVar[bool] = False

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
        if self._instance_init_called:
            return              # nothing to do
        self.questions = []
        self.questions_by_label = dict()
        self.questions_by_year = collections.defaultdict(list)
        self.variables = []
        self.variables_by_label = dict()
        self.variables_by_year = collections.defaultdict(list)
        num_qs, num_vs = 0, 0
        for obj in Itemization.of_markdown_dir(_DATA_DIR):
            if isinstance(obj, Question):
                self.questions.append(obj)  # type: ignore
                self.questions_by_label[obj.label] = obj
                num_qs += 1
            elif isinstance(obj, Variable):
                self.variables.append(obj)  # type: ignore
                self.variables_by_label[obj.label] = obj
                num_vs += 1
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
        _logger.debug(
            'loaded %d questions, %d variables from %s',
            num_qs, num_vs, _DATA_DIR)
        type(self)._instance_init_called = True

    def __str__(self) -> str:
        f: Callable[[float], str] = (lambda x: f'{x:.1f}')

        def it() -> Iterator[str]:
            stats, count, mean = self.to_summary_dataframes()
            yield stats.to_string(index=False, float_format=f)
            yield ''
            yield count.to_string(float_format=f)
            yield ''
            yield mean.to_string(float_format=f)
        return '\n'.join(it())

    def to_summary_dataframes(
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

    def to_markdown(self) -> str:
        def it() -> Iterator[str]:
            stats, count, mean = self.to_summary_dataframes()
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

    def Q(self, label: str) -> Question:
        """The question with the given label."""
        return self.questions_by_label[label]

    def Qs(self, *labels: str) -> Iterator[Question]:
        """The questions with the given labels."""
        return map(self.Q, labels)

    @dataclasses.dataclass
    class QuestionSequence(Sequence[Question]):
        """Question sequence."""

        #: Underlying data.
        data: Sequence[Question]

        def __getitem__(self, i):
            return self.data[i]

        def __len__(self) -> int:
            return len(self.data)

        def choice(self) -> Question:
            """Gets a random question from question sequence."""
            return random.choice(self.data)

        def sample(
                self,
                k: int = 1,
                counts: Sequence[int] | None = None
        ) -> Self:
            """Gets a random sample of question sequence."""
            return type(self)(random.sample(self.data, k))

        def product(
                self,
                other: Sequence[Question],
                *others: Sequence[Question]
        ) -> Iterator[tuple[Question, Question]]:
            """Computes the product of question sequence and others."""
            import itertools
            return itertools.product(self, other, *others)  # type: ignore

    @property
    def Q1970(self) -> QuestionSequence:
        """The 1970 questions."""
        return self.QuestionSequence(self.questions_by_year[1970])

    @property
    def Q1980(self) -> QuestionSequence:
        """The 1980 questions."""
        return self.QuestionSequence(self.questions_by_year[1980])

    @property
    def Q1991(self) -> QuestionSequence:
        """The 1991 questions."""
        return self.QuestionSequence(self.questions_by_year[1991])

    @property
    def Q2000(self) -> QuestionSequence:
        """The 2000 questions."""
        return self.QuestionSequence(self.questions_by_year[2000])

    @property
    def Q2010(self) -> QuestionSequence:
        """The 2010 questions."""
        return self.QuestionSequence(self.questions_by_year[2010])

    @property
    def Q2022(self) -> QuestionSequence:
        """The 2022 questions."""
        return self.QuestionSequence(self.questions_by_year[2022])

    def V(self, label: str) -> Variable:
        """The variable with the given label."""
        return self.variables_by_label[label]

    def Vs(self, *labels: str) -> Iterator[Variable]:
        """The variables with the given labels."""
        return map(self.V, labels)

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

    class PairwiseQuestionMatch(_PairwiseQuestionMatch):
        """Census BR pairwise question match."""

        @dataclasses.dataclass
        class GroundTruth(Sequence[
                tuple[tuple[Question, Question], QuestionPairMatch1.Label]]):
            """Ground-truth collection for pairwise question match."""

            #: Underlying data.
            data: Sequence[tuple[tuple[Question, Question],
                                 QuestionPairMatch1.Label]] = ()

            def __post_init__(self) -> None:
                self._data_dict = {}
                for (l, r), t in self.data:
                    self._data_dict[(l, r)] = t
                    self._data_dict[(r, l)] = t

            def __getitem__(self, i):
                return self.data[i]

            def __iter__(
                    self
            ) -> Iterator[tuple[tuple[Question, Question],
                                QuestionPairMatch1.Label]]:
                return iter(self.data)

            def __len__(self) -> int:
                return len(self.data)

            @classmethod
            def _load_csv(
                    cls,
                    path: pathlib.Path
            ) -> Iterator[tuple[tuple[Question, Question],
                                QuestionPairMatch1.Label]]:
                import csv
                cs = CensusBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    for left, right, comment in csv.reader(fp):
                        if left and right:
                            yield ((cs.Q(left), cs.Q(right)),
                                   QuestionPairMatch1.Label('yes'))

            def filter(
                    self,
                    label: QuestionPairMatch1.Label | str,
                    population: Iterable[tuple[Question, Question]]
            ) -> Iterator[tuple[Question, Question]]:
                """Gets all examples with label occurring in population."""
                for lr in population:
                    if lr in self._data_dict:
                        if self._data_dict[lr] == label:
                            yield lr

            def lookup(
                    self,
                    key: tuple[Question, Question],
                    default: QuestionPairMatch1.Label | None = None
            ) -> QuestionPairMatch1.Label | None:
                """Gets the label associated with the given question pair."""
                return self._data_dict.get(key, default)

        @dataclasses.dataclass
        class GroundTruthCommonSense(GroundTruth):
            def __post_init__(self) -> None:
                self.data = tuple(self._load_csv(
                    _DATA_DIR / 'gold'
                    / 'question-pair-match-common-sense.csv'))
                super().__post_init__()
