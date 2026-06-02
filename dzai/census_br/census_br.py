# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import dataclasses
import functools
import importlib
import itertools
import logging
import pathlib
import re

import pandas

from ..model import Itemization, Question, Variable
from ..task import AnswerPairMatch1 as APM1
from ..task import QuestionPairMatch1 as QPM1
from ..task import QuestionTheme1 as QT1
from ..task import QuestionYesNo1 as QYN1
from ..task import QuestionYesNoStrict1 as QYNS1
from ..typing import (
    Any,
    Callable,
    cast,
    ClassVar,
    Final,
    Iterator,
    Self,
    Set,
    TypeVar,
)

_logger: Final[logging.Logger] = logging.getLogger(__name__)


T = TypeVar('T')

with importlib.resources.path('dzai.census_br') as dir:  # pyright: ignore
    _DATA_DIR: Final[pathlib.Path] = dir / 'data'
    _DATA_DIR_GOLD: Final[pathlib.Path] = _DATA_DIR / 'gold'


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
    questions: Set[Question]

    #: Questions by label.
    questions_by_label: dict[str, Question]

    #: Questions by year.
    questions_by_year: dict[int, Set[Question]]

    #: All answers.
    answers: Set[Question.Answer]

    #: Answers by label.
    answers_by_label: dict[str, Question.Answer]

    #: Answers by year.
    answers_by_year: dict[int, Set[Question.Answer]]

    #: All variables.
    variables: Set[Variable]

    #: Variables by label.
    variables_by_label: dict[str, Variable]

    #: Variables by year.
    variables_by_year: dict[int, Set[Variable]]

    _re_split_label: ClassVar[re.Pattern] = re.compile(r'^(\d+)\.(.*)')

    def __init__(self) -> None:
        if self._instance_init_called:
            return              # nothing to do
        self.questions = set()
        self.questions_by_label = {}
        self.questions_by_year = collections.defaultdict(set)
        self.answers = set()
        self.answers_by_label = {}
        self.answers_by_year = collections.defaultdict(set)
        self.variables = set()
        self.variables_by_label = {}
        self.variables_by_year = collections.defaultdict(set)
        num_qs, num_as, num_vs = 0, 0, 0
        for obj in Itemization.of_markdown_dir(_DATA_DIR):
            if isinstance(obj, Question):
                self.questions.add(obj)  # type: ignore
                self.questions_by_label[obj.label] = obj
                num_qs += 1
                for answer in obj.answers:
                    self.answers.add(answer)
                    self.answers_by_label[
                        f'{obj.label}({answer.label})'] = answer
                    num_as += 1
            elif isinstance(obj, Variable):
                self.variables.add(obj)  # type: ignore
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
                self.questions_by_year[year].add(obj)  # type: ignore
                for answer in obj.answers:
                    self.answers_by_year[year].add(answer)  # type: ignore
            elif isinstance(obj, Variable):
                self.variables_by_year[year].add(obj)  # type: ignore
            else:
                raise RuntimeError('should not get here')
        _logger.debug(
            'loaded %d questions, %d answers, %d variables from %s',
            num_qs, num_as, num_vs, _DATA_DIR)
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

    def A(self, label: str) -> Question.Answer:
        """The answer with the given label."""
        return self.answers_by_label[label]

    def As(self, *labels: str) -> Iterator[Question.Answer]:
        """The answers with the given labels."""
        return map(self.A, labels)

    @functools.cached_property
    def Q1970(self) -> Set[Question]:
        """The 1970 questions."""
        return set(self.questions_by_year[1970])

    @functools.cached_property
    def Q1980(self) -> Set[Question]:
        """The 1980 questions."""
        return set(self.questions_by_year[1980])

    @functools.cached_property
    def Q1991(self) -> Set[Question]:
        """The 1991 questions."""
        return set(self.questions_by_year[1991])

    @functools.cached_property
    def Q2000(self) -> Set[Question]:
        """The 2000 questions."""
        return set(self.questions_by_year[2000])

    @functools.cached_property
    def Q2010(self) -> Set[Question]:
        """The 2010 questions."""
        return set(self.questions_by_year[2010])

    @functools.cached_property
    def Q2022(self) -> Set[Question]:
        """The 2022 questions."""
        return set(self.questions_by_year[2022])

    def V(self, label: str) -> Variable:
        """The variable with the given label."""
        return self.variables_by_label[label]

    def Vs(self, *labels: str) -> Iterator[Variable]:
        """The variables with the given labels."""
        return map(self.V, labels)

    @functools.cached_property
    def V1970(self) -> Set[Variable]:
        """The 1970 variables."""
        return set(self.variables_by_year[1970])

    @functools.cached_property
    def V1980(self) -> Set[Variable]:
        """The 1980 variables."""
        return set(self.variables_by_year[1980])

    @functools.cached_property
    def V1991(self) -> Set[Variable]:
        """The 1991 variables."""
        return set(self.variables_by_year[1991])

    @functools.cached_property
    def V2000(self) -> Set[Variable]:
        """The 2000 variables."""
        return set(self.variables_by_year[2000])

    @functools.cached_property
    def V2010(self) -> Set[Variable]:
        """The 2010 variables."""
        return set(self.variables_by_year[2010])

    @functools.cached_property
    def V2022(self) -> Set[Variable]:
        """The 2022 variables."""
        return set(self.variables_by_year[2022])

    class APM1_GroundTruth(
            APM1.GroundTruth,
            register=[{
                'task': APM1,
                'name': 'census-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-answer-pair-match1.csv'}]):

        @classmethod
        def of_csv_file(
                cls,
                path: pathlib.Path | str,
                **kwargs: Any
        ) -> Self:
            fallback_label = kwargs.pop('fallback_label', None)
            gt = super().of_csv_file(path, **kwargs)
            if not fallback_label:
                return gt
            else:
                def it() -> Iterator[tuple[Question.Answer, Question.Answer]]:
                    census = CensusBR()
                    for A, B in itertools.combinations([
                        census.answers_by_year[y]
                            for y in census.answers_by_year.keys()], 2):
                        yield from itertools.product(A, B)
                return type(gt)(map(
                    lambda t: (t, fallback_label), it())).extend(gt.pairs())

        @classmethod
        def of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> APM1.TGroundTruthPair[  # pyright: ignore
                tuple[Question.Answer, Question.Answer]]:
            census = CensusBR()
            return (census.A(row[0]), census.A(row[1])), APM1.Label(row[2])

    class QPM1_GroundTruth(
            QPM1.GroundTruth,
            register=[{
                'task': QPM1,
                'name': 'census-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-question-pair-match1.csv'}]):

        @classmethod
        def of_csv_file(
                cls,
                path: pathlib.Path | str,
                **kwargs: Any
        ) -> Self:
            fallback_label = kwargs.pop('fallback_label', None)
            gt = super().of_csv_file(path, **kwargs)
            if not fallback_label:
                return gt
            else:
                def it() -> Iterator[tuple[Question, Question]]:
                    census = CensusBR()
                    for A, B in itertools.combinations([
                        census.questions_by_year[y]
                            for y in census.questions_by_year.keys()], 2):
                        yield from itertools.product(A, B)
                return type(gt)(map(
                    lambda t: (t, fallback_label), it())).extend(gt.pairs())

        @classmethod
        def of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> QPM1.TGroundTruthPair[  # pyright: ignore
                tuple[Question, Question]]:
            census = CensusBR()
            return (census.Q(row[0]), census.Q(row[1])), row[2]

    class QT1_GroundTruth(
            QT1.GroundTruth,
            register=[
                {'task': QT1,
                 'name': 'census-br:common-sense',
                 'path': _DATA_DIR_GOLD
                 / 'common-sense-question-theme1.csv'},
                {'task': QT1,
                 'name': 'census-br:common-sense-more-themes',
                 'path': _DATA_DIR_GOLD
                 / 'common-sense-question-theme1-more-themes.csv'}]):

        @classmethod
        def of_csv_file(
                cls,
                path: pathlib.Path | str,
                **kwargs: Any
        ) -> Self:
            fallback_label = kwargs.pop('fallback_label', None)
            gt = super().of_csv_file(path, **kwargs)
            if not fallback_label:
                return gt
            else:
                return type(gt)(map(
                    lambda t: (t, fallback_label),
                    CensusBR().questions)).extend(gt.pairs())

        @classmethod
        def of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> QT1.TGroundTruthPair[Question]:  # pyright: ignore
            return CensusBR().Q(row[0]), row[1]

    class QYN1_GroundTruth(
            QYN1.GroundTruth,
            register=[{
                'task': QYN1,
                'name': 'census-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-question-yes-no1.csv'}]):

        @classmethod
        def of_csv_file(
                cls,
                path: pathlib.Path | str,
                **kwargs: Any
        ) -> Self:
            fallback_label = kwargs.pop('fallback_label', None)
            gt = super().of_csv_file(path, **kwargs)
            if not fallback_label:
                return gt
            else:
                return type(gt)(map(
                    lambda t: (t, fallback_label),
                    CensusBR().questions)).extend(gt.pairs())

        @classmethod
        def of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> QYN1.TGroundTruthPair[Question]:  # pyright: ignore
            return CensusBR().Q(row[0]), row[1]

    class QYNS1_GroundTruth(
            QYNS1.GroundTruth,
            register=[{
                'task': QYNS1,
                'name': 'census-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-question-yes-no1-strict.csv'}]):

        @classmethod
        def of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> QYNS1.TGroundTruthPair[Question]:  # pyright: ignore
            return CensusBR().Q(row[0]), row[1]
