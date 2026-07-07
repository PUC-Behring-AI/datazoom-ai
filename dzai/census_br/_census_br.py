# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import dataclasses
import functools
import importlib.resources
import itertools
import logging
import pathlib
import re

import pandas

from .._model import Itemization, Question, Variable
from .._task import (
    AnswerPairMatch1,
    QuestionPairMatch1,
    QuestionTheme1,
    QuestionYesNo1,
    QuestionYesNoStrict1,
)
from .._typing import (
    Any,
    ClassVar,
    Final,
    Iterator,
    Self,
    Set,
    TypeVar,
    cast,
)

_logger: Final[logging.Logger] = logging.getLogger(__name__)


T = TypeVar('T')

with importlib.resources.path('dzai.census_br', '') as dir:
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
    questions: Set[Question] =\
        dataclasses.field(
            default_factory=lambda: cast(Set[Question], set()))

    #: Questions by label.
    questions_by_label: dict[str, Question] =\
        dataclasses.field(
            default_factory=lambda: cast(dict[str, Question], {}))

    #: Questions by year.
    questions_by_year: dict[int, Set[Question]] =\
        dataclasses.field(
            default_factory=lambda: cast(dict[int, Set[Question]], {}))

    #: All answers.
    answers: Set[Question.Answer] =\
        dataclasses.field(
            default_factory=lambda: cast(Set[Question.Answer], set()))

    #: Answers by label.
    answers_by_label: dict[str, Question.Answer] =\
        dataclasses.field(
            default_factory=lambda: cast(dict[str, Question.Answer], {}))

    #: Answers by year.
    answers_by_year: dict[int, Set[Question.Answer]] =\
        dataclasses.field(
            default_factory=lambda: cast(
                dict[int, Set[Question.Answer]], {}))

    #: All variables.
    variables: Set[Variable] =\
        dataclasses.field(
            default_factory=lambda: cast(Set[Variable], set()))

    #: Variables by label.
    variables_by_label: dict[str, Variable] =\
        dataclasses.field(
            default_factory=lambda: cast(dict[str, Variable], {}))

    #: Variables by year.
    variables_by_year: dict[int, Set[Variable]] =\
        dataclasses.field(
            default_factory=lambda: cast(dict[int, Set[Variable]], {}))

    _re_split_label: ClassVar[re.Pattern[str]] =\
        re.compile(r'^(\d+)\.(.*)')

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
                self.questions.add(obj)
                self.questions_by_label[obj.label] = obj
                num_qs += 1
                for answer in obj.answers:
                    self.answers.add(answer)
                    self.answers_by_label[
                        f'{obj.label}({answer.label})'] = answer
                    num_as += 1
            elif isinstance(obj, Variable):
                self.variables.add(obj)
                self.variables_by_label[obj.label] = obj
                num_vs += 1
            else:
                _logger.warning(
                    'unexpected itemization type: %s', type(obj))
                continue
            m = self._re_split_label.match(obj.label)
            if m is None:
                _logger.warning('cannot determine year of %s', obj)
                continue
            year = int(m.group(1))
            obj.metadata['year'] = int(year)
            if isinstance(obj, Question):
                self.questions_by_year[year].add(obj)  # type: ignore
                for answer in obj.answers:
                    self.answers_by_year[year].add(answer)  # type: ignore
            elif isinstance(obj, Variable):                 # pyright: ignore
                self.variables_by_year[year].add(obj)  # type: ignore
            else:
                raise TypeError('should not get here')
        _logger.debug(
            'loaded %d questions, %d answers, %d variables from %s',
            num_qs, num_as, num_vs, _DATA_DIR)
        type(self)._instance_init_called = True

    def __str__(self) -> str:
        def f(x: float) -> str:
            return f'{x:.1f}'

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
                    'answers/question': num_as / num_qs,
                    'variables': num_vs,
                    'values': num_ws,
                    'values/variable': (num_ws / num_vs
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

    def Q(self, label: str) -> Question:  # noqa: N802
        """The question with the given label."""
        return self.questions_by_label[label]

    def Qs(self, *labels: str) -> Iterator[Question]:  # noqa: N802
        """The questions with the given labels."""
        return map(self.Q, labels)

    def A(self, label: str) -> Question.Answer:  # noqa: N802
        """The answer with the given label."""
        return self.answers_by_label[label]

    def As(self, *labels: str) -> Iterator[Question.Answer]:  # noqa: N802
        """The answers with the given labels."""
        return map(self.A, labels)

    @functools.cached_property
    def Q1970(self) -> Set[Question]:  # noqa: N802
        """The 1970 questions."""
        return set(self.questions_by_year[1970])

    @functools.cached_property
    def Q1980(self) -> Set[Question]:  # noqa: N802
        """The 1980 questions."""
        return set(self.questions_by_year[1980])

    @functools.cached_property
    def Q1991(self) -> Set[Question]:  # noqa: N802
        """The 1991 questions."""
        return set(self.questions_by_year[1991])

    @functools.cached_property
    def Q2000(self) -> Set[Question]:  # noqa: N802
        """The 2000 questions."""
        return set(self.questions_by_year[2000])

    @functools.cached_property
    def Q2010(self) -> Set[Question]:  # noqa: N802
        """The 2010 questions."""
        return set(self.questions_by_year[2010])

    @functools.cached_property
    def Q2022(self) -> Set[Question]:  # noqa: N802
        """The 2022 questions."""
        return set(self.questions_by_year[2022])

    def V(self, label: str) -> Variable:  # noqa: N802
        """The variable with the given label."""
        return self.variables_by_label[label]

    def Vs(self, *labels: str) -> Iterator[Variable]:  # noqa: N802
        """The variables with the given labels."""
        return map(self.V, labels)

    @functools.cached_property
    def V1970(self) -> Set[Variable]:  # noqa: N802
        """The 1970 variables."""
        return set(self.variables_by_year[1970])

    @functools.cached_property
    def V1980(self) -> Set[Variable]:  # noqa: N802
        """The 1980 variables."""
        return set(self.variables_by_year[1980])

    @functools.cached_property
    def V1991(self) -> Set[Variable]:  # noqa: N802
        """The 1991 variables."""
        return set(self.variables_by_year[1991])

    @functools.cached_property
    def V2000(self) -> Set[Variable]:  # noqa: N802
        """The 2000 variables."""
        return set(self.variables_by_year[2000])

    @functools.cached_property
    def V2010(self) -> Set[Variable]:  # noqa: N802
        """The 2010 variables."""
        return set(self.variables_by_year[2010])

    @functools.cached_property
    def V2022(self) -> Set[Variable]:  # noqa: N802
        """The 2022 variables."""
        return set(self.variables_by_year[2022])

    class AnswerPairMatch1GroundTruth(
            AnswerPairMatch1.GroundTruth,
            register=[{
                'task': AnswerPairMatch1,
                'name': 'census-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-answer-pair-match1.csv'}]):

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            def it() -> Iterator[tuple[Question.Answer, Question.Answer]]:
                census = CensusBR()
                for a, b in itertools.combinations([
                    census.answers_by_year[y]
                    for y in census.answers_by_year], 2):
                    yield from itertools.product(a, b)
            return type(ground_truth)(
                (t, fallback_label) for t in it()).extend(
                    ground_truth.pairs())

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> AnswerPairMatch1.TGroundTruthPair[  # pyright: ignore
                tuple[Question.Answer, Question.Answer]]:
            census = CensusBR()
            return ((census.A(row[0]), census.A(row[1])),
                    AnswerPairMatch1.Label(row[2]))

    class QuestionPairMatch1GroundTruth(
            QuestionPairMatch1.GroundTruth,
            register=[{
                'task': QuestionPairMatch1,
                'name': 'census-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-question-pair-match1.csv'}]):

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            def it() -> Iterator[tuple[Question, Question]]:
                census = CensusBR()
                for a, b in itertools.combinations([
                    census.questions_by_year[y]
                    for y in census.questions_by_year], 2):
                    yield from itertools.product(a, b)
            return type(ground_truth)(
                (t, fallback_label) for t in it()).extend(
                    ground_truth.pairs())

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> QuestionPairMatch1.TGroundTruthPair[  # pyright: ignore
                tuple[Question, Question]]:
            census = CensusBR()
            return (census.Q(row[0]), census.Q(row[1])), row[2]

    class QuestionTheme1GroundTruth(
            QuestionTheme1.GroundTruth,
            register=[
                {'task': QuestionTheme1,
                 'name': 'census-br:common-sense',
                 'path': _DATA_DIR_GOLD
                 / 'common-sense-question-theme1.csv'},
                {'task': QuestionTheme1,
                 'name': 'census-br:common-sense-more-themes',
                 'path': _DATA_DIR_GOLD
                 / 'common-sense-question-theme1-more-themes.csv'}]):

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> QuestionTheme1.TGroundTruthPair[Question]:  # pyright: ignore
            return CensusBR().Q(row[0]), row[1]

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            return type(ground_truth)(
                (t, fallback_label) for t in CensusBR().questions).extend(
                    ground_truth.pairs())

    class QuestionYesNo1GroundTruth(
            QuestionYesNo1.GroundTruth,
            register=[{
                'task': QuestionYesNo1,
                'name': 'census-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-question-yes-no1.csv'}]):

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> QuestionYesNo1.TGroundTruthPair[Question]:  # pyright: ignore
            return CensusBR().Q(row[0]), row[1]

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            return type(ground_truth)(
                (t, fallback_label) for t in CensusBR().questions).extend(
                    ground_truth.pairs())

    class QuestionYesNoStrict1GroundTruth(
            QuestionYesNo1GroundTruth,
            register=[{
                'task': QuestionYesNoStrict1,
                'name': 'census-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-question-yes-no1-strict.csv'}]):

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> QuestionYesNoStrict1.TGroundTruthPair[Question]:  # pyright: ignore
            return CensusBR().Q(row[0]), row[1]

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            return type(ground_truth)(
                (t, fallback_label) for t in CensusBR().questions).extend(
                    ground_truth.pairs())
