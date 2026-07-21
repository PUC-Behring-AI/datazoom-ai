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
    AnswerMatch1,
    QuestionMatch1,
    QuestionTheme1,
    QuestionYesNo1,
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
    override,
)

_logger: Final[logging.Logger] = logging.getLogger(__name__)


T = TypeVar('T')

with importlib.resources.path('dzai.census_br', '') as dir:
    _DATA_DIR: Final[pathlib.Path] = dir / 'data'
    _GOLD_DIR: Final[pathlib.Path] = _DATA_DIR / 'gold'


@dataclasses.dataclass(kw_only=True)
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
            if isinstance(obj, Variable):
                self.variables.add(obj)
                self.variables_by_label[obj.label] = obj
                num_vs += 1
            elif isinstance(obj, Question):
                self.questions.add(obj)
                self.questions_by_label[obj.label] = obj
                num_qs += 1
                for answer in obj.answers:
                    self.answers.add(answer)
                    self.answers_by_label[answer.full_label] = answer
                    num_as += 1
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
            if isinstance(obj, Variable):
                self.variables_by_year[year].add(obj)  # type: ignore
            else:
                self.questions_by_year[year].add(obj)  # type: ignore
                for answer in obj.answers:
                    self.answers_by_year[year].add(answer)  # type: ignore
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

    class AnswerMatch1GroundTruth(
            AnswerMatch1.GroundTruth,
            register=[
                {'task': AnswerMatch1,
                 'name': 'census-br:common-sense',
                 'path': _GOLD_DIR / 'common-sense-answer-match1.tsv'}]):

        @classmethod
        @override
        def _parse(
                cls,
                t: list[str]
        ) -> tuple[tuple[Question.Answer, Question.Answer],
                   AnswerMatch1.Label]:
            A = CensusBR().A
            return (A(t[0]), A(t[1])), AnswerMatch1.as_label(t[2])

        @classmethod
        @override
        def _patch(cls, gt: Self, **kwargs: Any) -> Self:
            gt = gt.extend(
                ((b, a), l) for (a, b), l in gt.items() if a.text == b.text)
            if kwargs.get('complement', True):
                from .._task import AnswerMatch
                it = AnswerMatch._iterate_answer_pairs(
                    AnswerMatch._iterate_question_pairs(
                        CensusBR().questions_by_year.values()))
                return gt.extend(
                    ((a, b), 'no') for a, b in it if (a, b) not in gt)
            else:
                return gt

    class QuestionMatch1GroundTruth(
            QuestionMatch1.GroundTruth,
            register=[{
                'task': QuestionMatch1,
                'name': 'census-br:common-sense',
                'path': _GOLD_DIR / 'common-sense-question-match1.tsv'}]):

        @classmethod
        @override
        def _parse(
                cls,
                t: list[str]
        ) -> tuple[tuple[Question, Question], QuestionMatch1.Label]:
            Q = CensusBR().Q
            return (Q(t[0]), Q(t[1])), QuestionMatch1.as_label(t[2])

        @classmethod
        @override
        def _patch(cls, gt: Self, **kwargs: Any) -> Self:
            gt = gt.extend(
                ((b, a), l) for (a, b), l in gt.items() if a.text == b.text)
            if kwargs.get('complement', True):
                from .._task import QuestionMatch
                it = QuestionMatch._iterate_question_pairs(
                    CensusBR().questions_by_year.values())
                return type(gt)(itertools.chain(
                    (((a, b), 'no') for a, b in it), gt.items()))
            else:
                return gt

    class QuestionTheme1GroundTruth(
            QuestionTheme1.GroundTruth,
            register=[
                {'task': QuestionTheme1,
                 'name': 'census-br:common-sense',
                 'path': _GOLD_DIR
                 / 'common-sense-question-theme1-2themes.tsv'},
                {'task': QuestionTheme1,
                 'name': 'census-br:common-sense-17themes',
                 'path': _GOLD_DIR
                 / 'common-sense-question-theme1-17themes.tsv'}]):

        @classmethod
        @override
        def _parse(cls, t: list[str]) -> tuple[Question, QuestionTheme1.Label]:
            return CensusBR().Q(t[0]), QuestionTheme1.as_label(t[1])

    class QuestionYesNo1GroundTruth(
            QuestionYesNo1.GroundTruth,
            register=[
                {'task': QuestionYesNo1,
                 'name': 'census-br:common-sense',
                 'path': _GOLD_DIR / 'common-sense-question-yes-no1.tsv'}]):

        @classmethod
        @override
        def _parse(cls, t: list[str]) -> tuple[Question, QuestionYesNo1.Label]:
            return CensusBR().Q(t[0]), QuestionYesNo1.as_label(t[1])

        @classmethod
        @override
        def _patch(cls, gt: Self, **kwargs: Any) -> Self:
            if kwargs.get('complement', True):
                return type(gt)(itertools.chain(
                    ((q, 'no') for q in CensusBR().questions), gt.items()))
            else:
                return gt
