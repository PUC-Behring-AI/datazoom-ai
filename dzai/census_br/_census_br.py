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

from .._model import Collection, Question, Variable
from .._model.collection import TQuestion
from .._task import (
    AnswerMatch1,
    QuestionMatch1,
    QuestionTheme1,
    QuestionYesNo1,
)
from .._typing import (
    Any,
    Callable,
    Final,
    Iterator,
    Mapping,
    Self,
    override,
)

_logger: Final[logging.Logger] = logging.getLogger(__name__)


with importlib.resources.path('dzai.census_br', '') as dir:
    _DATA_DIR: Final[pathlib.Path] = dir / 'data'
    _GOLD_DIR: Final[pathlib.Path] = _DATA_DIR / 'gold'


@dataclasses.dataclass(frozen=True)
class _CensusBR(Collection[TQuestion]):
    """The Census BR dataset."""

    @classmethod
    @functools.lru_cache(maxsize=1)
    def instance(cls) -> Self:
        """Gets the singleton instance of collection."""
        return cls()

    #: Children index by year.
    children_by_year: Mapping[int, Collection[TQuestion]] =\
        dataclasses.field(compare=False, init=False, repr=False)

    #: Whether to load the built-in Census BR data.
    load_builtin_data: bool =\
        dataclasses.field(compare=False, default=True,
                          init=True, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        if not self._called_from_post_init and self.load_builtin_data:
            self.metadata['builtin-data-path'] = _DATA_DIR
            object.__setattr__(self, 'children', itertools.chain(
                self.children, Question.of_markdown(
                    path=_DATA_DIR, exclusive=False)))
        super().__post_init__()
        by_year = collections.defaultdict(list)
        for x in map(self._parse_and_attach_year, self.children):
            by_year[x.metadata['year']].append(x)
        object.__setattr__(
            self, 'children_by_year',
            {k: Collection(v) for k, v in by_year.items()})
        if not self._called_from_post_init:
            _logger.debug(
                'loaded %d questions, %d variables from %s',
                len(self.questions),
                len(self.variables),
                self.metadata['builtin-data-path'])

    def _parse_and_attach_year(
            self,
            x: TQuestion,
            _re: re.Pattern[str] = re.compile(r'^(\d+)\.(.*)')
    ) -> TQuestion:
        m = _re.match(x.label)
        if m is not None:
            year, short_label = m.groups()
            x.metadata['year'] = int(year)
            x.metadata['short-label'] = short_label
        return x

    @property
    def by_year(self) -> Mapping[int, Collection[TQuestion]]:
        """Alias for `children_by_year`."""
        return self.children_by_year

    @property
    def Q1970(self) -> Collection[Question]:
        """The 1970 questions."""
        return self.by_year[1970].questions

    @property
    def Q1980(self) -> Collection[Question]:
        """The 1980 questions."""
        return self.by_year[1980].questions

    @property
    def Q1991(self) -> Collection[Question]:
        """The 1991 questions."""
        return self.by_year[1991].questions

    @property
    def Q2000(self) -> Collection[Question]:
        """The 2000 questions."""
        return self.by_year[2000].questions

    @property
    def Q2010(self) -> Collection[Question]:
        """The 2010 questions."""
        return self.by_year[2010].questions

    @property
    def Q2022(self) -> Collection[Question]:
        """The 2022 questions."""
        return self.by_year[2022].questions

    @property
    def V1970(self) -> Collection[Variable]:
        """The 1970 variables."""
        return self.by_year[1970].variables

    @property
    def V1980(self) -> Collection[Variable]:
        """The 1980 variables."""
        return self.by_year[1980].variables

    @property
    def V1991(self) -> Collection[Variable]:
        """The 1991 variables."""
        return self.by_year[1991].variables

    @property
    def V2000(self) -> Collection[Variable]:
        """The 2000 variables."""
        return self.by_year[2000].variables

    @property
    def V2010(self) -> Collection[Variable]:
        """The 2010 variables."""
        return self.by_year[2010].variables

    @property
    def V2022(self) -> Collection[Variable]:
        """The 2022 variables."""
        return self.by_year[2022].variables

    class AnswerMatch1GroundTruth(
            AnswerMatch1.GroundTruth,
            register=[
                {'task': AnswerMatch1,
                 'name': 'census-br:common-sense',
                 'path': _GOLD_DIR / 'common-sense-answer-match1.csv'}]):

        @classmethod
        @override
        def _parse(
                cls,
                t: list[str]
        ) -> Iterator[tuple[tuple[Question.Answer, Question.Answer],
                            AnswerMatch1.Label]]:
            As = _CensusBR.instance().As
            try:
                left_label, right_label, spec, *_ = t
                left, right = As(left_label, right_label)
                if spec == '<-':
                    yield (right, left), AnswerMatch1.YES
                elif spec == '->':
                    yield (left, right), AnswerMatch1.YES
                elif spec == '=':
                    yield (left, right), AnswerMatch1.YES
                    yield (right, left), AnswerMatch1.YES
                else:
                    raise ValueError(f'bad entailment specification: {spec}')
            except KeyError as err:
                raise ValueError(f'no such answer: {err}') from err

        @classmethod
        @override
        def _patch(cls, gt: Self, **kwargs: Any) -> Self:
            if kwargs.get('complement', True):
                it = Collection.combined_answer_product(
                    _CensusBR.instance().by_year.values(), include_swap=True)
                return type(gt)(itertools.chain(
                    (((a, b), AnswerMatch1.NO)
                     for a, b in it if (a, b) not in gt),
                    gt.items()))
            else:
                return gt

    class QuestionMatch1GroundTruth(
            QuestionMatch1.GroundTruth,
            register=[{
                'task': QuestionMatch1,
                'name': 'census-br:common-sense',
                'path': _GOLD_DIR / 'common-sense-question-match1.csv'}]):

        @classmethod
        @override
        def _parse(
                cls,
                t: list[str]
        ) -> Iterator[tuple[frozenset[Question], QuestionMatch1.Label]]:
            Q = _CensusBR.instance().Q
            try:
                yield (frozenset((Q(t[0]), Q(t[1]))),
                       QuestionMatch1.check_label(t[2]))
            except KeyError as err:
                raise ValueError(f'no such question: {err}') from err

        @classmethod
        @override
        def _patch(cls, gt: Self, **kwargs: Any) -> Self:
            if kwargs.get('complement', True):
                it = Collection.combined_product(
                    _CensusBR.instance().by_year.values())
                return type(gt)(itertools.chain(
                    ((frozenset((a, b)), QuestionMatch1.NO)
                     for a, b in it), gt.items()))
            else:
                return gt

    class QuestionTheme1GroundTruth(
            QuestionTheme1.GroundTruth,
            register=[
                {'task': QuestionTheme1,
                 'name': 'census-br:common-sense',
                 'path': _GOLD_DIR
                 / 'common-sense-question-theme1-2themes.csv'},
                {'task': QuestionTheme1,
                 'name': 'census-br:common-sense-17themes',
                 'path': _GOLD_DIR
                 / 'common-sense-question-theme1-17themes.csv'}]):

        @classmethod
        @override
        def _parse(
                cls, t: list[str]
        ) -> Iterator[tuple[Question, QuestionTheme1.Label]]:
            try:
                Q = _CensusBR.instance().Q
                yield Q(t[0]), QuestionTheme1.as_label(t[1])
            except KeyError as err:
                raise ValueError(f'no such question: {err}') from err

    class QuestionYesNo1GroundTruth(
            QuestionYesNo1.GroundTruth,
            register=[
                {'task': QuestionYesNo1,
                 'name': 'census-br:common-sense',
                 'path': _GOLD_DIR / 'common-sense-question-yes-no1.csv'}]):

        @classmethod
        @override
        def _parse(
                cls,
                t: list[str]
        ) -> Iterator[tuple[Question, QuestionYesNo1.Label]]:
            try:
                Q = _CensusBR.instance().Q
                yield Q(t[0]), QuestionYesNo1.check_label(t[1])
            except KeyError as err:
                raise ValueError(f'no such question: {err}') from err

        @classmethod
        @override
        def _patch(cls, gt: Self, **kwargs: Any) -> Self:
            if kwargs.get('complement', True):
                return type(gt)(itertools.chain(
                    ((q, 'no') for q in _CensusBR.instance().questions),
                    gt.items()))
            else:
                return gt


#: Alias for the singleton constructor.
CensusBR: Final[Callable[[], _CensusBR]] = _CensusBR.instance
