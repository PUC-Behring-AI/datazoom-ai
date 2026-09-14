# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import importlib.resources
import itertools
import logging
import pathlib

from .._model import Collection, Variable
from .._task import (
    AnswerMatch1,
    QuestionMatch1,
    QuestionTheme1,
)
from .._typing import (
    Any,
    Callable,
    ClassVar,
    Final,
    Iterator,
    Self,
    Sequence,
    TypeVar,
    override,
)
from ..census_br._census_br import AnswerMatch1GroundTruth, _CensusBR

T = TypeVar('T')

_logger: Final[logging.Logger] = logging.getLogger(__name__)


with importlib.resources.path('dzai.pnad_br', '') as dir:
    _DATA_DIR: Final[pathlib.Path] = dir / 'data'
    _GOLD_DIR: Final[pathlib.Path] = _DATA_DIR / 'gold'


@dataclasses.dataclass(frozen=True)
class _PNAD_BR(_CensusBR):
    """The PNAD BR dataset."""

    _DATA_DIR: ClassVar[pathlib.Path] = _DATA_DIR
    _GOLD_DIR: ClassVar[pathlib.Path] = _GOLD_DIR

    @property
    def V1976(self) -> Collection[Variable]:
        """The 1976 variables."""
        return self.by_year[1976].variables


class ValueMatch1GroundTruth(
        AnswerMatch1GroundTruth,
        register=[
            {'task': AnswerMatch1,
             'name': 'pnad-br:common-sense-vars',
             'path': _GOLD_DIR / 'common-sense-value-match1.csv'}]):

    @classmethod
    @override
    def _csv_read_input(
            cls,
            t: Sequence[str]
    ) -> Iterator[tuple[Variable.Value, Variable.Value]]:
        Q, As = _PNAD_BR.instance().V, _PNAD_BR.instance().Ws
        left, right, *_ = t
        m = cls._csv_read_input_wildcard.match(left)
        if m:
            it_left = iter(Q(m.group(1)))
        else:
            it_left = As(left)
        m = cls._csv_read_input_wildcard.match(right)
        if m:
            it_right = iter(Q(m.group(1)))
        else:
            it_right = As(right)
        yield from itertools.product(it_left, it_right)

    @override
    def _patch(self, **kwargs: Any) -> Self:
        g = self.to_graph().transitive_closure()
        self.extend(((u, v), AnswerMatch1.YES) for u, v in g.edges)

        def it() -> Iterator[tuple[Variable.Value, Variable.Value]]:
            gt = QuestionMatch1.load_ground_truth(
                'pnad-br:common-sense-vars')
            for pair, label in sorted(gt.items()):
                left, right = sorted(pair)
                assert left != right, pair
                assert label == QuestionMatch1.YES
                yield from itertools.product(left, right)
                yield from itertools.product(right, left)
        self.extend((t, AnswerMatch1.NO) for t in it())
        ###
        # IMPORTANT: Do not match questions of a same year.
        ###
        pairs = list(self)
        for (l, r) in pairs:
            if l.parent == r.parent:
                del self._map[(l, r)]
        return self


class ValueMatch1FullGroundTruth(
        ValueMatch1GroundTruth,
        register=[
            {'task': AnswerMatch1,
             'name': 'pnad-br:common-sense-vars-full',
             'path': _GOLD_DIR / 'common-sense-value-match1.csv'}]):

    @override
    def _patch(self, **kwargs: Any) -> Self:
        import random

        super()._patch(**kwargs)
        ###
        # FIXME: We're limit the product to 10000 pairs.
        ###
        for left, right in random.sample(list(Collection.combined_product(
                x.variables
                for x in [_PNAD_BR.instance().by_year[1985],
                          _PNAD_BR.instance().by_year[1993],
                          _PNAD_BR.instance().by_year[2009]])), 10000):
            for u, v in itertools.product(left, right):
                if (u, v) not in self:
                    self._map[(u, v)] = AnswerMatch1.NO
                if (v, u) not in self:
                    self._map[(v, u)] = AnswerMatch1.NO
        return self


class VariableMatch1GroundTruth(
        QuestionMatch1.GroundTruth,
        register=[
            {'task': QuestionMatch1,
             'name': 'pnad-br:common-sense-vars',
             'path': _GOLD_DIR
             / 'common-sense-variable-match1.csv'}]):

    @classmethod
    @override
    def _csv_read_input(
            cls,
            t: Sequence[str]
    ) -> Iterator[frozenset[Variable]]:
        yield frozenset(_PNAD_BR.instance().Vs(*t))

    @override
    def _patch(self, **kwargs: Any) -> Self:
        ###
        # IMPORTANT: We must compute the transitive closure over the
        # undirected graph.
        ###
        import networkx
        g = networkx.transitive_closure(self.to_graph().to_nx_graph())
        self.extend(
            (frozenset((u, v)), QuestionMatch1.YES)
            for u, v in g.edges)

        def it() -> Iterator[tuple[Variable, Variable]]:
            gt = QuestionTheme1.load_ground_truth('pnad-br:common-sense-vars')
            for left, right in itertools.product(gt.keys(), gt.keys()):
                if left.metadata['year'] != right.metadata['year']:
                    yield left, right  # type: ignore
        return self.extend(
            (frozenset((a, b)), QuestionMatch1.NO) for a, b in it())


class VariableTheme1GroundTruth(
        QuestionTheme1.GroundTruth,
        register=[
            {'task': QuestionTheme1,
             'name': 'pnad-br:common-sense-vars',
             'path': _GOLD_DIR
             / 'common-sense-variable-theme1-2themes.csv'}]):

    @classmethod
    @override
    def _csv_read_input(cls, t: Sequence[str]) -> Iterator[Variable]:
        yield _PNAD_BR.instance().V(t[0])

    @classmethod
    @override
    def _csv_read_label(
            cls,
            t: Sequence[str]
    ) -> Iterator[QuestionTheme1.Label]:
        yield QuestionTheme1.as_label(t[0])


#: Alias for the singleton constructor.
PNAD_BR: Final[Callable[[], _PNAD_BR]] = _PNAD_BR.instance
