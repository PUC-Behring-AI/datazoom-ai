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
    Sequence,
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

        _csv_read_input_wildcard: re.Pattern[str] = re.compile(
            r'^([\w+\.]+)\(\*\)$')

        @classmethod
        @override
        def _csv_read_input(
                cls,
                t: Sequence[str]
        ) -> Iterator[tuple[Question.Answer, Question.Answer]]:
            Q, As = _CensusBR.instance().Q, _CensusBR.instance().As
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

            def it() -> Iterator[tuple[Question.Answer, Question.Answer]]:
                gt = QuestionMatch1.load_ground_truth(
                    'census-br:common-sense')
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

    class AnswerMatch1FullGroundTruth(
            AnswerMatch1GroundTruth,
            register=[
                {'task': AnswerMatch1,
                 'name': 'census-br:common-sense-full',
                 'path': _GOLD_DIR / 'common-sense-answer-match1.csv'}]):

        @override
        def _patch(self, **kwargs: Any) -> Self:
            super()._patch(**kwargs)
            for left, right in Collection.combined_product(
                    x.questions
                    for x in _CensusBR.instance().by_year.values()):
                for u, v in itertools.product(left, right):
                    if (u, v) not in self:
                        self._map[(u, v)] = AnswerMatch1.NO
                    if (v, u) not in self:
                        self._map[(v, u)] = AnswerMatch1.NO
            return self

    class ValueMatch1GroundTruth(
            AnswerMatch1GroundTruth,
            register=[
                {'task': AnswerMatch1,
                 'name': 'census-br:common-sense-vars'},
                {'task': AnswerMatch1,
                 'name': 'census-br:datazoom-vars',
                 'path': _GOLD_DIR / 'datazoom-value-match1.csv'}]):

        @classmethod
        @override
        def _csv_read_input(
                cls,
                t: Sequence[str]
        ) -> Iterator[tuple[Question.Answer, Question.Answer]]:
            left, right, *_ = _CensusBR.instance().Ws(*t)
            yield left, right

        @classmethod
        @override
        def _load(cls, entry: AnswerMatch1.GroundTruth.Entry) -> Self:
            gt = AnswerMatch1.load_ground_truth('census-br:common-sense')
            g = _CensusBR.instance().resolve_maps_to().maps_to.reverse()

            def it() -> Iterator[tuple[tuple[
                    Variable.Value, Variable.Value], AnswerMatch1.Label]]:
                for (left, right), label in gt.items():
                    for u, v in itertools.product(
                            g.get(left, ()), g.get(right, ())):
                        yield (u, v), label
            return cls(it())

        @override
        def _patch(self, **kwargs: Any) -> Self:
            super()._patch(**kwargs)
            g = _CensusBR.instance().resolve_maps_to().maps_to.reverse()
            for pair in list(self):
                left, right = pair
                assert left != right, pair
                if (isinstance(left, Variable.Value) and
                        isinstance(right, Variable.Value)):
                    continue    # nothing to do
                if (isinstance(left, Variable.Value) or
                        isinstance(right, Variable.Value)):
                    _logger.warning(
                        'bad pair: %s, %s',
                        left.full_label, right.full_label)
                    continue
                assert not isinstance(left, Variable.Value)
                assert not isinstance(right, Variable.Value)
                label = self[pair]
                del self._map[pair]
                for i, (u, v) in enumerate(itertools.product(
                        g.get(left, ()), g.get(right, ())), 1):
                    if (u, v) not in self._map:
                        self._map[(u, v)] = label
            return self

    class ValueMatch1FullGroundTruth(
            ValueMatch1GroundTruth,
            register=[
                {'task': AnswerMatch1,
                 'name': 'census-br:common-sense-vars-full'},
                {'task': AnswerMatch1,
                 'name': 'census-br:datazoom-vars',
                 'path': _GOLD_DIR / 'datazoom-value-match1.csv'}]):

        @override
        def _patch(self, **kwargs: Any) -> Self:
            super()._patch(**kwargs)
            for left, right in Collection.combined_product(
                    x.variables
                    for x in _CensusBR.instance().by_year.values()):
                for u, v in itertools.product(left, right):
                    if (u, v) not in self:
                        self._map[(u, v)] = AnswerMatch1.NO
                    if (v, u) not in self:
                        self._map[(v, u)] = AnswerMatch1.NO
            return self

    class QuestionMatch1GroundTruth(
            QuestionMatch1.GroundTruth,
            register=[{
                'task': QuestionMatch1,
                'name': 'census-br:common-sense',
                'path': _GOLD_DIR / 'common-sense-question-match1.csv'}]):

        @classmethod
        @override
        def _csv_read_input(
                cls, t: Sequence[str]
        ) -> Iterator[frozenset[Question]]:
            yield frozenset(_CensusBR.instance().Qs(*t))

        @classmethod
        @override
        def _csv_write_input(
                cls,
                input: frozenset[Question]
        ) -> Iterator[Sequence[str]]:
            assert len(input) >= 2, input
            left, right = sorted(input)
            yield left.full_label, right.full_label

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

            def it() -> Iterator[tuple[Question, Question]]:
                gt = QuestionTheme1.load_ground_truth(
                    'census-br:common-sense')
                for left, right in Collection.combined_product(
                        x.questions
                        for x in _CensusBR.instance().by_year.values()):
                    assert left in gt
                    assert right in gt
                    if gt[left] == gt[right]:
                        yield left, right
            return self.extend(
                (frozenset((a, b)), QuestionMatch1.NO) for a, b in it())

    class VariableMatch1GroundTruth(
            QuestionMatch1GroundTruth,
            register=[
                {'task': QuestionMatch1,
                 'name': 'census-br:common-sense-vars'},
                {'task': QuestionMatch1,
                 'name': 'census-br:datazoom-vars',
                 'path': _GOLD_DIR / 'datazoom-variable-match1.csv'}]):

        @classmethod
        @override
        def _csv_read_input(
                cls,
                t: Sequence[str]
        ) -> Iterator[frozenset[Question]]:
            yield frozenset(_CensusBR.instance().Vs(*t))

        @classmethod
        @override
        def _load(cls, entry: QuestionMatch1.GroundTruth.Entry) -> Self:
            gt = QuestionMatch1.load_ground_truth('census-br:common-sense')
            g = _CensusBR.instance().resolve_maps_to().maps_to.reverse()

            def it() -> Iterator[tuple[
                    tuple[Variable, Variable], QuestionMatch1.Label]]:
                for (left, right), label in gt.items():
                    for l, r in itertools.product(left, right):
                        for u, v in itertools.product(
                                g.get(l, ()), g.get(r, ())):
                            yield (u.parent, v.parent), label
            return cls(it())

        @override
        def _patch(self, **kwargs: Any) -> Self:
            super()._patch(**kwargs)
            g = _CensusBR.instance().resolve_maps_to().maps_to.reverse()
            for pair in list(self):
                left, right = sorted(pair)
                assert left != right, pair
                if isinstance(left, Variable) and isinstance(right, Variable):
                    continue    # nothing to do
                if isinstance(left, Variable) or isinstance(right, Variable):
                    _logger.warning(
                        'skipping mixed pair: (%s, %s)',
                        left.full_label, right.full_label)
                    continue
                assert not isinstance(left, Variable)
                assert not isinstance(right, Variable)
                label = self[pair]
                del self._map[pair]
                for l, r in itertools.product(left, right):
                    for u, v in itertools.product(
                            g.get(l, ()), g.get(r, ())):
                        k = frozenset((u.parent, v.parent))
                        if k not in self._map:
                            self._map[k] = label
            return self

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
        def _csv_read_input(cls, t: Sequence[str]) -> Iterator[Question]:
            yield _CensusBR.instance().Q(t[0])

        @classmethod
        @override
        def _csv_read_label(
                cls,
                t: Sequence[str]
        ) -> Iterator[QuestionTheme1.Label]:
            yield QuestionTheme1.as_label(t[0])

    class VariableTheme1GroundTruth(
            QuestionTheme1GroundTruth,
            register=[
                {'task': QuestionTheme1,
                 'name': 'census-br:common-sense-vars'}]):

        @classmethod
        @override
        def _csv_read_input(cls, t: Sequence[str]) -> Iterator[Question]:
            yield _CensusBR.instance().V(t[0])

        @classmethod
        @override
        def _load(cls, entry: QuestionTheme1.GroundTruth.Entry) -> Self:
            assert 'name' in entry, entry
            assert entry['name'].endswith('-vars'), entry['name']
            name = entry['name'][:-len('-vars')]
            gt = QuestionTheme1.load_ground_truth(name)
            g = _CensusBR.instance().resolve_maps_to().maps_to.reverse()

            def it() -> Iterator[tuple[Variable, QuestionTheme1.Label]]:
                for q, label in gt.items():
                    for a in q:
                        for v in g.get(a, ()):
                            yield v.parent, label
            return cls(it())

    class QuestionYesNo1GroundTruth(
            QuestionYesNo1.GroundTruth,
            register=[
                {'task': QuestionYesNo1,
                 'name': 'census-br:common-sense',
                 'path': _GOLD_DIR / 'common-sense-question-yes-no1.csv'}]):

        @classmethod
        @override
        def _csv_read_input(cls, t: Sequence[str]) -> Iterator[Question]:
            yield _CensusBR.instance().Q(t[0])

        @override
        def _patch(self, **kwargs: Any) -> Self:
            return self.extend(
                (q, 'no') for q in _CensusBR.instance().questions)

    class VariableYesNo1GroundTruth(
            QuestionYesNo1GroundTruth,
            register=[
                {'task': QuestionYesNo1,
                 'name': 'census-br:common-sense-vars'}]):

        @classmethod
        @override
        def _csv_read_input(cls, t: Sequence[str]) -> Iterator[Question]:
            yield _CensusBR.instance().V(t[0])

        @classmethod
        @override
        def _load(cls, entry: QuestionYesNo1.GroundTruth.Entry) -> Self:
            gt = QuestionYesNo1.load_ground_truth('census-br:common-sense')
            g = _CensusBR.instance().resolve_maps_to().maps_to.reverse()

            def it() -> Iterator[tuple[Variable, QuestionYesNo1.Label]]:
                for q, label in gt.items():
                    for a in q:
                        for v in g.get(a, ()):
                            yield v.parent, label
            return cls(it())

        @override
        def _patch(self, **kwargs: Any) -> Self:
            return self.extend(
                (q, 'no') for q in _CensusBR.instance().variables)


#: Alias for the singleton constructor.
CensusBR: Final[Callable[[], _CensusBR]] = _CensusBR.instance
