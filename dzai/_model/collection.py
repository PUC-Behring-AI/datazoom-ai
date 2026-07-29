# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import logging
import pathlib
import typing

from .._typing import (
    Any,
    Callable,
    Final,
    Iterable,
    Iterator,
    Mapping,
    Self,
    Sequence,
    TypeAlias,
    TypeVar,
    Union,
    override,
)
from .graph import Graph
from .object import Object
from .question import Question, Variable

TAnswer: TypeAlias = Question.Answer
TQuestion = TypeVar('TQuestion', bound=Question[TAnswer], default=Question)
TObject: TypeAlias = Question[TAnswer] | TAnswer
TCollection: TypeAlias = Union['Collection[TQuestion]', Iterable[TQuestion]]

_logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Collection(Object, Sequence[TQuestion]):
    """Question collection."""

    @classmethod
    @override
    def check(cls, value: Any) -> Self:
        if isinstance(value, cls):
            return value
        else:
            try:
                return cls(value)
            except TypeError as err:
                raise TypeError(f'bad {cls.__name__}: {value}') from err

    @classmethod
    def combined_product(
            cls,
            collections: Iterable[TCollection]
    ) -> Iterator[tuple[TQuestion, TQuestion]]:
        """Computes the combined product of collections."""
        for x, y in itertools.combinations(collections, 2):
            yield from itertools.product(x, y)  # pyright: ignore

    @classmethod
    def combined_answer_product(
            cls,
            collections: Iterable[TCollection],
            include_swap: bool = False
    ) -> Iterator[tuple[TAnswer, TAnswer]]:
        """Computes the combined answer-product of collections."""
        for x, y in cls.combined_product(collections):
            for a, b in itertools.product(x.answers, y.answers):
                yield a, b
                if include_swap:
                    yield b, a

    #: Child questions.
    children: Sequence[TQuestion] =\
        dataclasses.field(compare=True, default_factory=list)

    # Preprocess callback.
    preprocess: Callable[[TQuestion], TQuestion | None] =\
        dataclasses.field(compare=False, default=lambda x: x)

    #: Whether the `__post_init__()` was called by itself (used internally).
    _called_from_post_init: bool =\
        dataclasses.field(compare=False, default=False,
                          init=True, kw_only=True, repr=False)

    #: Children indexed by label.
    children_by_label: Mapping[str, TQuestion] =\
        dataclasses.field(compare=False, init=False, repr=False)

    #: Proper questions.
    questions: Collection[Question] =\
        dataclasses.field(compare=False, init=False, repr=False)

    #: Proper variables.
    variables: Collection[Variable] =\
        dataclasses.field(compare=False, init=False, repr=False)

    #: Maps-to graph.
    maps_to: Graph =\
        dataclasses.field(compare=False, init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'children', sorted(set(
            filter(lambda x: x is not None, map(  # type: ignore
                self.preprocess, map(             # type: ignore
                    Question.check, self.children))))))  # type: ignore
        object.__setattr__(
            self, 'children_by_label', {x.label: x for x in self.children})
        questions = [q for q in self.children if type(q) is Question]
        if self._called_from_post_init or len(questions) == len(self.children):
            object.__setattr__(self, 'questions', self)
        else:
            object.__setattr__(self, 'questions', type(self)(
                questions, _called_from_post_init=True))
        variables = [v for v in self.children if type(v) is Variable]
        if self._called_from_post_init or len(variables) == len(self.children):
            object.__setattr__(self, 'variables', self)
        else:
            object.__setattr__(self, 'variables', type(self)(
                variables, _called_from_post_init=True))
        object.__setattr__(self, 'maps_to', Graph())

    def _dump(self) -> None:    # pragma: no cover
        for name in ('children', 'questions', 'variables'):
            attr = getattr(self, name)
            if not attr:
                continue
            print(f'-- {name} ({len(attr)}) --')
            for i, x in enumerate(attr, 1):
                print(i, type(x).__name__, x.full_label, x.text)
        if self.maps_to:
            print(f'-- maps_to ({len(self.maps_to)}) --')
            for k, vs in self.maps_to.adj.items():
                print(k.full_label, '->', ', '.join(v.full_label for v in vs))

    def __len__(self) -> int:
        return len(self.children)

    @typing.overload
    def __getitem__(self, key: int) -> TQuestion:
        ...

    @typing.overload
    def __getitem__(self, key: slice) -> Sequence[TQuestion]:
        ...

    @typing.overload
    def __getitem__(self, key: str) -> TQuestion:
        ...

    def __getitem__(
            self,
            key: int | slice | str
    ) -> Sequence[TQuestion] | TQuestion:
        if isinstance(key, str):
            return self.children_by_label[key]
        else:
            return self.children[key]

    def __iter__(self) -> Iterator[TQuestion]:
        return iter(self.children)

    @override
    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented  # pragma: nocover
        elif type(self) is type(other):
            return self.children < other.children  # type: ignore
        else:
            return not issubclass(type(self), type(other))

    @property
    def by_label(self) -> Mapping[str, TQuestion]:
        """Alias for `children_by_label`."""
        return self.children_by_label

    def answers(self) -> Iterator[Question.Answer]:
        """Iterates over all answers in collection."""
        return itertools.chain(*(x.children for x in self.children))

    def values(self) -> Iterator[Variable.Value]:
        """Iterates over all values in collection."""
        return itertools.chain(*(x.children for x in self.variables))

    @override
    def digest(self) -> str:
        return self._hexdigest(
            type(self).__name__, *(q.digest() for q in sorted(self.children)))

    @classmethod
    @override
    def of_dict(cls, t: dict[str, Any]) -> Self:
        return cls(
            list(map(Question.of_dict, t['children'])),  # type: ignore
            metadata=t.get('metadata', {}))

    @override
    def to_dict(self) -> dict[str, Any]:
        return {
            'type': type(self).__name__,
            'children': [q.to_dict() for q in self.children],
            'metadata': self.metadata}

    @classmethod
    def of_markdown(
            cls,
            data: pathlib.Path | str | None = None, *,
            path: pathlib.Path | str | None = None,
            exclusive: bool | None = None,
            **kwargs: Any) -> Self:
        """Loads collection from Markdown."""
        return cls(Question.of_markdown(
            data=data, path=path,
            exclusive=False if exclusive is None else exclusive),  # type: ignore
                   **kwargs)

    def to_markdown(
            self, *,
            quoted: bool | None = None,
            heading: int | None = None,
            offset: int | None = None,
            **kwargs: Any
    ) -> str:
        """Converts collection to Markdown."""
        def it() -> Iterator[str]:
            off: int = offset if offset is not None else 0
            for x in self.children:
                yield x.to_markdown(
                    quoted=quoted, heading=heading, offset=off, **kwargs)
                off += sum(len(y.metadata.get('footnotes', ()))  # type: ignore
                        for y in itertools.chain((x,), x))
        return '\n'.join(it())

    def resolve_maps_to(
            self, *,
            mode: str = 'relaxed',
            force: bool = False
    ) -> Self:
        """Resolves the maps-to metadata entry of children."""
        if self.maps_to and not force:
            return self         # nothing to do
        for child in self.children:
            self._resolve_maps_to(child, mode)
        if self.questions is not self:
            self.questions.resolve_maps_to(mode=mode, force=force)
        if self.variables is not self:
            self.variables.resolve_maps_to(mode=mode, force=force)
        self.maps_to._refresh()
        return self

    def _resolve_maps_to(self, x: TObject, mode: str) -> None:
        for y in self._resolve_maps_to_iter_targets(x, 'maps-to', mode):
            self.maps_to._add_edge(x, y)
        for y in self._resolve_maps_to_iter_targets(x, 'maps-from', mode):
            self.maps_to._add_edge(y, x)
        if isinstance(x, Question):
            for y in x:
                self._resolve_maps_to(y, mode)

    def _resolve_maps_to_iter_targets(
            self,
            x: TObject,
            key: str,
            mode: str
    ) -> Iterator[TObject]:
        if key in x.metadata:
            mt = x.metadata[key]
            if isinstance(mt, str):
                it: Iterable[str] = (mt,)
            else:
                it = mt
            for label in it:
                try:
                    y: TObject = self.lookup(label)
                except KeyError as err:
                    if not self._called_from_post_init:
                        errmsg = f'no such {key} target: {label}'
                        if mode == 'strict':
                            raise KeyError(errmsg) from err
                        else:
                            _logger.warning(errmsg)
                else:
                    yield y

    def lookup(self, label: str) -> TObject:
        """Looks up object by label or full label."""
        x, y = Question.Answer.parse_full_label(label)
        return self[y] if x is None else self[x][y]

    def Q(self, label: str) -> Question:
        """Gets question by label."""
        return self.questions[label]

    def Qs(self, *labels: str) -> Iterator[Question]:
        """Gets questions by label."""
        return map(self.questions.__getitem__, labels)

    def A(self, full_label: str) -> Question.Answer:
        """Gets answer by full label."""
        x, y = Question.Answer.parse_full_label(full_label)
        if x is None:
            raise ValueError(f'bad full label: {full_label}')
        try:
            return self.Q(x)[y]
        except KeyError as err:
            raise KeyError(full_label) from err

    def As(self, *full_labels: str) -> Iterator[Question.Answer]:
        """Gets answers by full label."""
        return map(self.A, full_labels)

    def V(self, label: str) -> Variable:
        """Gets variable by label."""
        return self.variables[label]

    def Vs(self, *labels: str) -> Iterator[Variable]:
        """Gets variables by label."""
        return map(self.variables.__getitem__, labels)

    def W(self, full_label: str) -> Variable.Value:
        """Gets value by full label."""
        x, y = Variable.Value.parse_full_label(full_label)
        if x is None:
            raise ValueError(f'bad full label: {full_label}')
        try:
            return self.V(x)[y]
        except KeyError as err:
            raise KeyError(full_label) from err

    def Ws(self, *full_labels: str) -> Iterator[Variable.Value]:
        """Gets values by full label."""
        return map(self.W, full_labels)
