# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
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
    Set,
    TypeAlias,
    TypeVar,
    Union,
    override,
)
from .object import Object
from .question import Question, Variable

TQuestion = TypeVar('TQuestion', bound=Question, default=Question)
TAnswer: TypeAlias = Question.Answer
TObject: TypeAlias = Union[TQuestion, TAnswer]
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

    #: Whether the constructor was called by __init__ (used internally).
    _nested: bool =\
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
    maps_to: Mapping[TObject, Set[TObject]] =\
        dataclasses.field(compare=False, init=False, repr=False)

    #: Whether to treat invalid maps-to references as errors.
    strict: bool =\
        dataclasses.field(compare=False, default=False,
                          init=True, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'children', sorted(set(
            filter(lambda x: x is not None, map(  # type: ignore
                self.preprocess, map(             # type: ignore
                    Question.check, self.children))))))  # type: ignore
        object.__setattr__(
            self, 'children_by_label', {x.label: x for x in self.children})
        questions = [q for q in self.children if type(q) is Question]
        if self._nested or len(questions) == len(self.children):
            object.__setattr__(self, 'questions', self)
        else:
            object.__setattr__(self, 'questions', type(self)(
                questions, _nested=True))
        variables = [v for v in self.children if type(v) is Variable]
        if self._nested or len(variables) == len(self.children):
            object.__setattr__(self, 'variables', self)
        else:
            object.__setattr__(self, 'variables', type(self)(
                variables, _nested=True))
        object.__setattr__(self, 'maps_to', collections.defaultdict(set))
        for child in self.children:
            self._update_maps(child)

    def _update_maps(self, x: TObject) -> None:
        for y in self._update_maps_iter_targets(x, 'maps-to'):
            self.maps_to[x].add(y)   # type: ignore
        for y in self._update_maps_iter_targets(x, 'maps-from'):
            self.maps_to[y].add(x)  # type: ignore
        if isinstance(x, Question):
            for y in x:
                self._update_maps(y)

    def _update_maps_iter_targets(
            self,
            x: TObject,
            key: str
    ) -> Iterator[TObject]:
        if key in x.metadata:
            mt = x.metadata[key]
            if isinstance(mt, str):
                it: Iterable[str] = (mt,)
            else:
                it = mt
            for label in it:
                try:
                    y = self.lookup(label)
                except KeyError as err:
                    if not self._nested:
                        errmsg = f'no such {key} target: {label}'
                        if self.strict:
                            raise KeyError(errmsg) from err
                        else:
                            _logger.warning(errmsg)
                else:
                    yield y

    def _dump(self) -> None:    # pragma: no cover
        print('-- children --')
        print(', '.join(x.full_label for x in self.children))
        print('-- questions --')
        print(', '.join(x.full_label for x in self.questions))
        print('-- variables --')
        print(', '.join(x.full_label for x in self.variables))
        print('-- maps_to --')
        for k, v in self.maps_to.items():
            print(k.full_label, '->', ', '.join(x.full_label for x in v))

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
            self, /,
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

    def lookup(self, label: str) -> TObject:
        """Looks up object by label or full label."""
        x, y = Question.Answer.parse_full_label(label)
        return self[y] if x is None else self[x][y]

    def Q(self, label: str) -> Question:  # noqa: N802
        """Gets question by label."""
        return self.questions[label]

    def Qs(self, *labels: str) -> Iterator[Question]:  # noqa: N802
        """Gets questions by label."""
        return map(self.questions.__getitem__, labels)

    def A(self, full_label: str) -> Question.Answer:  # noqa: N802
        """Gets answer by full label."""
        x, y = Question.Answer.parse_full_label(full_label)
        if x is None:
            raise ValueError(f'bad full label: {full_label}')
        return self.Q(x)[y]

    def As(self, *full_labels: str) -> Iterator[Question.Answer]:  # noqa: N802
        """Gets answers by full label."""
        return map(self.A, full_labels)

    def V(self, label: str) -> Variable:  # noqa: N802
        """Gets variable by label."""
        return self.variables[label]

    def Vs(self, *labels: str) -> Iterator[Variable]:  # noqa: N802
        """Gets variables by label."""
        return map(self.variables.__getitem__, labels)

    def W(self, full_label: str) -> Variable.Value:  # noqa: N802
        """Gets value by full label."""
        x, y = Variable.Value.parse_full_label(full_label)
        if x is None:
            raise ValueError(f'bad full label: {full_label}')
        return self.V(x)[y]

    def Ws(self, *full_labels: str) -> Iterator[Variable.Value]:  # noqa: N802
        """Gets values by full label."""
        return map(self.W, full_labels)
