# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import typing

from .._typing import (
    Any,
    Callable,
    Iterable,
    Iterator,
    Self,
    Sequence,
    TypeAlias,
    Union,
    override,
)
from .object import Object
from .question import Question, Variable

TCollection: TypeAlias = Union['Collection', Iterable[Question]]


@dataclasses.dataclass
class Collection(Object, Sequence[Question]):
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
    ) -> Iterator[tuple[Question, Question]]:
        """Computes the combined product of collections."""
        for x, y in itertools.combinations(collections, 2):
            yield from itertools.product(x, y)

    @classmethod
    def combined_answer_product(
            cls,
            collections: Iterable[TCollection],
            include_swap: bool = False
    ) -> Iterator[tuple[Question.Answer, Question.Answer]]:
        """Computes the combined answer product of collections."""
        for x, y in cls.combined_product(collections):
            for a, b in itertools.product(x.answers, y.answers):
                yield a, b
                if include_swap:
                    yield b, a

    #: The child questions.
    children: Sequence[Question] =\
        dataclasses.field(default_factory=list)

    # Preprocess callback.
    preprocess: Callable[[Question], Question] | None =\
        dataclasses.field(compare=False, default_factory=lambda: None)

    #: Proper questions by label.
    questions: Self =\
        dataclasses.field(compare=False, init=False, repr=False)

    #: Proper variables by label.
    variables: Self =\
        dataclasses.field(compare=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.children = sorted(set(map(Question.check, self.children)))
        questions = [q for q in self.children if type(q) is Question]
        if len(questions) == len(self.children):
            self.questions = self  # type: ignore
        else:
            self.questions = type(self)(questions)  # type: ignore
        variables = [v for v in self.children if type(v) is Variable]
        if len(variables) == len(self.children):
            self.variables = self  # type: ignore
        else:
            self.variables = type(self)(variables)  # type: ignore

    def __len__(self) -> int:
        return len(self.children)

    @typing.overload
    def __getitem__(self, key: int) -> Question:
        ...

    @typing.overload
    def __getitem__(self, key: slice) -> Sequence[Question]:
        ...

    @typing.overload
    def __getitem__(self, key: str) -> Question:
        ...

    def __getitem__(
            self,
            key: int | slice | str
    ) -> Sequence[Question] | Question:
        if isinstance(key, str):
            for child in self.children:
                if child.label == key:
                    return child
            raise KeyError(key)
        else:
            return self.children[key]

    def __iter__(self) -> Iterator[Question]:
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
            list(map(Question.of_dict, t['children'])),
            metadata=t.get('metadata', {}))

    @override
    def to_dict(self) -> dict[str, Any]:
        return {
            'type': type(self).__name__,
            'children': [q.to_dict() for q in self.children],
            'metadata': self.metadata}
