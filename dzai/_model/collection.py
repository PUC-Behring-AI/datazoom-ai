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
    TypeVar,
    Union,
    override,
)
from .object import Object
from .question import Question, Variable

TChildren = TypeVar('TChildren', bound=Question, default=Question)
TChildrenChildren = TypeVar(
    'TChildrenChildren', bound=Question.Answer, default=Question.Answer)
TCollection: TypeAlias = Union['Collection[TChildren]', Iterable[TChildren]]


@dataclasses.dataclass
class Collection(Object, Sequence[TChildren]):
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
    ) -> Iterator[tuple[TChildren, TChildren]]:
        """Computes the combined product of collections."""
        for x, y in itertools.combinations(collections, 2):
            yield from itertools.product(x, y)  # pyright: ignore

    @classmethod
    def combined_answer_product(
            cls,
            collections: Iterable[TCollection],
            include_swap: bool = False
    ) -> Iterator[tuple[TChildrenChildren, TChildrenChildren]]:
        """Computes the combined answer product of collections."""
        for x, y in cls.combined_product(collections):
            for a, b in itertools.product(x.answers, y.answers):
                yield a, b      # type: ignore
                if include_swap:
                    yield b, a  # type: ignore

    #: The child questions.
    children: Sequence[TChildren] =\
        dataclasses.field(default_factory=list)

    # Preprocess callback.
    preprocess: Callable[[TChildren], TChildren | None] =\
        dataclasses.field(compare=False, default=lambda x: x)

    #: Proper questions by label.
    questions: Collection[Question] =\
        dataclasses.field(compare=False, init=False, repr=False)

    #: Proper variables by label.
    variables: Collection[Variable] =\
        dataclasses.field(compare=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.children = sorted(set(
            filter(lambda x: x is not None, map(  # type: ignore
                self.preprocess, map(             # type: ignore
                    Question.check, self.children)))))  # type: ignore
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
    def __getitem__(self, key: int) -> TChildren:
        ...

    @typing.overload
    def __getitem__(self, key: slice) -> Sequence[TChildren]:
        ...

    @typing.overload
    def __getitem__(self, key: str) -> TChildren:
        ...

    def __getitem__(
            self,
            key: int | slice | str
    ) -> Sequence[TChildren] | TChildren:
        if isinstance(key, str):
            for child in self.children:
                if child.label == key:
                    return child
            raise KeyError(key)
        else:
            return self.children[key]

    def __iter__(self) -> Iterator[TChildren]:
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
