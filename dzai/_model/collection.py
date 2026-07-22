# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools

from .._typing import (
    Any,
    Iterable,
    Iterator,
    Self,
    Sequence,
    TypeAlias,
    Union,
    override,
)
from .object import Object
from .question import Question

TCollection: TypeAlias = Union['Collection', Iterable[Question]]


@dataclasses.dataclass
class Collection(Object):
    """Question collection."""

    @classmethod
    def check(cls, value: Any) -> Self:
        if isinstance(value, cls):
            return value
        else:
            try:
                return cls(value)
            except (TypeError, ValueError) as err:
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

    #: The underlying set.
    data: Sequence[Question] =\
        dataclasses.field(default_factory=list)

    # Attached metadata.
    metadata: dict[str, Any] =\
        dataclasses.field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        self.data = sorted(set(map(Question.check, self.data)))

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self) -> Iterator[Question]:
        return iter(self.data)

    @override
    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented  # pragma: nocover
        elif type(self) is type(other):
            return self.data < other.data  # type: ignore
        else:
            return not issubclass(type(self), type(other))

    @override
    def digest(self) -> str:
        return self._hexdigest(
            type(self).__name__, *(q.digest() for q in sorted(self.data)))

    @classmethod
    @override
    def of_dict(cls, t: dict[str, Any]) -> Self:
        return cls(
            data=map(Question.of_dict, t['data']),  # type: ignore
            metadata=t.get('metadata', {}))

    @override
    def to_dict(self) -> dict[str, Any]:
        return {
            'type': type(self).__name__,
            'data': [q.to_dict() for q in self.data],
            'metadata': self.metadata}
