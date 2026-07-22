# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from .._typing import (
    Any,
    Iterable,
    Iterator,
    Self,
    Set,
    TypeAlias,
    Union,
    override,
)
from .object import Object
from .question import Question

TCollection: TypeAlias = Union['Collection', Iterable[Question]]


@dataclasses.dataclass(order=True, unsafe_hash=True)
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

    #: The underlying set.
    data: Set[Question] =\
        dataclasses.field(default_factory=frozenset)

    # Attached metadata.
    metadata: dict[str, Any] =\
        dataclasses.field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        self.data = frozenset(map(Question.check, self.data))

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self) -> Iterator[Question]:
        return iter(self.data)

    @override
    def digest(self) -> str:
        return self._hexdigest(
            type(self).__name__, *(q.digest() for q in sorted(self.data)))

    @classmethod
    @override
    def of_dict(cls, t: dict[str, Any]) -> Self:
        return cls(
            data=set(map(Question.of_dict, t['data'])),
            metadata=t.get('metadata', {}))

    @override
    def to_dict(self) -> dict[str, Any]:
        return {
            'type': type(self).__name__,
            'data': [q.to_dict() for q in self.data],
            'metadata': self.metadata}
