# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import copy
import dataclasses
import functools
import itertools
import json

from .._typing import Any, Iterable, Self


@functools.total_ordering
@dataclasses.dataclass(unsafe_hash=True)
class Object:
    """Base class for model objects."""

    @classmethod
    def check(cls, value: Any) -> Self:
        """Coerces value to object."""
        if isinstance(value, cls):
            return value
        elif isinstance(value, dict):
            return cls(**value)
        elif isinstance(value, Iterable):
            return cls(*value)
        else:
            raise TypeError(f'bad {cls.__name__}: {value}')

    #: Attached metadata.
    metadata: dict[str, Any] =\
        dataclasses.field(compare=False, default_factory=dict, kw_only=True)

    @abc.abstractmethod
    def __lt__(self, other: Any) -> bool:
        raise NotImplementedError  # pragma: nocover

    @abc.abstractmethod
    def digest(self) -> str:
        """Computes digest identifier for object."""
        raise NotImplementedError  # pragma: nocover

    @classmethod
    def _hexdigest(cls, arg: Any, *args: Any) -> str:
        import hashlib
        import json
        s = json.dumps(list(itertools.chain((arg,), args)))
        return hashlib.sha256(s.encode('utf-8')).hexdigest()

    @classmethod
    @abc.abstractmethod
    def of_dict(cls, t: dict[str, Any]) -> Self:
        """Converts dictionary to object."""
        raise NotImplementedError  # pragma: nocover

    @abc.abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Converts object to dictionary."""
        raise NotImplementedError  # pragma: nocover

    @classmethod
    def of_json(cls, s: str, /, **kwargs: Any) -> Self:
        """Converts JSON string to object."""
        return cls.of_dict(json.loads(s))

    def to_json(self, /, **kwargs: Any) -> str:
        """Converts object to JSON string."""
        return json.dumps(self.to_dict(), **kwargs)

    def copy(self, /, **kwargs: Any) -> Self:
        """Copies object replacing fields."""
        return dataclasses.replace(self, **kwargs)

    def deepcopy(self, /, **kwargs: Any) -> Self:
        """Deep-copies object replacing fields."""
        return dataclasses.replace(copy.deepcopy(self), **kwargs)
