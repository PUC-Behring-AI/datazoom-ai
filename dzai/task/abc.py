# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import json

from ..typing import Any, cast, ClassVar, Generic, Self, TypeVar


@dataclasses.dataclass(kw_only=True)
class TaskResults:
    """Base class for task results."""

    @classmethod
    def check(cls, value: Any) -> Self:
        """Coerces the given value to task results."""
        if isinstance(value, cls):
            return value
        elif isinstance(value, dict):
            return cls.of_dict(value)
        elif isinstance(value, str):
            return cls.of_json(value)
        else:
            raise TypeError(f'bad {cls.__name__}: {value}')

    @classmethod
    def _of_kwargs(cls, **kwargs: Any) -> Self:
        return cls(**kwargs)

    @classmethod
    def of_dict(cls, t: dict[str, Any]) -> Self:
        """Converts dictionary to task results."""
        return cls._of_kwargs(**t)

    def to_dict(self) -> dict[str, Any]:
        """Converts task results to dictionary."""
        return dict()

    @classmethod
    def of_json(cls, s: str) -> Self:
        """Converts JSON string to task results."""
        return cls.of_dict(json.loads(s))

    def to_json(self, **kwargs: Any) -> str:
        """Converts task results to JSON string."""
        return json.dumps(self.to_dict(), **kwargs)


TResults = TypeVar('TResults', bound=TaskResults, default=TaskResults)


class Task(Generic[TResults]):
    """Base class for tasks."""

    _Results: ClassVar[type[TaskResults]] = TaskResults

    @classmethod
    def Results(cls, *args: Any, **kwargs: Any) -> TResults:
        """Creates task results from the given arguments."""
        return cast(TResults, cls._Results(*args, **kwargs))

    class Error(Exception):
        """Task error."""

    class RunError(Error):
        """Task run error (raised by `Task.run()`)."""

        def __init__(self, message: str, results: TResults) -> None:
            super().__init__(message)
            self.results = results

    def __init__(self, **kwargs: Any) -> None:
        pass

    def run(self) -> TResults:
        """Run task."""
        return self._post_run(self._run(self._pre_run()))

    def _pre_run(self, /, **kwargs) -> TResults:
        return self.Results(**kwargs)

    @abc.abstractmethod
    def _run(self, results: TResults) -> TResults:
        raise NotImplementedError

    def _post_run(self, results: TResults) -> TResults:
        return results
