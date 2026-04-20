# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import json

from ..typing import Any, cast, ClassVar, Generic, Self, TypeVar


@dataclasses.dataclass
class TaskOutput:
    """Base class for task outputs."""

    @classmethod
    def check(cls, value: Any) -> Self:
        """Coerces the given value to task outputs."""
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
        """Converts dictionary to task outputs."""
        return cls._of_kwargs(**t)

    def to_dict(self) -> dict[str, Any]:
        """Converts task outputs to dictionary."""
        return dict()

    @classmethod
    def of_json(cls, s: str) -> Self:
        """Converts JSON string to task outputs."""
        return cls.of_dict(json.loads(s))

    def to_json(self, **kwargs: Any) -> str:
        """Converts task outputs to JSON string."""
        return json.dumps(self.to_dict(), **kwargs)


TOutput = TypeVar('TOutput', bound=TaskOutput, default=TaskOutput)


class Task(Generic[TOutput]):
    """Base class for tasks."""

    _Output: ClassVar[type[TaskOutput]] = TaskOutput

    @classmethod
    def Output(cls, *args: Any, **kwargs: Any) -> TOutput:
        """Creates task output from the given arguments."""
        return cast(TOutput, cls._Output(*args, **kwargs))

    class Error(Exception):
        """Task error."""

    class RunError(Error):
        """Task run error (raised by `Task.run()`)."""

        def __init__(self, message: str, output: TOutput) -> None:
            super().__init__(message)
            self.output = output

    def __init__(self, **kwargs: Any) -> None:
        pass

    def run(self) -> TOutput:
        """Run task."""
        return self._post_run(self._run(self._pre_run()))

    def _pre_run(self, /, **kwargs) -> TOutput:
        return self.Output(**kwargs)

    @abc.abstractmethod
    def _run(self, output: TOutput) -> TOutput:
        raise NotImplementedError

    def _post_run(self, output: TOutput) -> TOutput:
        return output
