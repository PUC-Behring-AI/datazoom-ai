# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import json

from ..typing import Any, cast, ClassVar, Generic, Self, TypeAlias, TypeVar


@dataclasses.dataclass
class TaskData:
    """Base class for task data."""


@dataclasses.dataclass
class TaskInput(TaskData):
    """Base class for task input."""


@dataclasses.dataclass
class TaskOutput(TaskData):
    """Base class for task output."""

    @classmethod
    def check(cls, value: Any) -> Self:
        """Coerces the given value to task data."""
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
        """Converts dictionary to task output."""
        return cls._of_kwargs(**t)

    def to_dict(self) -> dict[str, Any]:
        """Converts task output to dictionary."""
        return dict()

    @classmethod
    def of_json(cls, s: str) -> Self:
        """Converts JSON string to task output."""
        return cls.of_dict(json.loads(s))

    def to_json(self, **kwargs: Any) -> str:
        """Converts task output to JSON string."""
        return json.dumps(self.to_dict(), **kwargs)


TInput = TypeVar('TInput', bound=TaskInput, default=TaskInput)
TOutput = TypeVar('TOutput', bound=TaskOutput, default=TaskOutput)


class Task(Generic[TInput, TOutput]):
    """Base class for tasks."""

    _Input: ClassVar[type[TaskInput]] = TaskInput
    _Output: ClassVar[type[TaskOutput]] = TaskOutput

    Input: TypeAlias = TaskInput
    Output: TypeAlias = TaskOutput

    @classmethod
    def make_input(cls, *args: Any, **kwargs: Any) -> TInput:
        """Creates task input from the given arguments."""
        return cast(TInput, cls._Input(*args, **kwargs))

    @classmethod
    def make_output(cls, *args: Any, **kwargs: Any) -> TOutput:
        """Creates task output from the given arguments."""
        return cast(TOutput, cls._Output(*args, **kwargs))

    class Error(Exception):
        """Task error."""

    class RunError(Error):
        """Task run error (raised by `Task.run()`)."""

        def __init__(self, message: str, output: TOutput) -> None:
            super().__init__(message)
            self.output = output

    #: Task input.
    input: TInput

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def run(self) -> TOutput:
        """Run task."""
        return self._post_run(self._run(self._pre_run()))

    def _pre_run(self, /, **kwargs) -> TOutput:
        return self.make_output(**kwargs)

    @abc.abstractmethod
    def _run(self, output: TOutput) -> TOutput:
        raise NotImplementedError

    def _post_run(self, output: TOutput) -> TOutput:
        return output
