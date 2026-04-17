# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import json

from ..typing import Any, cast, ClassVar, Generic, Self, TypeVar


@dataclasses.dataclass
class TaskData:
    """Base class for task data."""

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
        """Converts dictionary to task data."""
        return cls._of_kwargs(**t)

    def to_dict(self) -> dict[str, Any]:
        """Converts task data to dictionary."""
        return dict()

    @classmethod
    def of_json(cls, s: str) -> Self:
        """Converts JSON string to task data."""
        return cls.of_dict(json.loads(s))

    def to_json(self, **kwargs) -> str:
        """Converts task data to JSON string."""
        return json.dumps(self.to_dict(), **kwargs)


@dataclasses.dataclass
class TaskInput(TaskData):
    """Base class for task inputs."""


@dataclasses.dataclass(kw_only=True)
class TaskOutput(TaskData):
    """Base class for task outputs."""


@dataclasses.dataclass
class TaskParams(TaskData):
    """Base class for task parameters."""


TInput = TypeVar('TInput', bound=TaskInput)
TOutput = TypeVar('TOutput', bound=TaskOutput)
TParams = TypeVar('TParams', bound=TaskParams)


class Task(Generic[TInput, TOutput, TParams]):
    """Base class for tasks."""

    _Input: ClassVar[type[TaskInput]] = TaskInput
    _Output: ClassVar[type[TaskOutput]] = TaskOutput
    _Params: ClassVar[type[TaskParams]] = TaskParams

    @classmethod
    def Input(cls, *args: Any, **kwargs: Any) -> TInput:
        """Creates task input from the given arguments."""
        return cast(TInput, cls._Input(*args, **kwargs))

    @classmethod
    def Output(cls, *args: Any, **kwargs: Any) -> TOutput:
        """Creates task output from the given arguments."""
        return cast(TOutput, cls._Output(*args, **kwargs))

    @classmethod
    def Params(cls, *args: Any, **kwargs: Any) -> TParams:
        """Creates task parameters from the given arguments."""
        return cast(TParams, cls._Params(*args, **kwargs))

    class Error(Exception):
        """Task error."""

    class RunError(Error):
        """Task run error (raised by `Task.run()`)."""

        def __init__(
                self,
                message: str,
                input: TInput,
                output: TOutput
        ) -> None:
            super().__init__(message)
            self.input = input
            self.output = output

    def run(self, input: TInput, /, **kwargs: Any) -> TOutput:
        """Run task."""
        params = self._prepare(**kwargs)
        output = self._pre_run(params, input)
        self._run(params, input, output)
        return self._post_run(output)

    def _prepare(self, /, **kwargs: Any) -> TParams:
        return self.Params(**kwargs)

    def _pre_run(
            self,
            params: TParams,
            input: TInput, /,
            **kwargs: Any
    ) -> TOutput:
        return self.Output(**kwargs)

    @abc.abstractmethod
    def _run(self, params: TParams, input: TInput, output: TOutput) -> None:
        raise NotImplementedError

    def _post_run(self, output: TOutput) -> TOutput:
        return output
