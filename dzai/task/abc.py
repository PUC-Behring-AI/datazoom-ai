# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import json

from ..typing import Any, cast, ClassVar, Generic, Self, TypeVar


@dataclasses.dataclass
class TaskInput:
    """Base class for task inputs."""

    @classmethod
    def of_dict(cls, t: dict[str, Any]) -> Self:
        """Converts dictionary to task inputs."""
        return cls()

    def to_dict(self) -> dict[str, Any]:
        """Converts task inputs to dictionary."""
        return dict()

    @classmethod
    def of_json(cls, s: str) -> Self:
        """Converts JSON string to task inputs."""
        return cls.of_dict(json.loads(s))

    def to_json(self, **kwargs) -> str:
        """Converts task inputs to JSON string."""
        return json.dumps(self.to_dict(), **kwargs)


@dataclasses.dataclass(kw_only=True)
class TaskOutput:
    """Base class for task outputs."""

    @classmethod
    def of_dict(cls, t: dict[str, Any]) -> Self:
        """Converts dictionary to task outputs."""
        return cls()

    def to_dict(self) -> dict[str, Any]:
        """Converts task outputs to dictionary."""
        return dict()

    @classmethod
    def of_json(cls, s: str) -> Self:
        """Converts JSON string to task outputs."""
        return cls.of_dict(json.loads(s))

    def to_json(self, **kwargs) -> str:
        """Converts task outputs to JSON string."""
        return json.dumps(self.to_dict(), **kwargs)


TInput = TypeVar('TInput', bound=TaskInput)
TOutput = TypeVar('TOutput', bound=TaskOutput)


class Task(Generic[TInput, TOutput]):
    """Base class for tasks."""

    _Input: ClassVar[type[TaskInput]] = TaskInput
    _Output: ClassVar[type[TaskOutput]] = TaskOutput

    @classmethod
    def Input(cls, *args: Any, **kwargs: Any) -> TInput:
        """Creates task input from the given arguments."""
        return cast(TInput, cls._Input(*args, **kwargs))

    @classmethod
    def Output(cls, *args: Any, **kwargs: Any) -> TOutput:
        """Creates task output from the given arguments."""
        return cast(TOutput, cls._Output(*args, **kwargs))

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

    def run(self, input: TInput) -> TOutput:
        """Run task."""
        output = self._pre_run(input)
        self._run(input, output)
        return self._post_run(output)

    def _pre_run(self, input: TInput, /, **kwargs: Any) -> TOutput:
        return self.Output(**kwargs)

    @abc.abstractmethod
    def _run(self, input: TInput, output: TOutput) -> None:
        raise NotImplementedError

    def _post_run(self, output: TOutput) -> TOutput:
        return output
