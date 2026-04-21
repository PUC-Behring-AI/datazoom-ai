# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import json

from ..typing import Any, Generic, Self, TypeVar

T = TypeVar('T')
TInput = TypeVar('TInput')
TOutput = TypeVar('TOutput')


class Task(Generic[TInput, TOutput]):
    """Base class for tasks."""

    @dataclasses.dataclass
    class Results(Generic[T]):
        """Task results."""

        #: Task run output (`None` indicates error).
        output: T | None

        #: Error message.
        error: str | None

        @classmethod
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return cls(**kwargs)

        @classmethod
        def of_dict(cls, t: dict[str, Any]) -> Self:
            """Converts dictionary to task results."""
            return cls._of_kwargs(**t)

        def to_dict(self) -> dict[str, Any]:
            """Converts task results to dictionary."""
            return {'output': None, 'error': self.error}

        @classmethod
        def of_json(cls, s: str) -> Self:
            """Converts JSON string to task results."""
            return cls.of_dict(json.loads(s))

        def to_json(self, **kwargs: Any) -> str:
            """Converts task results to JSON string."""
            return json.dumps(self.to_dict(), **kwargs)

    class Error(Exception):
        """Task error."""

        def __init__(
                self,
                message: str, /,
                results: Task.Results[TOutput] | None = None
        ) -> None:
            super().__init__(message)
            self.results = results

    #: Task input.
    input: TInput

    def __init__(self, input: TInput) -> None:
        self.input = input
        self.results = None

    def run(self) -> Results[TOutput]:
        """Run task."""
        return self._post_run(self._run())

    def _make_results(self, /, **kwargs: Any) -> Results[TOutput]:
        return self.Results(output=None, error=None, **kwargs)

    @abc.abstractmethod
    def _run(self) -> Results[TOutput]:
        raise NotImplementedError

    def _post_run(self, results: Results[TOutput]) -> Results[TOutput]:
        return results
