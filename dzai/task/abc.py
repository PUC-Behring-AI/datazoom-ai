# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses

from ..typing import Any, cast, Generic, TypeVar

TInput = TypeVar('TInput', bound='Task.Input')
TOutput = TypeVar('TOutput', bound='Task.Output')


class Task(Generic[TInput, TOutput]):
    """Base class for tasks."""

    @dataclasses.dataclass(kw_only=True)
    class Input:
        """Base class for task input"""

    @dataclasses.dataclass(kw_only=True)
    class Output:
        """Base class for task output."""

    class Error(Exception):
        """Task error."""

    class RunError(Error):
        """Task run error."""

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
        return cast(TOutput, self.Output(**kwargs))

    @abc.abstractmethod
    def _run(self, input: TInput, output: TOutput) -> None:
        raise NotImplementedError

    def _post_run(self, output: TOutput) -> TOutput:
        return output
