# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import json

from ..typing import TypeVar


class Task:
    """Abstract base class for tasks."""

    #: Type var bound to task.
    TTask = TypeVar('TTask', bound='Task')

    @dataclasses.dataclass
    class Results:
        """Task results."""

        def __init__(self, task: Task.TTask) -> None:
            pass

    #: Type var bount to task results.
    TResults = TypeVar('TResults', bound=Results)

    class TaskError(Exception):
        """Task error."""

    class RunError(TaskError):
        """Run error."""

        def __init__(self, message: str, results: Task.Results) -> None:
            super().__init__(message)
            self.results = results

    @classmethod
    def results_of_json(cls, s: str) -> Results:
        """Converts JSON string to task results."""
        return json.loads(s)

    @classmethod
    def results_to_json(cls, results: Results, **kwargs) -> str:
        """Converts task results to JSON string."""
        return json.dumps(results)

    def run(self) -> Results:
        """Run task."""
        return self._run(self.Results(self))

    @abc.abstractmethod
    def _run(self, results: TResults) -> TResults:
        return results
