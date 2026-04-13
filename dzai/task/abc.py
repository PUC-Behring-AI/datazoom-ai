# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc

from ..typing import TypedDict


class Task:
    """Abstract base class for tasks."""

    class Results(TypedDict):
        """Task results."""

    class TaskError(Exception):
        """Task error."""

    class RunError(TaskError):
        """Run error."""

        def __init__(self, message: str, results: Task.Results) -> None:
            super().__init__(message)
            self.results = results

    @abc.abstractmethod
    def run(self) -> Results:
        """Run task."""
        raise NotImplementedError
