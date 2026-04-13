# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc


class Task:
    """Abstract base class for tasks."""

    @abc.abstractmethod
    def run(self) -> None:
        raise NotImplementedError
