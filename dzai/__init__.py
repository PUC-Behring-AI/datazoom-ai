# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from . import providers  # noqa: F401
from . import tasks  # noqa: F401
from .__version__ import __description__, __title__, __version__  # noqa: F401
from .document import Document

__all__ = (
    "Document",
    "providers",
    "tasks",
)
