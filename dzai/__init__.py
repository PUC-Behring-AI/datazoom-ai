# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from .__version__ import __description__, __title__, __version__  # noqa: F401
from .document import Document
from .model import Answer, Variable
# from .vectordb import VectorDB

__all__ = (
    'Answer',
    'Document',
    'Variable',
    # 'VectorDB',
)
