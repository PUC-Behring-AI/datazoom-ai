# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from ..typing import Sequence
from .object import Object

if TYPE_CHECKING:  # pragma: no cover
    from .question import Question


@dataclasses.dataclass
class Answer(Object):
    """Answer of a question."""

    #: Parent question.
    question: Question

    #: Answer label.
    label: str

    #: Answer text.
    text: str

    #: Answer comments.
    comments: Sequence[str]
