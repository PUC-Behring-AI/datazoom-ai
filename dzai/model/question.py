# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from ..typing import Sequence
from .answer import Answer

if TYPE_CHECKING:  # pragma: no cover
    from .questionnaire import Questionnaire


@dataclasses.dataclass
class Question:
    """Text question."""

    #: Parent questionnaire.
    questionnaire: Questionnaire

    #: Question label.
    label: str

    #: Question text.
    text: str

    #: Question answers.
    answers: Sequence[Answer]

    #: Question comments.
    comments: Sequence[str]
