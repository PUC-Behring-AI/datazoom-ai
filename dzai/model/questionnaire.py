# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from ..typing import Sequence
from .question import Question


@dataclasses.dataclass
class Questionnaire:
    """Collection of questions."""

    #: Questionnaire questions.
    questions: Sequence[Question]

    #: Questionnaire comments.
    comments: Sequence[str]
