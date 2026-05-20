# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from ..model import Question
from ..typing import Any, Iterator, override, Self
from .classification import BooleanClassification as C
from .classification import BulkClassification as BulkC
from .question_yes_no import QuestionYesNo, QuestionYesNo1


class QuestionYesNoStrict1(QuestionYesNo1):
    """Tests whether a single question is of the "yes/no" kind with strict rules."""

    default_prompt_templates = {
        'pt': C._load_default_prompt_template(
            'question-yes-no-basic-pt.mustache'),
        'en': C._load_default_prompt_template(
            'question-yes-no-basic-en.mustache')}

class QuestionYesNoStrict(QuestionYesNo):
    """Computes question "yes/no" with strict rules for multiple questions."""

    @classmethod
    @override
    def _get_subtask_class(cls) -> type[C]:
        return QuestionYesNoStrict1
