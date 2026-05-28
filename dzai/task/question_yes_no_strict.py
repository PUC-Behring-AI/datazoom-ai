# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from ..typing import override
from .classification import BooleanClassification as C
from .question_yes_no import QuestionYesNo, QuestionYesNo1


class QuestionYesNoStrict1(
        QuestionYesNo1,
        task_name='question-yes-no-strict1'):
    """Strict yes/no test."""

    default_prompt_templates = {
        'pt': C._load_default_prompt_template(
            'question-yes-no-basic-pt.mustache'),
        'en': C._load_default_prompt_template(
            'question-yes-no-basic-en.mustache')}


class QuestionYesNoStrict(
        QuestionYesNo,
        task_name='question-yes-no-strict'):
    """Strict yes/no test (bulk)."""
    @classmethod
    @override
    def _get_subtask_class(cls) -> type[C]:
        return QuestionYesNoStrict1
