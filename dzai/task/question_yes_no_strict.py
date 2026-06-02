# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from .question_yes_no import QuestionYesNo, QuestionYesNo1


class QuestionYesNoStrict1(
        QuestionYesNo1,
        task_name='question-yes-no-strict1',
        default_prompt_templates={
            'pt': 'question-yes-no-strict-pt.mustache',
            'en': 'question-yes-no-strict-en.mustache'}):
    """Strict yes/no test."""


class QuestionYesNoStrict(
        QuestionYesNo,
        task_name='question-yes-no-strict',
        subtask_class=QuestionYesNo1):
    """Strict yes/no test (bulk)."""
