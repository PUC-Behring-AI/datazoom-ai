# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from .variable_yes_no import VariableYesNo, VariableYesNo1


class VariableYesNoStrict1(
        VariableYesNo1,
        task_name='variable-yes-no-strict1',
        default_prompt_templates={
            'pt': 'variable-yes-no-strict-pt.mustache',
            'en': 'variable-yes-no-strict-en.mustache'}):
    """Strict yes/no test."""


class VariableYesNoStrict(
        VariableYesNo,
        task_name='variable-yes-no-strict',
        subtask_class=VariableYesNo1):
    """Strict yes/no test (bulk)."""
