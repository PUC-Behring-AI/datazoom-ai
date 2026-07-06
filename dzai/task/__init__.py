# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from .answer_pair_match import AnswerPairMatch, AnswerPairMatch1
from .question_pair_match import (
    PairwiseQuestionMatch,
    QuestionPairMatch,
    QuestionPairMatch1,
)
from .question_theme import QuestionTheme, QuestionTheme1
from .question_yes_no import QuestionYesNo, QuestionYesNo1
from .question_yes_no_strict import QuestionYesNoStrict, QuestionYesNoStrict1

from .value_pair_match import ValuePairMatch, ValuePairMatch1
from .variable_pair_match import (
    PairwiseVariableMatch,
    VariablePairMatch,
    VariablePairMatch1,
)
from .variable_theme import VariableTheme, VariableTheme1
from .variable_yes_no import VariableYesNo, VariableYesNo1
from .variable_yes_no_strict import VariableYesNoStrict, VariableYesNoStrict1
from .task import Task
from .value_pair_match import ValuePairMatch, ValuePairMatch1
from .variable_pair_match import (
    PairwiseVariableMatch,
    VariablePairMatch,
    VariablePairMatch1,
)
from .variable_theme import VariableTheme, VariableTheme1
from .variable_yes_no import VariableYesNo, VariableYesNo1
from .variable_yes_no_strict import VariableYesNoStrict, VariableYesNoStrict1

__all__ = (
    'AnswerPairMatch',
    'AnswerPairMatch1',
    'PairwiseQuestionMatch',
    'QuestionPairMatch',
    'QuestionPairMatch1',
    'QuestionTheme',
    'QuestionTheme1',
    'QuestionYesNo',
    'QuestionYesNo1',
    'QuestionYesNoStrict',
    'QuestionYesNoStrict1',
    'ValuePairMatch',
    'ValuePairMatch1',
    'PairwiseVariableMatch',
    'VariablePairMatch',
    'VariablePairMatch1',
    'VariableTheme',
    'VariableTheme1',
    'VariableYesNo',
    'VariableYesNo1',
    'VariableYesNoStrict',
    'VariableYesNoStrict1',
    'Task',
)
