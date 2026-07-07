# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""The Datazoom AI Toolkit."""

from __future__ import annotations

import os

from ._model import Itemization, Object, Question, Variable
from ._task import (
    AnswerPairMatch,
    AnswerPairMatch1,
    PairwiseQuestionMatch,
    QuestionPairMatch,
    QuestionPairMatch1,
    QuestionTheme,
    QuestionTheme1,
    QuestionYesNo,
    QuestionYesNo1,
    Task,
)

try:
    from ._version import version as __version__
except ImportError:
    __version__ = '0.0.0'

__title__ = 'dzai'
__description__ = 'The Datazoom AI Toolkit'

__all__ = (
    'AnswerPairMatch',
    'AnswerPairMatch1',
    'Itemization',
    'Object',
    'PairwiseQuestionMatch',
    'Question',
    'QuestionPairMatch',
    'QuestionPairMatch1',
    'QuestionTheme',
    'QuestionTheme1',
    'QuestionYesNo',
    'QuestionYesNo1',
    'Task',
    'Variable',
)


def _reset_logging(
        debug: bool | None = bool(os.getenv('DZAI_DEBUG')),
        info: bool | None = bool(os.getenv('DZAI_INFO'))
) -> None:
    if debug or info:
        import logging
        logging.basicConfig()
        if debug:
            level = logging.DEBUG
        else:
            level = logging.INFO
        logging.getLogger().setLevel(level)


_reset_logging()
