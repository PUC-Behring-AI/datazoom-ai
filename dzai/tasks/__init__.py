# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""LLM-powered task implementations for dzai.

This package provides high-level tasks that orchestrate LLM providers to
perform structured NLP operations.  Each task is a standalone module that
depends on :mod:`dzai.providers` for inference but is otherwise independent.

Available tasks:
    - :mod:`~dzai.tasks.harmonization`: Semantic relationship classification
      between question-answer pairs.
    - :mod:`~dzai.tasks.pipeline`: Full harmonization pipeline across two
      survey question collections.

Example::

    from dzai.providers import LMStudioProvider
    from dzai.tasks import HarmonizationTask, QuestionAnswerPair

    provider = LMStudioProvider(model='lmstudio-community/qwen3-4b-mlx')
    task = HarmonizationTask(provider=provider)
"""

from __future__ import annotations

from ._loaders import load_collection, load_examples, load_pair
from .harmonization import (
    HarmonizationExample,
    HarmonizationRelation,
    HarmonizationResult,
    HarmonizationTask,
    QuestionAnswerPair,
)
from .pipeline import (
    AnswerEdge,
    HarmonizationPipeline,
    MatchGraph,
    QuestionMatch,
    QuestionMatchExample,
    SurveyQuestion,
)

__all__ = (
    "AnswerEdge",
    "HarmonizationExample",
    "HarmonizationPipeline",
    "HarmonizationRelation",
    "HarmonizationResult",
    "HarmonizationTask",
    "MatchGraph",
    "QuestionAnswerPair",
    "QuestionMatch",
    "QuestionMatchExample",
    "SurveyQuestion",
    "load_collection",
    "load_examples",
    "load_pair",
)
