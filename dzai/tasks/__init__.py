# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""LLM-powered task implementations for dzai.

This package provides high-level tasks that orchestrate LLM providers to
perform structured NLP operations.  Each task is a standalone module that
depends on :mod:`dzai.providers` for inference but is otherwise independent.

Available tasks:
    - :mod:`~dzai.tasks.harmonization`: Semantic relationship classification
      between question-answer pairs.

Example::

    from dzai.providers import OllamaProvider
    from dzai.tasks import HarmonizationTask, QuestionAnswerPair

    provider = OllamaProvider(model='llama3.2')
    task = HarmonizationTask(provider=provider)
"""

from __future__ import annotations

from ._loaders import load_examples, load_pair
from .harmonization import (
    HarmonizationExample,
    HarmonizationRelation,
    HarmonizationResult,
    HarmonizationTask,
    QuestionAnswerPair,
)

__all__ = (
    "HarmonizationExample",
    "HarmonizationRelation",
    "HarmonizationResult",
    "HarmonizationTask",
    "QuestionAnswerPair",
    "load_examples",
    "load_pair",
)
