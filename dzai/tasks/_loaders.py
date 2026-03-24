# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""File I/O loaders for harmonization task inputs.

Provides functions to load user-supplied input files (question-answer pair
files and few-shot example files) from disk.  All input files are parsed as
JSON regardless of their file extension.

SRP Compliance:
    This module is solely responsible for reading and validating JSON input
    files.  It has no dependency on LLM providers or prompt templates.

Expected JSON schemas
---------------------
Question-answer pair file (``question1.json``, ``question2.json``)::

    {"question": "<text>", "answer": "<text>"}

Examples file (``examples.json``)::

    [
      {
        "pair1": {"question": "<text>", "answer": "<text>"},
        "pair2": {"question": "<text>", "answer": "<text>"},
        "relation": "equal" | "subset" | "superset" | "different"
      },
      ...
    ]
"""

from __future__ import annotations

import json
import pathlib

from .harmonization import (
    HarmonizationExample,
    HarmonizationRelation,
    QuestionAnswerPair,
)
from .pipeline import SurveyQuestion

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_json(path: pathlib.Path) -> object:
    """Reads and parses a JSON file.

    Parameters:
        path: Path to the JSON file (any extension is accepted).

    Returns:
        Parsed JSON value.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file content is not valid JSON.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as err:
        raise FileNotFoundError(
            f"Input file not found: {path}"
        ) from err
    except PermissionError as err:
        raise PermissionError(
            f"Permission denied reading file: {path}"
        ) from err

    try:
        return json.loads(raw)
    except json.JSONDecodeError as err:
        raise ValueError(f"File is not valid JSON: {path}\n  {err}") from err


def _parse_pair(data: object, source: str) -> QuestionAnswerPair:
    """Validates and converts a raw JSON value to a QuestionAnswerPair.

    Parameters:
        data: Parsed JSON value (expected to be a dict).
        source: Human-readable source label used in error messages.

    Returns:
        Validated :class:`~dzai.tasks.harmonization.QuestionAnswerPair`.

    Raises:
        ValueError: If ``data`` is not a dict or is missing required keys.
    """
    if not isinstance(data, dict):
        raise ValueError(
            f"{source}: expected a JSON object, got {type(data).__name__}."
        )
    for key in ("question", "answer"):
        if key not in data:
            raise ValueError(
                f"{source}: missing required key '{key}'. "
                f'Expected schema: {{"question": "...", "answer": "..."}}.'
            )
        if not isinstance(data[key], str):
            raise ValueError(
                f"{source}: key '{key}' must be a string, "
                f"got {type(data[key]).__name__}."
            )
    return QuestionAnswerPair(
        question=data["question"],
        answer=data["answer"],
    )


def _parse_relation_value(
    value: object,
    source: str,
) -> HarmonizationRelation:
    """Converts a raw JSON relation string to a HarmonizationRelation enum.

    Parameters:
        value: The raw JSON value for the ``relation`` key.
        source: Human-readable source label used in error messages.

    Returns:
        The matching :class:`~dzai.tasks.harmonization.HarmonizationRelation`.

    Raises:
        ValueError: If ``value`` is not a string or is not a valid
            relation name.
    """
    valid = {r.value for r in HarmonizationRelation}
    if not isinstance(value, str):
        raise ValueError(
            f"{source}: 'relation' must be a string, "
            f"got {type(value).__name__}. Valid values: {sorted(valid)}."
        )
    try:
        return HarmonizationRelation(value)
    except ValueError as err:
        raise ValueError(
            f"{source}: unknown relation '{value}'. "
            f"Valid values: {sorted(valid)}."
        ) from err


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_pair(path: pathlib.Path) -> QuestionAnswerPair:
    """Loads a question-answer pair from a JSON file.

    The file must contain a single JSON object with ``question`` and
    ``answer`` string keys.  The file extension is not enforced; any
    extension is accepted as long as the content is valid JSON.

    Parameters:
        path: Path to the question-answer pair file.

    Returns:
        A validated :class:`~dzai.tasks.harmonization.QuestionAnswerPair`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        PermissionError: If the file cannot be read.
        ValueError: If the file is not valid JSON or fails schema validation.

    Example::

        pair = load_pair(pathlib.Path('question1.json'))
        # {"question": "Condição de ocupação", "answer": "Já pago (Próprio)"}
    """
    data = _load_json(path)
    return _parse_pair(data, source=str(path))


def load_examples(path: pathlib.Path) -> list[HarmonizationExample]:
    """Loads a list of few-shot examples from a JSON file.

    The file must contain a JSON array of objects, each with keys:
    ``pair1``, ``pair2`` (both question-answer pair objects), and
    ``relation`` (one of ``"equal"``, ``"subset"``, ``"superset"``,
    ``"different"``).

    Parameters:
        path: Path to the examples file.

    Returns:
        List of validated
        :class:`~dzai.tasks.harmonization.HarmonizationExample`
        objects.  The list may be empty (zero-shot mode is supported).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        PermissionError: If the file cannot be read.
        ValueError: If the file is not valid JSON or any entry fails
            schema validation.

    Example::

        examples = load_examples(pathlib.Path('examples.json'))
    """
    data = _load_json(path)

    if not isinstance(data, list):
        raise ValueError(
            f"{path}: expected a JSON array at the top level, "
            f"got {type(data).__name__}."
        )

    results: list[HarmonizationExample] = []
    for idx, entry in enumerate(data):
        item_source = f"{path}[{idx}]"

        if not isinstance(entry, dict):
            raise ValueError(
                f"{item_source}: expected a JSON object, "
                f"got {type(entry).__name__}."
            )

        for key in ("pair1", "pair2", "relation"):
            if key not in entry:
                raise ValueError(
                    f"{item_source}: missing required key '{key}'. "
                    'Expected schema: {"pair1": {...}, "pair2": {...}, '
                    '"relation": "..."}.'
                )

        pair1 = _parse_pair(entry["pair1"], source=f"{item_source}.pair1")
        pair2 = _parse_pair(entry["pair2"], source=f"{item_source}.pair2")
        relation = _parse_relation_value(
            entry["relation"], source=f"{item_source}.relation"
        )

        results.append(
            HarmonizationExample(
                pair1=pair1,
                pair2=pair2,
                relation=relation,
            )
        )

    return results


def load_collection(path: pathlib.Path) -> list[SurveyQuestion]:
    """Loads a list of survey questions from a JSON file.

    The file must contain a JSON array of objects, each with keys:
    ``question`` (string) and ``answers`` (array of strings).

    Parameters:
        path: Path to the collection file.

    Returns:
        List of validated :class:`~dzai.tasks.pipeline.SurveyQuestion`
        objects.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        PermissionError: If the file cannot be read.
        ValueError: If the file is not valid JSON or any entry fails
            schema validation.

    Example::

        collection = load_collection(pathlib.Path('census_2010.json'))
        # [{"question": "TIPO", "answers": ["CASA", "APARTAMENTO"]}]
    """
    data = _load_json(path)

    if not isinstance(data, list):
        raise ValueError(
            f"{path}: expected a JSON array at the top level, "
            f"got {type(data).__name__}."
        )

    results: list[SurveyQuestion] = []
    for idx, entry in enumerate(data):
        item_source = f"{path}[{idx}]"

        if not isinstance(entry, dict):
            raise ValueError(
                f"{item_source}: expected a JSON object, "
                f"got {type(entry).__name__}."
            )

        for key in ("question", "answers"):
            if key not in entry:
                raise ValueError(
                    f"{item_source}: missing required key '{key}'. "
                    'Expected schema: {"question": "...", "answers": [...]}.'
                )

        if not isinstance(entry["question"], str):
            raise ValueError(
                f"{item_source}: 'question' must be a string, "
                f"got {type(entry['question']).__name__}."
            )

        if not isinstance(entry["answers"], list):
            raise ValueError(
                f"{item_source}: 'answers' must be an array, "
                f"got {type(entry['answers']).__name__}."
            )

        for aidx, answer in enumerate(entry["answers"]):
            if not isinstance(answer, str):
                raise ValueError(
                    f"{item_source}.answers[{aidx}]: expected a string, "
                    f"got {type(answer).__name__}."
                )

        results.append(
            SurveyQuestion(
                question=entry["question"],
                answers=tuple(entry["answers"]),
            )
        )

    return results
