# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Harmonization task for semantic relationship classification.

Given two question-answer pairs [P1, R1] and [P2, R2], determines the
semantic relationship between R1 and R2: equality, subset, superset,
or disjoint.  The classification is performed by an LLM provider using
a few-shot prompt loaded from the in-package JSON template.

SRP Compliance:
    - QuestionAnswerPair: Encapsulates a single question-answer pair.
    - HarmonizationRelation: Enumerates the four possible relationships.
    - HarmonizationExample: Encapsulates a labeled few-shot example.
    - HarmonizationResult: Encapsulates the task output.
    - HarmonizationTask: Orchestrates prompt construction and LLM inference.

Usage example::

    from dzai.providers import LMStudioProvider
    from dzai.tasks.harmonization import (
        HarmonizationExample,
        HarmonizationRelation,
        HarmonizationTask,
        QuestionAnswerPair,
    )

    provider = LMStudioProvider(model='lmstudio-community/qwen3-4b-mlx')
    task = HarmonizationTask(provider=provider)

    examples = [
        HarmonizationExample(
            pair1=QuestionAnswerPair(
                'Condição de ocupação', 'Já pago (Próprio)'),
            pair2=QuestionAnswerPair(
                'ESTE DOMICÍLIO É', 'PRÓPRIO - JÁ PAGO'),
            relation=HarmonizationRelation.EQUAL,
        ),
    ]

    result = task.harmonize(
        pair1=QuestionAnswerPair('PAREDES', 'Alvenaria'),
        pair2=QuestionAnswerPair('PAREDES', 'ALVENARIA COM REVESTIMENTO'),
        examples=examples,
    )
    print(result.relation)   # HarmonizationRelation.SUBSET
    print(result.raw_response)
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import importlib.resources
import json
import warnings

from ..providers._base import Message, Provider, ProviderError, Response
from ..typing import Any, Final

# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------


class HarmonizationRelation(enum.Enum):
    """The four possible semantic relationships between two answers.

    Attributes:
        EQUAL: R1 and R2 have the same meaning (R1 = R2).
        SUBSET: R1 is contained in R2; R1 is a subtype of R2 (R1 ⊆ R2).
        SUPERSET: R1 contains R2; R1 is a supertype of R2 (R1 ⊇ R2).
        DIFFERENT: R1 and R2 are unrelated (R1 ≠ R2).
    """

    EQUAL = "equal"
    SUBSET = "subset"
    SUPERSET = "superset"
    DIFFERENT = "different"


#: Maps each relation to its display symbol as used in the prompt output.
_RELATION_SYMBOLS: Final[dict[HarmonizationRelation, str]] = {
    HarmonizationRelation.EQUAL: "\u003d",  # =
    HarmonizationRelation.SUBSET: "\u2286",  # ⊆
    HarmonizationRelation.SUPERSET: "\u2287",  # ⊇
    HarmonizationRelation.DIFFERENT: "\u2260",  # ≠
}

#: Symbol-to-relation lookup.  Subset/superset are checked before equal so
#: that the bare "=" character (present inside "⊆"/"⊇" in some encodings)
#: cannot produce a false EQUAL match.
_PARSE_ORDER: Final[list[tuple[str, HarmonizationRelation]]] = [
    ("\u2286", HarmonizationRelation.SUBSET),
    ("\u2287", HarmonizationRelation.SUPERSET),
    ("\u2260", HarmonizationRelation.DIFFERENT),
    ("\u003d", HarmonizationRelation.EQUAL),
]


@dataclasses.dataclass(frozen=True)
class QuestionAnswerPair:
    """An immutable question-answer pair.

    Attributes:
        question: The question text (P in the harmonization notation).
        answer: The answer/response text (R in the harmonization notation).
    """

    #: The question text.
    question: str

    #: The answer or response text.
    answer: str


@dataclasses.dataclass(frozen=True)
class HarmonizationExample:
    """A labeled few-shot example for the harmonization prompt.

    Attributes:
        pair1: First question-answer pair [P1, R1].
        pair2: Second question-answer pair [P2, R2].
        relation: The known semantic relationship between R1 and R2.
    """

    #: First question-answer pair.
    pair1: QuestionAnswerPair

    #: Second question-answer pair.
    pair2: QuestionAnswerPair

    #: The correct semantic relationship between pair1.answer and pair2.answer.
    relation: HarmonizationRelation


@dataclasses.dataclass(frozen=True)
class HarmonizationResult:
    """The result of a harmonization inference call.

    Attributes:
        relation: Parsed semantic relationship between R1 and R2.
        raw_response: The unmodified string returned by the LLM provider.
    """

    #: Parsed semantic relationship.
    relation: HarmonizationRelation

    #: Unmodified LLM response string (for auditing or debugging).
    raw_response: str


# ---------------------------------------------------------------------------
# Prompt template loading (cached — loaded once per process)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _load_prompt_template() -> dict[str, Any]:
    """Loads and caches the harmonization prompt template from the package.

    Uses :mod:`importlib.resources` so the template is resolved correctly
    regardless of the installation method (editable, wheel, zipapp).

    Returns:
        Parsed JSON dict with keys ``system_template``, ``example_template``,
        and ``user_template``.

    Raises:
        FileNotFoundError: If the prompt JSON file is missing from the package.
        ValueError: If the JSON is malformed or required keys are absent.
    """
    required_keys = frozenset(
        {
            "system_template",
            "example_template",
            "user_template",
        }
    )
    try:
        package_files = importlib.resources.files("dzai.prompts")
        prompt_file = package_files.joinpath("harmonization.json")
        raw = prompt_file.read_text(encoding="utf-8")
    except FileNotFoundError as err:
        raise FileNotFoundError(
            "harmonization.json not found in dzai.prompts package data. "
            "Ensure the package was installed with 'pip install -e .' or "
            "that 'prompts/*.json' is listed in package_data in setup.py."
        ) from err

    try:
        data: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as err:
        raise ValueError(
            f"Failed to parse dzai/prompts/harmonization.json: {err}"
        ) from err

    missing = required_keys - set(data.keys())
    if missing:
        raise ValueError(
            f"harmonization.json is missing required keys: {sorted(missing)}"
        )

    return data


# ---------------------------------------------------------------------------
# Private rendering helpers
# ---------------------------------------------------------------------------


def _render_example(
    example: HarmonizationExample,
    n: int,
    template: str,
) -> str:
    """Renders a single few-shot example to the prompt string format.

    Parameters:
        example: The example to render.
        n: The 1-based example number used in the ``{n}`` placeholder.
        template: The ``example_template`` string from the JSON config.

    Returns:
        Rendered example block as a string.

    Raises:
        ValueError: If the template contains an unknown placeholder key.
    """
    symbol = _RELATION_SYMBOLS[example.relation]
    try:
        return template.format_map(
            {
                "n": n,
                "p1_question": example.pair1.question,
                "p1_answer": example.pair1.answer,
                "p2_question": example.pair2.question,
                "p2_answer": example.pair2.answer,
                "symbol": symbol,
            }
        )
    except KeyError as err:
        raise ValueError(
            f"example_template contains unknown placeholder key {err}. "
            "Check dzai/prompts/harmonization.json."
        ) from err


def _render_examples(
    examples: list[HarmonizationExample],
    template: str,
) -> str:
    """Renders all few-shot examples into a single joined string.

    Parameters:
        examples: List of labeled examples to render.
        template: The ``example_template`` string from the JSON config.

    Returns:
        All examples joined by double newlines. Returns an empty string if
        ``examples`` is empty (zero-shot mode).
    """
    return "\n\n".join(
        _render_example(ex, i, template) for i, ex in enumerate(examples, start=1)
    )


def _build_system_message(
    examples: list[HarmonizationExample],
    prompt: dict[str, Any],
) -> str:
    """Builds the system message by injecting rendered examples.

    Parameters:
        examples: Few-shot examples to inject (may be empty for zero-shot).
        prompt: Parsed prompt template dict from :func:`_load_prompt_template`.

    Returns:
        Complete system prompt string ready to send to the LLM.

    Raises:
        ValueError: If template rendering fails due to unknown placeholders.
    """
    rendered = _render_examples(examples, prompt["example_template"])
    try:
        return prompt["system_template"].format_map({"examples": rendered})
    except KeyError as err:
        raise ValueError(
            f"system_template contains unknown placeholder key {err}. "
            "Check dzai/prompts/harmonization.json."
        ) from err


def _build_user_message(
    pair1: QuestionAnswerPair,
    pair2: QuestionAnswerPair,
    prompt: dict[str, Any],
) -> str:
    """Builds the user turn message from the two input pairs.

    Parameters:
        pair1: First question-answer pair.
        pair2: Second question-answer pair.
        prompt: Parsed prompt template dict from :func:`_load_prompt_template`.

    Returns:
        Formatted user message string.

    Raises:
        ValueError: If template rendering fails due to unknown placeholders.
    """
    try:
        return prompt["user_template"].format_map(
            {
                "p1_question": pair1.question,
                "p1_answer": pair1.answer,
                "p2_question": pair2.question,
                "p2_answer": pair2.answer,
            }
        )
    except KeyError as err:
        raise ValueError(
            f"user_template contains unknown placeholder key {err}. "
            "Check dzai/prompts/harmonization.json."
        ) from err


def _parse_batch_response(
    raw: str,
    n: int,
) -> list[HarmonizationRelation | None]:
    """Parses a batch LLM response containing *n* numbered relations.

    For each index ``i`` (1-based), finds the **last** line that starts with
    ``"{i}."`` and extracts the relation symbol from it.  The "last occurrence
    wins" strategy mirrors :func:`_parse_relation`'s bottom-up scan so that
    reasoning-model think-block preamble is ignored in favour of the final
    answer lines.

    Parameters:
        raw: Full batch LLM response (may contain think blocks and numbered
            output lines).
        n: Number of pairs that were submitted in the batch.

    Returns:
        List of length *n*.  Each entry is the parsed
        :class:`HarmonizationRelation` for that pair, or ``None`` if the line
        was absent or could not be parsed.
    """
    # Record the last candidate line seen for each 1-based index.
    candidate: list[str | None] = [None] * n
    for line in raw.splitlines():
        stripped = line.strip()
        for i in range(1, n + 1):
            if stripped.startswith(f"{i}."):
                candidate[i - 1] = stripped
                break

    results: list[HarmonizationRelation | None] = []
    for line in candidate:
        if line is None:
            results.append(None)
        else:
            try:
                results.append(_parse_relation(line))
            except ValueError:
                results.append(None)
    return results


def _parse_relation(raw: str) -> HarmonizationRelation:
    """Parses the LLM response string to a :class:`HarmonizationRelation`.

    Scans lines from the **bottom up** so that reasoning-model preamble
    (e.g. DeepSeek-R1 ``<think>`` blocks, chatty introductions) is skipped
    in favour of the final answer line, which is where every known LLM
    places its structured output.  This approach is model-agnostic: it
    requires no knowledge of model-specific tags or markers.

    Within each line the four known Unicode relation symbols are checked in
    priority order: ⊆ and ⊇ before = to prevent a false EQUAL match on a
    line that actually contains a subset or superset symbol.

    Parameters:
        raw: Raw LLM response content (may be multi-line).

    Returns:
        The detected :class:`HarmonizationRelation`.

    Raises:
        ValueError: If no known relation symbol is found in any line of
            ``raw``.
    """
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    for line in reversed(lines):
        for symbol, relation in _PARSE_ORDER:
            if symbol in line:
                return relation
    raise ValueError(
        f"Could not parse a relation symbol from LLM response: {raw!r}. "
        f"Expected one of: {[s for s, _ in _PARSE_ORDER]}"
    )


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------

#: Follow-up user turn sent when a response cannot be parsed.
#: Appended to the existing conversation thread so the model retains full
#: context.  Using a continuation turn is model-agnostic: no model-specific
#: stripping or post-processing is required.
_CORRECTION_MESSAGE: Final[str] = (
    "Sua resposta não estava no formato esperado. "
    'Responda APENAS com: "R1" símbolo "R2", '
    "onde símbolo é UM DESTES: =, \u2286, \u2287, \u2260."
)


@dataclasses.dataclass
class HarmonizationTask:
    """Orchestrates harmonization inference using an LLM provider.

    Loads the JSON prompt template from the package, renders few-shot
    examples at call time, sends the assembled chat to the provider,
    and returns a typed :class:`HarmonizationResult`.

    Attributes:
        provider: Any :class:`~dzai.providers.Provider` implementation.
        temperature: Sampling temperature forwarded to the provider.
        max_retries: Maximum number of correction retries when the LLM
            response cannot be parsed.  Each retry appends the bad
            response as an assistant turn and sends
            :data:`_CORRECTION_MESSAGE` as a new user turn, so the model
            retains full conversation context.  Set to 0 to disable
            retries entirely.

    SRP Compliance:
        This class is responsible solely for orchestrating the harmonization
        inference workflow. File I/O (loading examples from disk) is handled
        by :mod:`dzai.tasks._loaders`; prompt template loading is handled by
        :func:`_load_prompt_template`.
    """

    #: LLM provider used for inference (Ollama, OpenAI, etc.).
    provider: Provider

    #: Sampling temperature (0.0 = deterministic, higher = more creative).
    temperature: float = 0.0

    #: Maximum correction retries on unparseable responses (0 = no retries).
    max_retries: int = 1

    #: Qwen3 thinking toggle passed per-call. None means the parameter is not
    #: sent (non-thinking models ignore extra_body params they don't know).
    think: bool | None = None

    #: Max tokens budget per pair in a batch. Controls output verbosity.
    #: A batch of 54 pairs gets max_tokens=16200 (well above the ~270 needed).
    max_tokens_per_pair: int = 300

    #: When True, stream tokens to stdout as they are generated. Useful for
    #: debugging thinking-mode loops or watching labels appear in real-time.
    stream: bool = False

    def harmonize(
        self,
        pair1: QuestionAnswerPair,
        pair2: QuestionAnswerPair,
        examples: list[HarmonizationExample],
    ) -> HarmonizationResult:
        """Classifies the semantic relationship between the two answers.

        Specifically, classifies the relationship between
        ``pair1.answer`` and ``pair2.answer``.

        Constructs a few-shot chat prompt from ``examples``, sends it to the
        provider, parses the response, and returns a typed result.

        If the LLM response cannot be parsed, a correction turn is appended
        to the conversation and the provider is called again, up to
        :attr:`max_retries` additional times.  If all attempts fail,
        ``ValueError`` is raised.

        If ``examples`` is empty, the task runs in zero-shot mode — the LLM
        receives only the task description with no demonstrations.  This
        typically reduces accuracy; a warning is emitted to stderr.

        Parameters:
            pair1: First question-answer pair [P1, R1].
            pair2: Second question-answer pair [P2, R2].
            examples: Labeled few-shot examples injected into the system
                prompt.  Pass an empty list for zero-shot mode.

        Returns:
            A :class:`HarmonizationResult` with the parsed relation and the
            unmodified raw LLM response from the successful attempt.

        Raises:
            ValueError: If all attempts (1 + :attr:`max_retries`) fail to
                produce a parseable relation symbol.
            ~dzai.providers.ProviderError: If the LLM provider call fails.
        """
        if not examples:
            warnings.warn(
                "harmonize() called with no examples (zero-shot mode). "
                "Classification accuracy may be reduced. "
                "Provide at least one HarmonizationExample for better "
                "results.",
                stacklevel=2,
            )

        prompt = _load_prompt_template()
        system_content = _build_system_message(examples, prompt)
        user_content = _build_user_message(pair1, pair2, prompt)

        messages: list[Message] = [
            Message(role="system", content=system_content),
            Message(role="user", content=user_content),
        ]
        call_kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens_per_pair,
            "stream": self.stream,
        }
        if self.think is not None:
            call_kwargs["think"] = self.think

        last_raw = ""
        for attempt in range(1 + self.max_retries):
            try:
                response: Response = self.provider.chat(
                    messages=messages, **call_kwargs
                )
                last_raw = response.content
                relation = _parse_relation(last_raw)
                return HarmonizationResult(
                    relation=relation,
                    raw_response=last_raw,
                )
            except ProviderError:
                # Provider errors (empty response, connection failure) should not
                # be retried with correction — re-raise immediately
                raise
            except ValueError as exc:
                last_raw = getattr(exc, "message", "") or last_raw
                if attempt < self.max_retries:
                    # Append the bad response as assistant turn, then ask
                    # for correction.  The model retains full context.
                    messages = [
                        *messages,
                        Message(role="assistant", content=last_raw),
                        Message(role="user", content=_CORRECTION_MESSAGE),
                    ]

        raise ValueError(
            f"Could not parse a relation symbol after "
            f"{1 + self.max_retries} attempt(s). "
            f"Last response: {last_raw!r}. "
            f"Expected one of: {[s for s, _ in _PARSE_ORDER]}"
        )

    def harmonize_batch(
        self,
        pairs: list[tuple[QuestionAnswerPair, QuestionAnswerPair]],
        examples: list[HarmonizationExample],
    ) -> list[HarmonizationResult]:
        """Classifies semantic relations for multiple pairs in a single LLM call.

        Sends all pairs in one numbered prompt instead of making one call per
        pair, reducing LLM round-trips from O(N×M) to O(1) per question match.

        Any pair whose output cannot be parsed after all retries falls back
        transparently to an individual :meth:`harmonize` call.

        Parameters:
            pairs: Sequence of ``(pair1, pair2)`` tuples to classify.
            examples: Labeled few-shot examples injected into the system prompt.

        Returns:
            List of :class:`HarmonizationResult` in the same order as *pairs*.

        Raises:
            ValueError: If any individual fallback call fails after all retries.
            ~dzai.providers.ProviderError: If the provider call fails.
        """
        if not pairs:
            return []
        if len(pairs) == 1:
            p1, p2 = pairs[0]
            return [self.harmonize(p1, p2, examples)]

        if not examples:
            warnings.warn(
                "harmonize_batch() called with no examples (zero-shot mode). "
                "Classification accuracy may be reduced.",
                stacklevel=2,
            )

        prompt = _load_prompt_template()
        system_content = _build_system_message(examples, prompt)

        numbered_lines = [
            f'{i}. * Entrada: ["{p1.question}", "{p1.answer}"] '
            f'e ["{p2.question}", "{p2.answer}"]'
            for i, (p1, p2) in enumerate(pairs, 1)
        ]
        user_content = (
            f"Classifique os {len(pairs)} pares abaixo. "
            "Para cada número, forneça APENAS a linha no formato "
            '"R1" símbolo "R2":\n\n' + "\n".join(numbered_lines)
        )

        messages: list[Message] = [
            Message(role="system", content=system_content),
            Message(role="user", content=user_content),
        ]

        batch_call_kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": len(pairs) * self.max_tokens_per_pair,
            "stream": self.stream,
        }
        if self.think is not None:
            batch_call_kwargs["think"] = self.think

        relations: list[HarmonizationRelation | None] = [None] * len(pairs)
        last_raw = ""

        for attempt in range(1 + self.max_retries):
            try:
                response: Response = self.provider.chat(
                    messages=messages, **batch_call_kwargs
                )
                last_raw = response.content
                relations = _parse_batch_response(last_raw, len(pairs))
            except ProviderError as exc:
                last_raw = getattr(exc, "message", "") or last_raw
                relations = [None] * len(pairs)
            unparsed = [i for i, r in enumerate(relations) if r is None]
            if not unparsed:
                break
            if attempt < self.max_retries:
                missing_nums = [i + 1 for i in unparsed]
                messages = [
                    *messages,
                    Message(role="assistant", content=last_raw),
                    Message(
                        role="user",
                        content=(
                            f"As saídas para os pares {missing_nums} não foram "
                            "reconhecidas. Forneça APENAS as linhas no formato "
                            '"R1" símbolo "R2" para esses pares.'
                        ),
                    ),
                ]

        # Fall back to individual calls for any pair still unparsed.
        results: list[HarmonizationResult] = []
        for idx, (p1, p2) in enumerate(pairs):
            rel = relations[idx]
            if rel is not None:
                results.append(HarmonizationResult(relation=rel, raw_response=last_raw))
            else:
                results.append(self.harmonize(p1, p2, examples))
        return results
