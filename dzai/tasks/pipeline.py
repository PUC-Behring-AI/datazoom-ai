# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Harmonization pipeline for multi-collection question and answer matching.

Takes two survey question collections (C1 and C2), LLM-matches questions
across them (Stage 2), then for each matched question pair compares all
answer combinations (Stage 4), and outputs a Match Graph (Stage 5).

Pipeline stages:
    Stage 2 — Question Matching: binary YES/NO LLM classification.
    Stage 4 — Answer Matching: semantic relation classification via
              :class:`~dzai.tasks.harmonization.HarmonizationTask`.
    Stage 5 — Match Graph output: dict/JSON serializable result.

Domain types:
    - SurveyQuestion: A question with its complete set of answer options.
    - QuestionMatchExample: A labeled few-shot example for question matching.
    - QuestionMatch: A candidate matched question pair from Stage 2.
    - AnswerEdge: A matched answer pair with its semantic relation.
    - MatchGraph: Full graph of answer edges for a matched question pair.
    - HarmonizationPipeline: Orchestrates the full two-stage pipeline.

Usage example::

    from dzai.providers import LMStudioProvider
    from dzai.tasks.pipeline import (
        HarmonizationPipeline,
        SurveyQuestion,
    )
    from dzai.tasks import HarmonizationExample, QuestionAnswerPair, HarmonizationRelation

    provider = LMStudioProvider(model='lmstudio-community/qwen3-4b-mlx')
    pipeline = HarmonizationPipeline(provider=provider)

    c1 = [SurveyQuestion('TIPO DE DOMICÍLIO', ('Casa', 'Apartamento'))]
    c2 = [SurveyQuestion('ESPÉCIE DO DOMICÍLIO', ('Casa', 'Apartamento', 'Cortiço'))]

    answer_examples = [
        HarmonizationExample(
            pair1=QuestionAnswerPair('TIPO', 'Casa'),
            pair2=QuestionAnswerPair('ESPÉCIE', 'Casa'),
            relation=HarmonizationRelation.EQUAL,
        ),
    ]

    graphs = pipeline.run(c1, c2, answer_examples)
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.resources
import json

from ..providers._base import Message, Provider, ProviderError, Response
from ..typing import Any, Final
from .harmonization import (
    HarmonizationExample,
    HarmonizationRelation,
    HarmonizationTask,
    QuestionAnswerPair,
)

# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SurveyQuestion:
    """An immutable survey question with its complete set of answer options.

    Attributes:
        question: The question label or text.
        answers: All possible answer options for this question.
    """

    #: The question text or label.
    question: str

    #: All answer options for this question.
    answers: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class QuestionMatchExample:
    """A labeled few-shot example for question-level matching.

    Attributes:
        q1: First survey question.
        q2: Second survey question.
        matched: True if Q1 and Q2 measure the same concept, False otherwise.
    """

    #: First survey question.
    q1: SurveyQuestion

    #: Second survey question.
    q2: SurveyQuestion

    #: True = same concept, False = different concept.
    matched: bool


@dataclasses.dataclass(frozen=True)
class QuestionMatch:
    """A matched question pair output from Stage 2 (question matching).

    Attributes:
        q1: Question from collection C1.
        q2: Question from collection C2 that matches Q1.
    """

    #: Question from collection C1.
    q1: SurveyQuestion

    #: Question from collection C2.
    q2: SurveyQuestion


@dataclasses.dataclass(frozen=True)
class AnswerEdge:
    """A matched answer pair with its semantic relation (Stage 4 output).

    Only EQUAL, SUBSET, and SUPERSET relations produce edges;
    DIFFERENT relations are excluded from the graph.

    Attributes:
        c1_answer: Answer from collection C1.
        c2_answer: Answer from collection C2.
        relation: Semantic relation (EQUAL, SUBSET, or SUPERSET only).
    """

    #: Answer from collection C1.
    c1_answer: str

    #: Answer from collection C2.
    c2_answer: str

    #: Semantic relation between c1_answer and c2_answer.
    relation: HarmonizationRelation


@dataclasses.dataclass(frozen=True)
class MatchGraph:
    """Full graph of answer edges for a matched question pair (Stage 5 output).

    Attributes:
        q1: Question from collection C1.
        q2: Question from collection C2.
        edges: All matched answer pairs (DIFFERENT edges are excluded).
    """

    #: Question from collection C1.
    q1: SurveyQuestion

    #: Question from collection C2.
    q2: SurveyQuestion

    #: Matched answer pairs (only EQUAL, SUBSET, SUPERSET relations).
    edges: tuple[AnswerEdge, ...]

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable representation of the match graph.

        Returns:
            Dict with keys ``q1``, ``q2``, and ``edges``.  The ``edges``
            list contains dicts with ``c1_answer``, ``c2_answer``, and
            ``relation`` (string value of the :class:`HarmonizationRelation`
            enum).
        """
        return {
            "q1": {
                "question": self.q1.question,
                "answers": list(self.q1.answers),
            },
            "q2": {
                "question": self.q2.question,
                "answers": list(self.q2.answers),
            },
            "edges": [
                {
                    "c1_answer": edge.c1_answer,
                    "c2_answer": edge.c2_answer,
                    "relation": edge.relation.value,
                }
                for edge in self.edges
            ],
        }


# ---------------------------------------------------------------------------
# Prompt template loading (cached — loaded once per process)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _load_question_matching_template() -> dict[str, Any]:
    """Loads and caches the question matching prompt template from the package.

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
        prompt_file = package_files.joinpath("question_matching.json")
        raw = prompt_file.read_text(encoding="utf-8")
    except FileNotFoundError as err:
        raise FileNotFoundError(
            "question_matching.json not found in dzai.prompts package data. "
            "Ensure the package was installed with 'pip install -e .' or "
            "that 'prompts/*.json' is listed in package_data in setup.py."
        ) from err

    try:
        data: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as err:
        raise ValueError(
            f"Failed to parse dzai/prompts/question_matching.json: {err}"
        ) from err

    missing = required_keys - set(data.keys())
    if missing:
        raise ValueError(
            f"question_matching.json is missing required keys: {sorted(missing)}"
        )

    return data


# ---------------------------------------------------------------------------
# Private rendering helpers
# ---------------------------------------------------------------------------


def _format_answers(answers: tuple[str, ...]) -> str:
    """Formats answer options as a comma-separated quoted list.

    Parameters:
        answers: Tuple of answer option strings.

    Returns:
        Formatted string, e.g. ``'"Casa", "Apartamento"'``.
    """
    return ", ".join(f'"{a}"' for a in answers)


def _render_question_example(
    example: QuestionMatchExample,
    n: int,
    template: str,
) -> str:
    """Renders a single question matching example to the prompt string format.

    Parameters:
        example: The labeled example to render.
        n: The 1-based example number.
        template: The ``example_template`` string from the JSON config.

    Returns:
        Rendered example block as a string.

    Raises:
        ValueError: If the template contains an unknown placeholder key.
    """
    match_str = "SIM" if example.matched else "NÃO"
    try:
        return template.format_map(
            {
                "n": n,
                "q1_question": example.q1.question,
                "q1_answers": _format_answers(example.q1.answers),
                "q2_question": example.q2.question,
                "q2_answers": _format_answers(example.q2.answers),
                "match": match_str,
            }
        )
    except KeyError as err:
        raise ValueError(
            f"example_template contains unknown placeholder key {err}. "
            "Check dzai/prompts/question_matching.json."
        ) from err


def _render_question_examples(
    examples: list[QuestionMatchExample],
    template: str,
) -> str:
    """Renders all few-shot question matching examples into a single string.

    Parameters:
        examples: List of labeled examples to render.
        template: The ``example_template`` string from the JSON config.

    Returns:
        All examples joined by double newlines. Returns empty string if
        ``examples`` is empty (zero-shot mode).
    """
    return "\n\n".join(
        _render_question_example(ex, i, template)
        for i, ex in enumerate(examples, start=1)
    )


def _build_qm_system_message(
    examples: list[QuestionMatchExample],
    prompt: dict[str, Any],
) -> str:
    """Builds the question matching system message.

    Parameters:
        examples: Few-shot examples to inject (may be empty for zero-shot).
        prompt: Parsed prompt template dict.

    Returns:
        Complete system prompt string.

    Raises:
        ValueError: If template rendering fails due to unknown placeholders.
    """
    rendered = _render_question_examples(examples, prompt["example_template"])
    try:
        return prompt["system_template"].format_map({"examples": rendered})
    except KeyError as err:
        raise ValueError(
            f"system_template contains unknown placeholder key {err}. "
            "Check dzai/prompts/question_matching.json."
        ) from err


def _build_qm_user_message(
    q1: SurveyQuestion,
    q2: SurveyQuestion,
    prompt: dict[str, Any],
) -> str:
    """Builds the question matching user turn message.

    Parameters:
        q1: First survey question.
        q2: Second survey question.
        prompt: Parsed prompt template dict.

    Returns:
        Formatted user message string.

    Raises:
        ValueError: If template rendering fails due to unknown placeholders.
    """
    try:
        return prompt["user_template"].format_map(
            {
                "q1_question": q1.question,
                "q1_answers": _format_answers(q1.answers),
                "q2_question": q2.question,
                "q2_answers": _format_answers(q2.answers),
            }
        )
    except KeyError as err:
        raise ValueError(
            f"user_template contains unknown placeholder key {err}. "
            "Check dzai/prompts/question_matching.json."
        ) from err


def _parse_question_match(raw: str) -> bool:
    """Parses the LLM response for question matching to a boolean.

    Scans lines from the **bottom up** so that reasoning-model preamble
    is skipped in favour of the final answer line.

    Parameters:
        raw: Raw LLM response content (may be multi-line).

    Returns:
        True if the response indicates a match ("SIM"), False otherwise
        ("NÃO" or "NAO").

    Raises:
        ValueError: If neither "SIM" nor "NÃO"/"NAO" is found in any line.
    """
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    for line in reversed(lines):
        upper = line.upper()
        if upper in ("NÃO", "NAO"):
            return False
        if upper == "SIM":
            return True
    raise ValueError(
        f"Could not parse SIM/NÃO from LLM response: {raw!r}. "
        "Expected a line that is exactly 'SIM' or 'NÃO'."
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

#: Correction message sent when a question matching response cannot be parsed.
_QM_CORRECTION_MESSAGE: Final[str] = (
    'Sua resposta não estava no formato esperado. Responda APENAS com "SIM" ou "NÃO".'
)

#: Priority order for one-to-one matching: lower = better.
_RELATION_PRIORITY: Final[dict[HarmonizationRelation, int]] = {
    HarmonizationRelation.EQUAL: 0,
    HarmonizationRelation.SUBSET: 1,
    HarmonizationRelation.SUPERSET: 1,
    HarmonizationRelation.DIFFERENT: 2,  # never in input, included for completeness
}


def _apply_one_to_one_matching(edges: list[AnswerEdge]) -> list[AnswerEdge]:
    """Reduces a list of answer edges to a one-to-one matching.

    Each C1 answer is paired with at most one C2 answer and vice versa.
    Edges are selected greedily in priority order: EQUAL first, then
    SUBSET/SUPERSET. Within the same priority, original order is preserved.

    Parameters:
        edges: All non-DIFFERENT edges from the N×M comparison.

    Returns:
        Subset of edges forming a one-to-one matching.
    """
    sorted_edges = sorted(edges, key=lambda e: _RELATION_PRIORITY[e.relation])
    used_c1: set[str] = set()
    used_c2: set[str] = set()
    result: list[AnswerEdge] = []
    for edge in sorted_edges:
        if edge.c1_answer not in used_c1 and edge.c2_answer not in used_c2:
            result.append(edge)
            used_c1.add(edge.c1_answer)
            used_c2.add(edge.c2_answer)
    return result


@dataclasses.dataclass
class HarmonizationPipeline:
    """Orchestrates the full two-stage harmonization pipeline.

    Stage 2 — Question Matching: for each pair (Q1, Q2) from C1 × C2,
    queries the LLM with a binary YES/NO prompt to determine whether the
    two questions measure the same concept.

    Stage 4 — Answer Matching: for each matched question pair, queries
    the existing :class:`~dzai.tasks.harmonization.HarmonizationTask`
    for every combination of answers, collecting non-DIFFERENT edges.

    Stage 5 — Match Graph: assembles the edges into a :class:`MatchGraph`
    dict/JSON output.

    Attributes:
        provider: Any :class:`~dzai.providers.Provider` implementation.
        temperature: Sampling temperature forwarded to the provider.
        max_retries: Maximum number of correction retries when the LLM
            response cannot be parsed.
        think: Qwen3 thinking toggle. Set to False to disable thinking mode.

    SRP Compliance:
        This class orchestrates the pipeline stages. Prompt template loading
        is handled by :func:`_load_question_matching_template`; answer-level
        inference is delegated to :class:`HarmonizationTask`.
    """

    #: LLM provider used for inference.
    provider: Provider

    #: Sampling temperature (0.0 = deterministic).
    temperature: float = 0.0

    #: Maximum correction retries on unparseable responses (0 = no retries).
    max_retries: int = 1

    #: Max tokens budget per pair in answer batches. Forwarded to HarmonizationTask.
    max_tokens_per_pair: int = 300

    #: When True, stream answer tokens to stdout (opt-in debugging feature).
    stream: bool = False

    #: Qwen3 thinking toggle. None means the parameter is not sent (non-thinking
    #: models like llama3 ignore extra_body params they don't know). Set to False
    #: to disable thinking mode in Qwen3 models.
    think: bool | None = None

    def match_questions(
        self,
        c1: list[SurveyQuestion],
        c2: list[SurveyQuestion],
        examples: list[QuestionMatchExample] | None = None,
    ) -> list[QuestionMatch]:
        """Performs question-level matching across two collections (Stage 2).

        Makes O(|C1| × |C2|) LLM calls. Returns only pairs where the LLM
        responds "SIM" (same concept).

        Parameters:
            c1: Questions from collection 1.
            c2: Questions from collection 2.
            examples: Optional labeled few-shot examples. Pass ``None`` or
                an empty list for zero-shot mode.

        Returns:
            List of :class:`QuestionMatch` pairs where the LLM determined
            the questions measure the same concept.

        Raises:
            ValueError: If any LLM response cannot be parsed after all
                retries.
            ~dzai.providers.ProviderError: If any provider call fails.
        """
        if examples is None:
            examples = []

        prompt = _load_question_matching_template()
        system_content = _build_qm_system_message(examples, prompt)

        matches: list[QuestionMatch] = []
        for q1 in c1:
            for q2 in c2:
                is_match = self._query_question_match(q1, q2, system_content, prompt)
                if is_match:
                    matches.append(QuestionMatch(q1=q1, q2=q2))
        return matches

    def match_answers(
        self,
        match: QuestionMatch,
        examples: list[HarmonizationExample],
    ) -> MatchGraph:
        """Performs answer-level matching for a question pair (Stage 4).

        Sends all |A1| × |A2| pairs in a single batched LLM call via
        :meth:`~dzai.tasks.harmonization.HarmonizationTask.harmonize_batch`.
        DIFFERENT relations are excluded from the resulting graph.

        Parameters:
            match: A matched question pair from Stage 2.
            examples: Labeled few-shot examples for answer harmonization.

        Returns:
            A :class:`MatchGraph` containing all non-DIFFERENT answer edges.

        Raises:
            ValueError: If any harmonization response cannot be parsed.
            ~dzai.providers.ProviderError: If any provider call fails.
        """
        task = HarmonizationTask(
            provider=self.provider,
            temperature=self.temperature,
            max_retries=self.max_retries,
            max_tokens_per_pair=self.max_tokens_per_pair,
            stream=self.stream,
            think=self.think,
        )
        pairs = [
            (
                QuestionAnswerPair(question=match.q1.question, answer=a1),
                QuestionAnswerPair(question=match.q2.question, answer=a2),
            )
            for a1 in match.q1.answers
            for a2 in match.q2.answers
        ]
        batch_results = task.harmonize_batch(pairs, examples)
        edges: list[AnswerEdge] = []
        for (pair1, pair2), result in zip(pairs, batch_results):
            if result.relation != HarmonizationRelation.DIFFERENT:
                edges.append(
                    AnswerEdge(
                        c1_answer=pair1.answer,
                        c2_answer=pair2.answer,
                        relation=result.relation,
                    )
                )
        matched_edges = _apply_one_to_one_matching(edges)
        return MatchGraph(
            q1=match.q1,
            q2=match.q2,
            edges=tuple(matched_edges),
        )

    def run(
        self,
        c1: list[SurveyQuestion],
        c2: list[SurveyQuestion],
        answer_examples: list[HarmonizationExample],
        question_examples: list[QuestionMatchExample] | None = None,
    ) -> list[MatchGraph]:
        """Runs the full harmonization pipeline (Stages 2 → 4 → 5).

        Parameters:
            c1: Questions from collection 1.
            c2: Questions from collection 2.
            answer_examples: Labeled few-shot examples for answer matching
                (Stage 4).
            question_examples: Optional labeled few-shot examples for
                question matching (Stage 2).

        Returns:
            List of :class:`MatchGraph` objects, one per matched question
            pair.  Returns an empty list if no question pairs are matched.

        Raises:
            ValueError: If any LLM response cannot be parsed after all
                retries.
            ~dzai.providers.ProviderError: If any provider call fails.
        """
        matches = self.match_questions(c1, c2, question_examples)
        return [self.match_answers(m, answer_examples) for m in matches]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _query_question_match(
        self,
        q1: SurveyQuestion,
        q2: SurveyQuestion,
        system_content: str,
        prompt: dict[str, Any],
    ) -> bool:
        """Queries the LLM to determine if two questions measure the same concept.

        Parameters:
            q1: First survey question.
            q2: Second survey question.
            system_content: Pre-built system message string.
            prompt: Parsed prompt template dict.

        Returns:
            True if the LLM says "SIM", False if "NÃO".

        Raises:
            ValueError: If all retry attempts fail to produce a parseable
                response.
            ~dzai.providers.ProviderError: If the provider call fails.
        """
        user_content = _build_qm_user_message(q1, q2, prompt)
        messages: list[Message] = [
            Message(role="system", content=system_content),
            Message(role="user", content=user_content),
        ]
        last_raw = ""
        last_error: Exception | None = None
        for attempt in range(1 + self.max_retries):
            try:
                response: Response = self.provider.chat(
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=50,
                    think=self.think,
                )
                last_raw = response.content
                return _parse_question_match(last_raw)
            except ProviderError:
                # Provider errors (empty response, connection failure) should not
                # be retried with correction — re-raise immediately
                raise
            except ValueError as exc:
                last_raw = getattr(exc, "message", "") or last_raw
                last_error = exc
                if attempt < self.max_retries:
                    messages = [
                        *messages,
                        Message(role="assistant", content=last_raw),
                        Message(role="user", content=_QM_CORRECTION_MESSAGE),
                    ]

        raise ValueError(
            f"Could not parse SIM/NÃO after {1 + self.max_retries} "
            f"attempt(s). Last response: {last_raw!r}. "
            "Expected a line containing 'SIM' or 'NÃO'."
        )
