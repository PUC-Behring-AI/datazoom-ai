# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Tests for the harmonization task.

Covers:
    - File I/O loaders (load_pair, load_examples) — valid and invalid.
    - Prompt template loading via importlib.resources.
    - Relation parsing (_parse_relation) — all four relations + invalid.
    - Example rendering (_render_examples, _render_example).
    - Full harmonize() flow using a mock Provider (no real LLM calls).
    - Zero-shot warning when no examples are given.
    - CLI command wiring (harmonization command registered in click group).
"""

from __future__ import annotations

import json
import pathlib
import unittest.mock
import warnings
from typing import Any

import pytest

from dzai.tasks._loaders import load_examples, load_pair
from dzai.tasks.harmonization import (
    _build_system_message,
    _build_user_message,
    _CORRECTION_MESSAGE,
    _load_prompt_template,
    _parse_relation,
    _render_example,
    _render_examples,
    HarmonizationExample,
    HarmonizationRelation,
    HarmonizationResult,
    HarmonizationTask,
    QuestionAnswerPair,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def pair1() -> QuestionAnswerPair:
    """First question-answer pair used across tests."""
    return QuestionAnswerPair(
        question="Condição de ocupação",
        answer="Já pago (Próprio)",
    )


@pytest.fixture()
def pair2_equal() -> QuestionAnswerPair:
    """Pair whose answer is semantically equal to pair1."""
    return QuestionAnswerPair(
        question="ESTE DOMICÍLIO É",
        answer="PRÓPRIO - JÁ PAGO",
    )


@pytest.fixture()
def pair2_subset() -> QuestionAnswerPair:
    """Pair whose answer is a superset of pair1 (pair1 ⊆ pair2)."""
    return QuestionAnswerPair(
        question="ESTE DOMICÍLIO É",
        answer="JÁ PAGO, HERDADO OU GANHO (PRÓPRIO DE ALGUM MORADOR)",
    )


@pytest.fixture()
def example_equal(
    pair1: QuestionAnswerPair,
    pair2_equal: QuestionAnswerPair,
) -> HarmonizationExample:
    """A labeled EQUAL example."""
    return HarmonizationExample(
        pair1=pair1,
        pair2=pair2_equal,
        relation=HarmonizationRelation.EQUAL,
    )


@pytest.fixture()
def example_subset(
    pair1: QuestionAnswerPair,
    pair2_subset: QuestionAnswerPair,
) -> HarmonizationExample:
    """A labeled SUBSET example."""
    return HarmonizationExample(
        pair1=pair1,
        pair2=pair2_subset,
        relation=HarmonizationRelation.SUBSET,
    )


@pytest.fixture()
def mock_provider() -> unittest.mock.MagicMock:
    """A mock Provider that returns a configurable response."""
    from dzai.providers._base import Provider, Response

    provider = unittest.mock.MagicMock(spec=Provider)
    provider.chat.return_value = Response(
        content='"Já pago (Próprio)" \u2286 "JÁ PAGO, HERDADO OU GANHO"',
        model="mock-model",
        provider="mock",
    )
    return provider


# ---------------------------------------------------------------------------
# Prompt template loading
# ---------------------------------------------------------------------------


class TestPromptTemplateLoading:
    """Tests for _load_prompt_template and importlib.resources integration."""

    def test_loads_successfully(self) -> None:
        """Template loads without raising exceptions."""
        template = _load_prompt_template()
        assert isinstance(template, dict)

    def test_has_required_keys(self) -> None:
        """Loaded template contains all three required keys."""
        template = _load_prompt_template()
        assert "system_template" in template
        assert "example_template" in template
        assert "user_template" in template

    def test_templates_are_strings(self) -> None:
        """All template values are non-empty strings."""
        template = _load_prompt_template()
        for key in ("system_template", "example_template", "user_template"):
            assert isinstance(template[key], str)
            assert len(template[key]) > 0, f"'{key}' must not be empty"

    def test_system_template_has_examples_placeholder(self) -> None:
        """system_template contains the {examples} placeholder."""
        template = _load_prompt_template()
        assert "{examples}" in template["system_template"]

    def test_lru_cache_returns_same_object(self) -> None:
        """Repeated calls return the same cached dict instance."""
        t1 = _load_prompt_template()
        t2 = _load_prompt_template()
        assert t1 is t2


# ---------------------------------------------------------------------------
# Relation parsing
# ---------------------------------------------------------------------------


class TestParseRelation:
    """Tests for _parse_relation."""

    def test_equal(self) -> None:
        """Detects EQUAL from a response containing '='."""
        assert _parse_relation('"A" = "B"') == HarmonizationRelation.EQUAL

    def test_subset(self) -> None:
        """Detects SUBSET from a response containing '⊆' (U+2286)."""
        rel = _parse_relation('"A" \u2286 "B"')
        assert rel == HarmonizationRelation.SUBSET

    def test_superset(self) -> None:
        """Detects SUPERSET from a response containing '⊇' (U+2287)."""
        rel = _parse_relation('"A" \u2287 "B"')
        assert rel == HarmonizationRelation.SUPERSET

    def test_different(self) -> None:
        """Detects DIFFERENT from a response containing '≠' (U+2260)."""
        rel = _parse_relation('"A" \u2260 "B"')
        assert rel == HarmonizationRelation.DIFFERENT

    def test_subset_not_confused_with_equal(self) -> None:
        """⊆ in the response is not misclassified as EQUAL."""
        # U+2286 does NOT contain U+003D as a byte substring in UTF-8
        # but this test guards against any future encoding confusion.
        result = _parse_relation('"A" \u2286 "B"')
        assert result == HarmonizationRelation.SUBSET
        assert result != HarmonizationRelation.EQUAL

    def test_invalid_raises_value_error(self) -> None:
        """Raises ValueError when the LLM returns an unrecognised response."""
        with pytest.raises(ValueError, match="Could not parse"):
            _parse_relation("I am not sure about the relationship.")

    def test_empty_string_raises_value_error(self) -> None:
        """Empty string raises ValueError."""
        with pytest.raises(ValueError):
            _parse_relation("")

    def test_ignores_reasoning_preamble(self) -> None:
        """Lines above the answer line are ignored even if they contain '='."""
        # The preamble mentions '=' in a sentence but the answer is SUBSET.
        raw = (
            "Analisando as respostas, R1 = texto diferente de R2.\n"
            '"Alvenaria" \u2286 "ALVENARIA COM REVESTIMENTO"'
        )
        assert _parse_relation(raw) == HarmonizationRelation.SUBSET

    def test_cot_think_block_does_not_pollute_result(self) -> None:
        """Symbol inside <think> block is not used when answer line exists."""
        # DeepSeek-R1 style: reasoning block before the structured answer.
        raw = (
            "<think>\n"
            "Vou comparar... talvez R1 \u2286 R2 ou R1 = R2?\n"
            "</think>\n"
            '"Próprio" = "PRÓPRIO"'
        )
        # Answer line has '=' → EQUAL, not SUBSET from the think block.
        assert _parse_relation(raw) == HarmonizationRelation.EQUAL

    def test_answer_on_last_line_wins(self) -> None:
        """Bottom-up scan returns the symbol from the last non-empty line."""
        raw = 'Some chatty preamble\n"A" \u2287 "B"'
        assert _parse_relation(raw) == HarmonizationRelation.SUPERSET


# ---------------------------------------------------------------------------
# Example rendering
# ---------------------------------------------------------------------------


class TestRenderExample:
    """Tests for _render_example and _render_examples."""

    def test_render_single_example_equal(
        self,
        example_equal: HarmonizationExample,
    ) -> None:
        """Single EQUAL example renders the '=' symbol."""
        template = _load_prompt_template()
        rendered = _render_example(
            example_equal, n=1, template=template["example_template"]
        )
        assert "=" in rendered
        assert "Já pago (Próprio)" in rendered
        assert "PRÓPRIO - JÁ PAGO" in rendered
        assert "Exemplo 1" in rendered

    def test_render_single_example_subset(
        self,
        example_subset: HarmonizationExample,
    ) -> None:
        """Single SUBSET example renders the '⊆' symbol."""
        template = _load_prompt_template()
        rendered = _render_example(
            example_subset, n=2, template=template["example_template"]
        )
        assert "\u2286" in rendered
        assert "Exemplo 2" in rendered

    def test_render_examples_multiple(
        self,
        example_equal: HarmonizationExample,
        example_subset: HarmonizationExample,
    ) -> None:
        """Multiple examples are joined and numbered sequentially."""
        template = _load_prompt_template()
        rendered = _render_examples(
            [example_equal, example_subset],
            template["example_template"],
        )
        assert "Exemplo 1" in rendered
        assert "Exemplo 2" in rendered

    def test_render_examples_empty_returns_empty_string(self) -> None:
        """Empty examples list produces an empty string (zero-shot mode)."""
        template = _load_prompt_template()
        rendered = _render_examples([], template["example_template"])
        assert rendered == ""


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------


class TestMessageConstruction:
    """Tests for _build_system_message and _build_user_message."""

    def test_system_message_contains_rendered_examples(
        self,
        example_equal: HarmonizationExample,
    ) -> None:
        """System message embeds the rendered example block."""
        template = _load_prompt_template()
        system = _build_system_message([example_equal], template)
        assert "Já pago (Próprio)" in system
        assert "PRÓPRIO - JÁ PAGO" in system

    def test_system_message_zero_shot_no_examples_text(self) -> None:
        """Zero-shot system message still contains the task instructions."""
        template = _load_prompt_template()
        system = _build_system_message([], template)
        # Task instructions must still be present even without examples
        assert "cientista de dados" in system

    def test_user_message_contains_answers(
        self,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
    ) -> None:
        """User message contains both answers."""
        template = _load_prompt_template()
        user = _build_user_message(pair1, pair2_equal, template)
        assert pair1.answer in user
        assert pair2_equal.answer in user

    def test_user_message_contains_questions(
        self,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
    ) -> None:
        """User message contains both questions."""
        template = _load_prompt_template()
        user = _build_user_message(pair1, pair2_equal, template)
        assert pair1.question in user
        assert pair2_equal.question in user


# ---------------------------------------------------------------------------
# HarmonizationTask — full flow with mock provider
# ---------------------------------------------------------------------------


class TestHarmonizationTask:
    """Tests for HarmonizationTask.harmonize() using a mock provider."""

    def test_harmonize_returns_result(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_subset: QuestionAnswerPair,
        example_equal: HarmonizationExample,
    ) -> None:
        """harmonize() returns a HarmonizationResult with parsed relation."""
        task = HarmonizationTask(provider=mock_provider)
        result = task.harmonize(pair1, pair2_subset, [example_equal])
        assert isinstance(result, HarmonizationResult)
        assert result.relation == HarmonizationRelation.SUBSET

    def test_harmonize_calls_provider_chat(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
        example_equal: HarmonizationExample,
    ) -> None:
        """harmonize() calls provider.chat() exactly once."""
        task = HarmonizationTask(provider=mock_provider)
        task.harmonize(pair1, pair2_equal, [example_equal])
        mock_provider.chat.assert_called_once()

    def test_harmonize_passes_temperature(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
    ) -> None:
        """Temperature is forwarded to provider.chat()."""
        task = HarmonizationTask(provider=mock_provider, temperature=0.7)
        task.harmonize(pair1, pair2_equal, [])
        call_kwargs = mock_provider.chat.call_args[1]
        assert call_kwargs.get("temperature") == 0.7

    def test_harmonize_zero_shot_emits_warning(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
    ) -> None:
        """harmonize() with no examples emits a UserWarning."""
        task = HarmonizationTask(provider=mock_provider)
        mock_provider.chat.return_value = unittest.mock.MagicMock(
            content='"A" = "B"'
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            task.harmonize(pair1, pair2_equal, [])
        assert len(caught) == 1
        assert "zero-shot" in str(caught[0].message).lower()

    def test_harmonize_invalid_response_raises_value_error(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
        example_equal: HarmonizationExample,
    ) -> None:
        """harmonize() raises ValueError if LLM returns unparseable."""
        mock_provider.chat.return_value = unittest.mock.MagicMock(
            content="I cannot determine the relationship."
        )
        task = HarmonizationTask(provider=mock_provider)
        with pytest.raises(ValueError, match="Could not parse"):
            task.harmonize(pair1, pair2_equal, [example_equal])

    def test_harmonize_raw_response_preserved(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_subset: QuestionAnswerPair,
        example_equal: HarmonizationExample,
    ) -> None:
        """raw_response in result matches the unmodified provider."""
        expected_raw = '"Já pago (Próprio)" \u2286 "JÁ PAGO ..."'
        mock_provider.chat.return_value = unittest.mock.MagicMock(
            content=expected_raw
        )
        task = HarmonizationTask(provider=mock_provider)
        result = task.harmonize(pair1, pair2_subset, [example_equal])
        assert result.raw_response == expected_raw

    # ------------------------------------------------------------------
    # Retry tests
    # ------------------------------------------------------------------

    def test_harmonize_retries_on_bad_response(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
        example_equal: HarmonizationExample,
    ) -> None:
        """harmonize() retries once and returns the corrected response."""
        from dzai.providers._base import Response

        bad = Response(content='"Já pago (Próprio)"', model="m", provider="p")
        good = Response(
            content='"Já pago (Próprio)" = "PRÓPRIO - JÁ PAGO"',
            model="m",
            provider="p",
        )
        mock_provider.chat.side_effect = [bad, good]
        task = HarmonizationTask(provider=mock_provider, max_retries=1)
        result = task.harmonize(pair1, pair2_equal, [example_equal])

        assert result.relation == HarmonizationRelation.EQUAL
        assert mock_provider.chat.call_count == 2

    def test_harmonize_retry_sends_correction_message(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
        example_equal: HarmonizationExample,
    ) -> None:
        """On retry, the correction message appears in the second call."""
        from dzai.providers._base import Message, Response

        bad = Response(content='"Próprio"', model="m", provider="p")
        good = Response(
            content='"Próprio" = "PRÓPRIO"',
            model="m",
            provider="p",
        )
        mock_provider.chat.side_effect = [bad, good]
        task = HarmonizationTask(provider=mock_provider, max_retries=1)
        task.harmonize(pair1, pair2_equal, [example_equal])

        # Second call's messages must end with the correction user turn.
        second_call_messages = (
            mock_provider.chat.call_args_list[1][1]["messages"]
        )
        last_msg: Message = second_call_messages[-1]
        assert last_msg.role == "user"
        assert last_msg.content == _CORRECTION_MESSAGE

    def test_harmonize_exhausts_retries_raises(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
        example_equal: HarmonizationExample,
    ) -> None:
        """ValueError is raised after 1 + max_retries failed attempts."""
        from dzai.providers._base import Response

        bad = Response(content='"Próprio"', model="m", provider="p")
        mock_provider.chat.return_value = bad
        task = HarmonizationTask(provider=mock_provider, max_retries=2)

        with pytest.raises(ValueError, match="Could not parse"):
            task.harmonize(pair1, pair2_equal, [example_equal])

        # 1 initial + 2 retries = 3 total provider calls.
        assert mock_provider.chat.call_count == 3

    def test_harmonize_max_retries_zero_raises_immediately(
        self,
        mock_provider: unittest.mock.MagicMock,
        pair1: QuestionAnswerPair,
        pair2_equal: QuestionAnswerPair,
        example_equal: HarmonizationExample,
    ) -> None:
        """With max_retries=0, ValueError is raised after exactly one call."""
        from dzai.providers._base import Response

        bad = Response(content='"Próprio"', model="m", provider="p")
        mock_provider.chat.return_value = bad
        task = HarmonizationTask(provider=mock_provider, max_retries=0)

        with pytest.raises(ValueError, match="Could not parse"):
            task.harmonize(pair1, pair2_equal, [example_equal])

        mock_provider.chat.assert_called_once()


# ---------------------------------------------------------------------------
# load_pair — valid and invalid inputs
# ---------------------------------------------------------------------------


class TestLoadPair:
    """Tests for dzai.tasks._loaders.load_pair."""

    def test_valid_json(self, tmp_path: pathlib.Path) -> None:
        """Loads a well-formed pair file."""
        f = tmp_path / "q.json"
        f.write_text(
            json.dumps({"question": "Condição?", "answer": "Próprio"}),
            encoding="utf-8",
        )
        pair = load_pair(f)
        assert pair.question == "Condição?"
        assert pair.answer == "Próprio"

    def test_any_extension_accepted(self, tmp_path: pathlib.Path) -> None:
        """File extension is irrelevant — only JSON content matters."""
        f = tmp_path / "pair.txt"
        f.write_text(
            json.dumps({"question": "Q?", "answer": "A"}),
            encoding="utf-8",
        )
        pair = load_pair(f)
        assert pair.question == "Q?"

    def test_file_not_found(self, tmp_path: pathlib.Path) -> None:
        """Raises FileNotFoundError for a non-existent path."""
        with pytest.raises(FileNotFoundError, match="not found"):
            load_pair(tmp_path / "ghost.json")

    def test_invalid_json(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError for a file with malformed JSON."""
        f = tmp_path / "bad.json"
        f.write_text("not json at all", encoding="utf-8")
        with pytest.raises(ValueError, match="not valid JSON"):
            load_pair(f)

    def test_missing_question_key(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when 'question' key is absent."""
        f = tmp_path / "q.json"
        f.write_text(json.dumps({"answer": "Only answer"}), encoding="utf-8")
        with pytest.raises(ValueError, match="'question'"):
            load_pair(f)

    def test_missing_answer_key(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when 'answer' key is absent."""
        f = tmp_path / "q.json"
        f.write_text(
            json.dumps({"question": "Only question"}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="'answer'"):
            load_pair(f)

    def test_not_a_dict(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when file contains array instead of object."""
        f = tmp_path / "q.json"
        f.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
        with pytest.raises(ValueError, match="expected a JSON object"):
            load_pair(f)

    def test_non_string_answer(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when 'answer' is not a string."""
        f = tmp_path / "q.json"
        f.write_text(
            json.dumps({"question": "Q?", "answer": 42}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="'answer' must be a string"):
            load_pair(f)


# ---------------------------------------------------------------------------
# load_examples — valid and invalid inputs
# ---------------------------------------------------------------------------


class TestLoadExamples:
    """Tests for dzai.tasks._loaders.load_examples."""

    def _write_examples(
        self,
        tmp_path: pathlib.Path,
        data: list[Any],
    ) -> pathlib.Path:
        f = tmp_path / "examples.json"
        f.write_text(json.dumps(data), encoding="utf-8")
        return f

    def test_valid_examples(self, tmp_path: pathlib.Path) -> None:
        """Loads a well-formed examples file with multiple entries."""
        data = [
            {
                "pair1": {"question": "P1", "answer": "R1"},
                "pair2": {"question": "P2", "answer": "R2"},
                "relation": "equal",
            },
            {
                "pair1": {"question": "P3", "answer": "R3"},
                "pair2": {"question": "P4", "answer": "R4"},
                "relation": "subset",
            },
        ]
        examples = load_examples(self._write_examples(tmp_path, data))
        assert len(examples) == 2
        assert examples[0].relation == HarmonizationRelation.EQUAL
        assert examples[1].relation == HarmonizationRelation.SUBSET

    def test_all_four_relations(self, tmp_path: pathlib.Path) -> None:
        """All four relation values are accepted."""
        for rel in ("equal", "subset", "superset", "different"):
            data = [
                {
                    "pair1": {"question": "Q", "answer": "A"},
                    "pair2": {"question": "Q2", "answer": "B"},
                    "relation": rel,
                }
            ]
            examples = load_examples(self._write_examples(tmp_path, data))
            rel_enum = HarmonizationRelation(rel)
            assert examples[0].relation == rel_enum

    def test_empty_array_returns_empty_list(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        """Empty JSON array is accepted (zero-shot mode support)."""
        f = tmp_path / "empty.json"
        f.write_text("[]", encoding="utf-8")
        examples = load_examples(f)
        assert examples == []

    def test_file_not_found(self, tmp_path: pathlib.Path) -> None:
        """Raises FileNotFoundError for a non-existent path."""
        with pytest.raises(FileNotFoundError):
            load_examples(tmp_path / "ghost.json")

    def test_top_level_not_array(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when top-level JSON value is not array."""
        f = tmp_path / "bad.json"
        f.write_text(json.dumps({"not": "an array"}), encoding="utf-8")
        with pytest.raises(ValueError, match="expected a JSON array"):
            load_examples(f)

    def test_missing_relation_key(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when 'relation' is absent from entry."""
        data = [
            {
                "pair1": {"question": "Q", "answer": "A"},
                "pair2": {"question": "Q2", "answer": "B"},
            }
        ]
        with pytest.raises(ValueError, match="'relation'"):
            load_examples(self._write_examples(tmp_path, data))

    def test_unknown_relation_value(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError for an unrecognised relation string."""
        data = [
            {
                "pair1": {"question": "Q", "answer": "A"},
                "pair2": {"question": "Q2", "answer": "B"},
                "relation": "contains",
            }
        ]
        with pytest.raises(ValueError, match="unknown relation 'contains'"):
            load_examples(self._write_examples(tmp_path, data))

    def test_error_message_includes_index(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        """Error has zero-based index of failing entry."""
        data = [
            {
                "pair1": {"question": "Q", "answer": "A"},
                "pair2": {"question": "Q2", "answer": "B"},
                "relation": "equal",
            },
            {
                "pair1": {"question": "Q", "answer": "A"},
                "pair2": {"question": "Q2", "answer": "B"},
                "relation": "invalid!",
            },
        ]
        with pytest.raises(ValueError, match=r"\[1\]"):
            load_examples(self._write_examples(tmp_path, data))
