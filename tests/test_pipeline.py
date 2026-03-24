# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Tests for the harmonization pipeline.

Covers:
    - Domain types: SurveyQuestion, QuestionMatchExample, QuestionMatch,
      AnswerEdge, MatchGraph.to_dict().
    - Prompt template loading (_load_question_matching_template).
    - _parse_question_match: YES/NO parsing bottom-up, preamble robustness.
    - _build_qm_system_message, _build_qm_user_message rendering.
    - match_questions() with mock provider.
    - match_answers() reusing HarmonizationTask logic (mock provider).
    - run() full pipeline integration with mock provider.
    - load_collection() loader: valid and invalid inputs.
"""

from __future__ import annotations

import json
import pathlib
import unittest.mock

import pytest

from dzai.providers._base import Provider, Response
from dzai.tasks._loaders import load_collection
from dzai.tasks.harmonization import (
    HarmonizationExample,
    HarmonizationRelation,
    QuestionAnswerPair,
)
from dzai.tasks.pipeline import (
    _apply_one_to_one_matching,
    _build_qm_system_message,
    _build_qm_user_message,
    _load_question_matching_template,
    _parse_question_match,
    _QM_CORRECTION_MESSAGE,
    AnswerEdge,
    HarmonizationPipeline,
    MatchGraph,
    QuestionMatch,
    QuestionMatchExample,
    SurveyQuestion,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def q_housing_type() -> SurveyQuestion:
    """A housing type question from collection 1."""
    return SurveyQuestion(
        question="TIPO DE DOMICÍLIO",
        answers=("Casa", "Apartamento"),
    )


@pytest.fixture()
def q_dwelling_species() -> SurveyQuestion:
    """A dwelling species question from collection 2 (same concept)."""
    return SurveyQuestion(
        question="ESPÉCIE DO DOMICÍLIO",
        answers=("Casa", "Apartamento", "Cortiço"),
    )


@pytest.fixture()
def q_unrelated() -> SurveyQuestion:
    """An unrelated question (different concept)."""
    return SurveyQuestion(
        question="SEXO DO RESPONSÁVEL",
        answers=("Masculino", "Feminino"),
    )


@pytest.fixture()
def answer_example_equal() -> HarmonizationExample:
    """A labeled EQUAL answer harmonization example."""
    return HarmonizationExample(
        pair1=QuestionAnswerPair("TIPO", "Casa"),
        pair2=QuestionAnswerPair("ESPÉCIE", "Casa"),
        relation=HarmonizationRelation.EQUAL,
    )


@pytest.fixture()
def mock_provider() -> unittest.mock.MagicMock:
    """A mock Provider with a configurable chat return value."""
    provider = unittest.mock.MagicMock(spec=Provider)
    provider.chat.return_value = Response(
        content="SIM",
        model="mock-model",
        provider="mock",
    )
    return provider


# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------


class TestSurveyQuestion:
    """Tests for the SurveyQuestion dataclass."""

    def test_frozen(self) -> None:
        """SurveyQuestion is immutable."""
        q = SurveyQuestion("TIPO", ("Casa",))
        with pytest.raises(Exception):
            q.question = "other"  # type: ignore[misc]

    def test_hashable(self) -> None:
        """SurveyQuestion can be used in sets and as dict keys."""
        q = SurveyQuestion("TIPO", ("Casa", "Apartamento"))
        assert hash(q) == hash(SurveyQuestion("TIPO", ("Casa", "Apartamento")))
        s = {q}
        assert q in s

    def test_answers_is_tuple(self) -> None:
        """answers attribute is a tuple."""
        q = SurveyQuestion("Q", ("A", "B"))
        assert isinstance(q.answers, tuple)


class TestQuestionMatch:
    """Tests for the QuestionMatch dataclass."""

    def test_frozen(self, q_housing_type: SurveyQuestion) -> None:
        """QuestionMatch is immutable."""
        m = QuestionMatch(q1=q_housing_type, q2=q_housing_type)
        with pytest.raises(Exception):
            m.q1 = q_housing_type  # type: ignore[misc]


class TestAnswerEdge:
    """Tests for the AnswerEdge dataclass."""

    def test_fields(self) -> None:
        """AnswerEdge stores all three fields correctly."""
        edge = AnswerEdge("Casa", "Casa", HarmonizationRelation.EQUAL)
        assert edge.c1_answer == "Casa"
        assert edge.c2_answer == "Casa"
        assert edge.relation == HarmonizationRelation.EQUAL

    def test_frozen(self) -> None:
        """AnswerEdge is immutable."""
        edge = AnswerEdge("A", "B", HarmonizationRelation.SUBSET)
        with pytest.raises(Exception):
            edge.c1_answer = "X"  # type: ignore[misc]


class TestMatchGraph:
    """Tests for MatchGraph.to_dict()."""

    def test_to_dict_structure(
        self,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """to_dict() returns the expected top-level keys."""
        graph = MatchGraph(
            q1=q_housing_type,
            q2=q_dwelling_species,
            edges=(
                AnswerEdge("Casa", "Casa", HarmonizationRelation.EQUAL),
            ),
        )
        d = graph.to_dict()
        assert set(d.keys()) == {"q1", "q2", "edges"}

    def test_to_dict_questions(
        self,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """to_dict() serializes both questions with question and answers keys."""
        graph = MatchGraph(q1=q_housing_type, q2=q_dwelling_species, edges=())
        d = graph.to_dict()
        assert d["q1"]["question"] == "TIPO DE DOMICÍLIO"
        assert d["q1"]["answers"] == ["Casa", "Apartamento"]
        assert d["q2"]["question"] == "ESPÉCIE DO DOMICÍLIO"

    def test_to_dict_edges(
        self,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """to_dict() serializes edges with string relation values."""
        edges = (
            AnswerEdge("Casa", "Casa", HarmonizationRelation.EQUAL),
            AnswerEdge("Apartamento", "Apartamento", HarmonizationRelation.SUBSET),
        )
        graph = MatchGraph(q1=q_housing_type, q2=q_dwelling_species, edges=edges)
        d = graph.to_dict()
        assert len(d["edges"]) == 2
        assert d["edges"][0] == {
            "c1_answer": "Casa",
            "c2_answer": "Casa",
            "relation": "equal",
        }
        assert d["edges"][1]["relation"] == "subset"

    def test_to_dict_empty_edges(
        self,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """to_dict() with no edges returns empty list."""
        graph = MatchGraph(q1=q_housing_type, q2=q_dwelling_species, edges=())
        assert graph.to_dict()["edges"] == []

    def test_to_dict_is_json_serializable(
        self,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """to_dict() output can be round-tripped through json.dumps/loads."""
        graph = MatchGraph(
            q1=q_housing_type,
            q2=q_dwelling_species,
            edges=(AnswerEdge("Casa", "Casa", HarmonizationRelation.EQUAL),),
        )
        serialized = json.dumps(graph.to_dict())
        restored = json.loads(serialized)
        assert restored["q1"]["question"] == "TIPO DE DOMICÍLIO"
        assert restored["edges"][0]["relation"] == "equal"


# ---------------------------------------------------------------------------
# Prompt template loading
# ---------------------------------------------------------------------------


class TestQuestionMatchingTemplateLoading:
    """Tests for _load_question_matching_template."""

    def test_loads_successfully(self) -> None:
        """Template loads without raising exceptions."""
        template = _load_question_matching_template()
        assert isinstance(template, dict)

    def test_has_required_keys(self) -> None:
        """Loaded template contains all three required keys."""
        template = _load_question_matching_template()
        assert "system_template" in template
        assert "example_template" in template
        assert "user_template" in template

    def test_system_template_has_examples_placeholder(self) -> None:
        """system_template contains the {examples} placeholder."""
        template = _load_question_matching_template()
        assert "{examples}" in template["system_template"]

    def test_lru_cache_returns_same_object(self) -> None:
        """Repeated calls return the same cached dict instance."""
        t1 = _load_question_matching_template()
        t2 = _load_question_matching_template()
        assert t1 is t2


# ---------------------------------------------------------------------------
# _parse_question_match
# ---------------------------------------------------------------------------


class TestParseQuestionMatch:
    """Tests for _parse_question_match."""

    def test_sim_returns_true(self) -> None:
        """'SIM' response returns True."""
        assert _parse_question_match("SIM") is True

    def test_nao_returns_false(self) -> None:
        """'NÃO' response returns False."""
        assert _parse_question_match("NÃO") is False

    def test_nao_ascii_returns_false(self) -> None:
        """'NAO' (ASCII fallback) response returns False."""
        assert _parse_question_match("NAO") is False

    def test_case_insensitive_sim(self) -> None:
        """'sim' (lowercase) returns True."""
        assert _parse_question_match("sim") is True

    def test_case_insensitive_nao(self) -> None:
        """'não' (lowercase) returns False."""
        assert _parse_question_match("não") is False

    def test_preamble_ignored_sim(self) -> None:
        """Lines above the answer are ignored; last SIM wins."""
        raw = (
            "Analisando as duas perguntas, elas parecem relacionadas.\n"
            "SIM"
        )
        assert _parse_question_match(raw) is True

    def test_preamble_ignored_nao(self) -> None:
        """Lines above the answer are ignored; last NÃO wins."""
        raw = (
            "As perguntas medem conceitos distintos.\n"
            "NÃO"
        )
        assert _parse_question_match(raw) is False

    def test_nao_wins_over_preamble_sim(self) -> None:
        """Answer on the last line wins even if preamble contains 'SIM'."""
        raw = (
            "Há uma possibilidade de SIM, mas verificando melhor...\n"
            "NÃO"
        )
        assert _parse_question_match(raw) is False

    def test_invalid_raises_value_error(self) -> None:
        """Raises ValueError when response has neither SIM nor NÃO."""
        with pytest.raises(ValueError, match="Could not parse"):
            _parse_question_match("Não sei responder.")

    def test_empty_string_raises_value_error(self) -> None:
        """Empty string raises ValueError."""
        with pytest.raises(ValueError):
            _parse_question_match("")


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------


class TestQMMessageConstruction:
    """Tests for _build_qm_system_message and _build_qm_user_message."""

    def test_system_message_contains_sim_nao(self) -> None:
        """System message instructs the model to respond with SIM or NÃO."""
        template = _load_question_matching_template()
        system = _build_qm_system_message([], template)
        upper = system.upper()
        assert "SIM" in upper
        assert "NÃO" in upper or "NAO" in upper

    def test_system_message_with_example_includes_questions(
        self,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """System message embeds the rendered example content."""
        ex = QuestionMatchExample(
            q1=q_housing_type,
            q2=q_dwelling_species,
            matched=True,
        )
        template = _load_question_matching_template()
        system = _build_qm_system_message([ex], template)
        assert "TIPO DE DOMICÍLIO" in system
        assert "ESPÉCIE DO DOMICÍLIO" in system
        assert "SIM" in system

    def test_user_message_contains_question_texts(
        self,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """User message contains both question texts."""
        template = _load_question_matching_template()
        user = _build_qm_user_message(q_housing_type, q_dwelling_species, template)
        assert "TIPO DE DOMICÍLIO" in user
        assert "ESPÉCIE DO DOMICÍLIO" in user

    def test_user_message_contains_answers(
        self,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """User message contains answer options from both questions."""
        template = _load_question_matching_template()
        user = _build_qm_user_message(q_housing_type, q_dwelling_species, template)
        assert "Casa" in user
        assert "Apartamento" in user


# ---------------------------------------------------------------------------
# match_questions
# ---------------------------------------------------------------------------


class TestMatchQuestions:
    """Tests for HarmonizationPipeline.match_questions() with mock provider."""

    def test_returns_matched_pairs_only(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
        q_unrelated: SurveyQuestion,
    ) -> None:
        """Only pairs where LLM returns SIM appear in results."""
        # First call (housing_type vs dwelling_species) → SIM
        # Second call (housing_type vs unrelated) → NÃO
        mock_provider.chat.side_effect = [
            Response(content="SIM", model="m", provider="p"),
            Response(content="NÃO", model="m", provider="p"),
        ]
        pipeline = HarmonizationPipeline(provider=mock_provider)
        matches = pipeline.match_questions(
            [q_housing_type],
            [q_dwelling_species, q_unrelated],
        )
        assert len(matches) == 1
        assert matches[0].q1 == q_housing_type
        assert matches[0].q2 == q_dwelling_species

    def test_empty_collections_return_empty(
        self,
        mock_provider: unittest.mock.MagicMock,
    ) -> None:
        """Empty collections produce no matches."""
        pipeline = HarmonizationPipeline(provider=mock_provider)
        assert pipeline.match_questions([], []) == []
        mock_provider.chat.assert_not_called()

    def test_calls_provider_for_each_pair(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
        q_unrelated: SurveyQuestion,
    ) -> None:
        """Provider is called once per C1 × C2 pair."""
        mock_provider.chat.return_value = Response(
            content="NÃO", model="m", provider="p"
        )
        pipeline = HarmonizationPipeline(provider=mock_provider)
        pipeline.match_questions(
            [q_housing_type],
            [q_dwelling_species, q_unrelated],
        )
        assert mock_provider.chat.call_count == 2

    def test_passes_temperature_to_provider(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """Temperature is forwarded to provider.chat()."""
        pipeline = HarmonizationPipeline(provider=mock_provider, temperature=0.5)
        pipeline.match_questions([q_housing_type], [q_dwelling_species])
        call_kwargs = mock_provider.chat.call_args[1]
        assert call_kwargs.get("temperature") == 0.5

    def test_retries_on_bad_response(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """Retries once on unparseable response and returns corrected result."""
        mock_provider.chat.side_effect = [
            Response(content="Não tenho certeza", model="m", provider="p"),
            Response(content="SIM", model="m", provider="p"),
        ]
        pipeline = HarmonizationPipeline(provider=mock_provider, max_retries=1)
        matches = pipeline.match_questions([q_housing_type], [q_dwelling_species])
        assert len(matches) == 1
        assert mock_provider.chat.call_count == 2

    def test_retry_sends_correction_message(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """On retry, the correction message appears in the second call."""
        from dzai.providers._base import Message

        mock_provider.chat.side_effect = [
            Response(content="Talvez...", model="m", provider="p"),
            Response(content="NÃO", model="m", provider="p"),
        ]
        pipeline = HarmonizationPipeline(provider=mock_provider, max_retries=1)
        pipeline.match_questions([q_housing_type], [q_dwelling_species])

        second_messages = mock_provider.chat.call_args_list[1][1]["messages"]
        last_msg: Message = second_messages[-1]
        assert last_msg.role == "user"
        assert last_msg.content == _QM_CORRECTION_MESSAGE

    def test_exhausted_retries_raises(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
    ) -> None:
        """ValueError raised after all retries fail."""
        mock_provider.chat.return_value = Response(
            content="Não sei", model="m", provider="p"
        )
        pipeline = HarmonizationPipeline(provider=mock_provider, max_retries=1)
        with pytest.raises(ValueError, match="Could not parse"):
            pipeline.match_questions([q_housing_type], [q_dwelling_species])


# ---------------------------------------------------------------------------
# match_answers
# ---------------------------------------------------------------------------


class TestMatchAnswers:
    """Tests for HarmonizationPipeline.match_answers() with mock provider."""

    def test_returns_match_graph(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
        answer_example_equal: HarmonizationExample,
    ) -> None:
        """match_answers() returns a MatchGraph."""
        # Casa = Casa (EQUAL), Casa ≠ Apartamento, Casa ≠ Cortiço
        # Apartamento ≠ Casa, Apartamento = Apartamento (EQUAL), Apartamento ≠ Cortiço
        responses = [
            Response(content='"Casa" = "Casa"', model="m", provider="p"),
            Response(content='"Casa" \u2260 "Apartamento"', model="m", provider="p"),
            Response(content='"Casa" \u2260 "Cortiço"', model="m", provider="p"),
            Response(content='"Apartamento" \u2260 "Casa"', model="m", provider="p"),
            Response(
                content='"Apartamento" = "Apartamento"', model="m", provider="p"
            ),
            Response(
                content='"Apartamento" \u2260 "Cortiço"', model="m", provider="p"
            ),
        ]
        mock_provider.chat.side_effect = responses

        pipeline = HarmonizationPipeline(provider=mock_provider)
        qmatch = QuestionMatch(q1=q_housing_type, q2=q_dwelling_species)
        graph = pipeline.match_answers(qmatch, [answer_example_equal])

        assert isinstance(graph, MatchGraph)
        assert graph.q1 == q_housing_type
        assert graph.q2 == q_dwelling_species

    def test_different_edges_excluded(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
        answer_example_equal: HarmonizationExample,
    ) -> None:
        """DIFFERENT relations are excluded from the graph edges."""
        # All answers are different
        mock_provider.chat.return_value = Response(
            content='"A" \u2260 "B"', model="m", provider="p"
        )
        pipeline = HarmonizationPipeline(provider=mock_provider)
        qmatch = QuestionMatch(q1=q_housing_type, q2=q_dwelling_species)
        graph = pipeline.match_answers(qmatch, [answer_example_equal])
        assert graph.edges == ()

    def test_equal_edges_included(
        self,
        mock_provider: unittest.mock.MagicMock,
        answer_example_equal: HarmonizationExample,
    ) -> None:
        """EQUAL relations produce AnswerEdge entries."""
        q1 = SurveyQuestion("Q1", ("A",))
        q2 = SurveyQuestion("Q2", ("A",))
        mock_provider.chat.return_value = Response(
            content='"A" = "A"', model="m", provider="p"
        )
        pipeline = HarmonizationPipeline(provider=mock_provider)
        qmatch = QuestionMatch(q1=q1, q2=q2)
        graph = pipeline.match_answers(qmatch, [answer_example_equal])
        assert len(graph.edges) == 1
        assert graph.edges[0].relation == HarmonizationRelation.EQUAL

    def test_subset_superset_edges_included(
        self,
        mock_provider: unittest.mock.MagicMock,
        answer_example_equal: HarmonizationExample,
    ) -> None:
        """One-to-one matching: A→X (SUBSET) wins; B→X (SUPERSET) is excluded."""
        q1 = SurveyQuestion("Q1", ("A", "B"))
        q2 = SurveyQuestion("Q2", ("X",))
        mock_provider.chat.side_effect = [
            Response(content='"A" \u2286 "X"', model="m", provider="p"),
            Response(content='"B" \u2287 "X"', model="m", provider="p"),
        ]
        pipeline = HarmonizationPipeline(provider=mock_provider)
        qmatch = QuestionMatch(q1=q1, q2=q2)
        graph = pipeline.match_answers(qmatch, [answer_example_equal])
        assert len(graph.edges) == 1
        assert graph.edges[0].relation == HarmonizationRelation.SUBSET


# ---------------------------------------------------------------------------
# _apply_one_to_one_matching
# ---------------------------------------------------------------------------


class TestApplyOneToOneMatching:
    """Tests for the _apply_one_to_one_matching helper."""

    def test_empty_input_returns_empty(self) -> None:
        """Empty edge list returns empty list."""
        assert _apply_one_to_one_matching([]) == []

    def test_no_conflicts_all_edges_retained(self) -> None:
        """When no C1/C2 answers overlap, all edges are kept."""
        edges = [
            AnswerEdge("A", "X", HarmonizationRelation.EQUAL),
            AnswerEdge("B", "Y", HarmonizationRelation.SUBSET),
        ]
        result = _apply_one_to_one_matching(edges)
        assert len(result) == 2

    def test_equal_preferred_over_subset_for_same_c2(self) -> None:
        """EQUAL edge wins over SUBSET edge competing for the same C2 answer."""
        edges = [
            AnswerEdge("A", "X", HarmonizationRelation.SUBSET),
            AnswerEdge("B", "X", HarmonizationRelation.EQUAL),
        ]
        result = _apply_one_to_one_matching(edges)
        assert len(result) == 1
        assert result[0].relation == HarmonizationRelation.EQUAL
        assert result[0].c1_answer == "B"

    def test_c1_answer_already_used_is_skipped(self) -> None:
        """Second edge sharing C1 answer with a selected edge is excluded."""
        edges = [
            AnswerEdge("A", "X", HarmonizationRelation.EQUAL),
            AnswerEdge("A", "Y", HarmonizationRelation.EQUAL),
        ]
        result = _apply_one_to_one_matching(edges)
        assert len(result) == 1
        assert result[0].c2_answer == "X"

    def test_c2_answer_already_used_is_skipped(self) -> None:
        """Second edge sharing C2 answer with a selected edge is excluded."""
        edges = [
            AnswerEdge("A", "X", HarmonizationRelation.EQUAL),
            AnswerEdge("B", "X", HarmonizationRelation.SUBSET),
        ]
        result = _apply_one_to_one_matching(edges)
        assert len(result) == 1
        assert result[0].c1_answer == "A"


# ---------------------------------------------------------------------------
# run (full pipeline)
# ---------------------------------------------------------------------------


class TestRunPipeline:
    """Tests for HarmonizationPipeline.run() full pipeline integration."""

    def test_run_returns_list_of_match_graphs(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
        answer_example_equal: HarmonizationExample,
    ) -> None:
        """run() returns a list of MatchGraph objects."""
        # Stage 2: one SIM match
        # Stage 4: 2×3 = 6 answer comparisons (all DIFFERENT for simplicity)
        mock_provider.chat.side_effect = (
            [Response(content="SIM", model="m", provider="p")]
            + [
                Response(content='"A" \u2260 "B"', model="m", provider="p")
            ] * 6
        )
        pipeline = HarmonizationPipeline(provider=mock_provider)
        graphs = pipeline.run(
            [q_housing_type],
            [q_dwelling_species],
            answer_examples=[answer_example_equal],
        )
        assert isinstance(graphs, list)
        assert len(graphs) == 1
        assert isinstance(graphs[0], MatchGraph)

    def test_run_no_matches_returns_empty(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_unrelated: SurveyQuestion,
        answer_example_equal: HarmonizationExample,
    ) -> None:
        """run() returns an empty list when no question pairs match."""
        mock_provider.chat.return_value = Response(
            content="NÃO", model="m", provider="p"
        )
        pipeline = HarmonizationPipeline(provider=mock_provider)
        graphs = pipeline.run(
            [q_housing_type],
            [q_unrelated],
            answer_examples=[answer_example_equal],
        )
        assert graphs == []

    def test_run_total_provider_calls(
        self,
        mock_provider: unittest.mock.MagicMock,
        q_housing_type: SurveyQuestion,
        q_dwelling_species: SurveyQuestion,
        answer_example_equal: HarmonizationExample,
    ) -> None:
        """Total provider calls = 1 (question match) + 2×3 (answer combos)."""
        mock_provider.chat.side_effect = (
            [Response(content="SIM", model="m", provider="p")]
            + [
                Response(content='"A" = "B"', model="m", provider="p")
            ] * 6
        )
        pipeline = HarmonizationPipeline(provider=mock_provider)
        pipeline.run(
            [q_housing_type],
            [q_dwelling_species],
            answer_examples=[answer_example_equal],
        )
        # 1 question match call + 6 answer comparison calls
        assert mock_provider.chat.call_count == 7


# ---------------------------------------------------------------------------
# load_collection
# ---------------------------------------------------------------------------


class TestLoadCollection:
    """Tests for dzai.tasks._loaders.load_collection."""

    def _write(self, tmp_path: pathlib.Path, data: object) -> pathlib.Path:
        f = tmp_path / "collection.json"
        f.write_text(json.dumps(data), encoding="utf-8")
        return f

    def test_valid_collection(self, tmp_path: pathlib.Path) -> None:
        """Loads a well-formed collection file."""
        data = [
            {"question": "TIPO", "answers": ["Casa", "Apartamento"]},
            {"question": "SEXO", "answers": ["Masculino", "Feminino"]},
        ]
        collection = load_collection(self._write(tmp_path, data))
        assert len(collection) == 2
        assert collection[0].question == "TIPO"
        assert collection[0].answers == ("Casa", "Apartamento")
        assert collection[1].question == "SEXO"

    def test_answers_is_tuple(self, tmp_path: pathlib.Path) -> None:
        """answers attribute is a tuple regardless of JSON array."""
        data = [{"question": "Q", "answers": ["A", "B"]}]
        collection = load_collection(self._write(tmp_path, data))
        assert isinstance(collection[0].answers, tuple)

    def test_empty_array_returns_empty_list(self, tmp_path: pathlib.Path) -> None:
        """Empty JSON array returns empty list."""
        f = tmp_path / "empty.json"
        f.write_text("[]", encoding="utf-8")
        assert load_collection(f) == []

    def test_file_not_found(self, tmp_path: pathlib.Path) -> None:
        """Raises FileNotFoundError for non-existent path."""
        with pytest.raises(FileNotFoundError, match="not found"):
            load_collection(tmp_path / "ghost.json")

    def test_invalid_json(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError for malformed JSON."""
        f = tmp_path / "bad.json"
        f.write_text("not json", encoding="utf-8")
        with pytest.raises(ValueError, match="not valid JSON"):
            load_collection(f)

    def test_top_level_not_array(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when top-level value is not an array."""
        with pytest.raises(ValueError, match="expected a JSON array"):
            load_collection(self._write(tmp_path, {"not": "array"}))

    def test_missing_question_key(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when 'question' key is absent."""
        data = [{"answers": ["A", "B"]}]
        with pytest.raises(ValueError, match="'question'"):
            load_collection(self._write(tmp_path, data))

    def test_missing_answers_key(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when 'answers' key is absent."""
        data = [{"question": "Q"}]
        with pytest.raises(ValueError, match="'answers'"):
            load_collection(self._write(tmp_path, data))

    def test_question_not_string(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when 'question' is not a string."""
        data = [{"question": 42, "answers": ["A"]}]
        with pytest.raises(ValueError, match="'question' must be a string"):
            load_collection(self._write(tmp_path, data))

    def test_answers_not_array(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when 'answers' is not an array."""
        data = [{"question": "Q", "answers": "not an array"}]
        with pytest.raises(ValueError, match="'answers' must be an array"):
            load_collection(self._write(tmp_path, data))

    def test_answer_not_string(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when an answer element is not a string."""
        data = [{"question": "Q", "answers": ["A", 99]}]
        with pytest.raises(ValueError, match="expected a string"):
            load_collection(self._write(tmp_path, data))

    def test_error_includes_index(self, tmp_path: pathlib.Path) -> None:
        """Error message includes the zero-based index of the failing entry."""
        data = [
            {"question": "Q1", "answers": ["A"]},
            {"question": "Q2", "answers": [42]},
        ]
        with pytest.raises(ValueError, match=r"\[1\]"):
            load_collection(self._write(tmp_path, data))

    def test_entry_not_dict(self, tmp_path: pathlib.Path) -> None:
        """Raises ValueError when an entry is not a JSON object."""
        data = ["not a dict"]
        with pytest.raises(ValueError, match="expected a JSON object"):
            load_collection(self._write(tmp_path, data))
