# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools

from ..model import Question
from ..typing import Any, Iterable, Iterator, override, Sequence
from .classification import BooleanClassification as BoolC
from .classification import BulkClassification as BulkC


class QuestionPairMatch1(BoolC[tuple[Question, Question]]):
    """Computes question similarity over a single pair of questions."""

    @dataclasses.dataclass(kw_only=True)
    class Results(BoolC.Results):
        """Question pair match results."""

        #: Left question.
        left: Question

        #: Right question.
        right: Question

    #: Prompt template indexed by language tag.
    default_prompt_templates = {
        'pt': BoolC._load_default_prompt_template(
            'question-pair-match-pt.mustache'),
        'en': BoolC._load_default_prompt_template(
            'question-pair-match-en.mustache')}

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            left=self.input[0].to_plain_text(single_line=True),
            right=self.input[1].to_plain_text(single_line=True),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: tuple[tuple[Question, Question], BoolC.Label]
    ) -> dict[str, str]:
        (left, right), ground_truth = example
        return {'left': left.to_plain_text(single_line=True),
                'right': right.to_plain_text(single_line=True),
                'predicted_label': self._label_to_text(ground_truth).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> BoolC.Results:
        return super()._make_results(
            left=self.input[0], right=self.input[1], **kwargs)


class QuestionPairMatch(BulkC[tuple[Question, Question]]):
    """Computes question similarity over a sequence of question pairs."""

    @override
    def _check_ground_truth(
            self,
            ground_truth: Iterable[
                tuple[tuple[Question, Question], BoolC.Label | str]] | None
    ) -> Sequence[tuple[tuple[Question, Question], BoolC.Label]] | None:
        if ground_truth is not None:
            def it() -> Iterator[
                    tuple[tuple[Question, Question], BoolC.Label]]:
                for (left, right), label in ground_truth:
                    yield (left, right), BoolC.as_label(label)
                    yield (right, left), BoolC.as_label(label)
            return list(it())
        else:
            return None

    @override
    def _make_classification_task(
            self,
            input: tuple[Question, Question],
            **kwargs: Any
    ) -> QuestionPairMatch1:
        return QuestionPairMatch1(input, **kwargs)


class PairwiseQuestionMatch(QuestionPairMatch):
    """Computes pairwise question similarity over collections of questions."""

    def __init__(
            self,
            input: Iterable[Iterable[Question]],
            **kwargs: Any
    ) -> None:
        super().__init__(list(self._iterate_pairs(input)), **kwargs)

    def _iterate_pairs(
            self,
            input: Iterable[Iterable[Question]]
    ) -> Iterator[tuple[Question, Question]]:
        for (X, Y) in itertools.combinations(input, 2):
            yield from itertools.product(X, Y)
