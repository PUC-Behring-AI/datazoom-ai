# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools

from ..model import Question
from ..typing import Any, Iterable, Iterator, override, Self
from .classification import BooleanClassification as C
from .classification import BulkClassification as BulkC


class QuestionPairMatch1(C[tuple[Question, Question]]):
    """Computes question similarity over a single question pair."""

    @dataclasses.dataclass
    class GroundTruth(C.GroundTruth[tuple[Question, Question]]):
        """Question pair match ground-truth mapping."""

        def __init__(
                self,
                items: Iterable[C.TGroundTruthPair[  # pyright: ignore
                    tuple[Question, Question]]],
        ) -> None:
            super().__init__(items)
            _new_map: dict[tuple[Question, Question], C.Label] = {}
            for (l, r), v in self._map.items():
                _new_map[(l, r)] = v
                _new_map[(r, l)] = v
            self._map = _new_map

    @dataclasses.dataclass(kw_only=True)
    class Results(C.Results):
        """Question pair match results."""

        #: Left question.
        left: Question

        #: Right question.
        right: Question

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                left=Question.of_dict(kwargs.pop('left')),
                right=Question.of_dict(kwargs.pop('right')),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            t['left'] = self.left.to_dict()
            t['right'] = self.right.to_dict()
            return t

        @override
        def digest(self) -> str:
            return self._hexdigest(
                super().digest(),
                self.left.to_json(),
                self.right.to_json())

    #: Prompt template indexed by language tag.
    default_prompt_templates = {
        'pt': C._load_default_prompt_template(
            'question-pair-match-pt.mustache'),
        'en': C._load_default_prompt_template(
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
            example: C.GroundTruthPair[tuple[Question, Question]]
    ) -> dict[str, str]:
        (left, right), label = example.input, example.label
        return {'left': left.to_plain_text(single_line=True),
                'right': right.to_plain_text(single_line=True),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> C.Results:
        return super()._make_results(
            left=self.input[0], right=self.input[1], **kwargs)


class QuestionPairMatch(BulkC[tuple[Question, Question]]):
    """Computes question similarity over a sequence of question pairs."""

    @classmethod
    @override
    def _get_subtask_class(cls) -> type[C]:
        return QuestionPairMatch1

    @dataclasses.dataclass
    class Results(BulkC.Results):
        """Question pair match task results."""

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                output=[QuestionPairMatch1.Results.of_dict(out)
                        for out in kwargs.pop('output')], **kwargs)

        def to_dataframe(self) -> Any:
            """Converts results to data frame."""
            import pandas

            def it() -> Iterator[dict[str, Any]]:
                assert self.output is not None
                for t in self.output:
                    assert isinstance(t, QuestionPairMatch1.Results)
                    yield {
                        'model_name': t.model_name,
                        'model_provider': t.model_provider,
                        'left_label': t.left.label,
                        'right_label': t.right.label,
                        'left_plain_text': t.left.to_plain_text(
                            single_line=True),
                        'right_plain_text': t.right.to_plain_text(
                            single_line=True),
                        'predicted_label': t.output,
                        'true_label': t.true_label,
                        'error': t.error,
                        'input_tokens': t.input_tokens,
                        'output_tokens': t.output_tokens,
                        'total_tokens': t.total_tokens}
            return pandas.DataFrame(list(it()))

        def _repr_markdown_(self) -> str:
            if self.output is None:
                assert self.error
                return self.error
            else:
                def it() -> Iterator[str]:
                    df = self.to_dataframe()
                    df_sum = df[[
                        'input_tokens',
                        'output_tokens',
                        'total_tokens']].sum().to_frame(name='sum')
                    yield df.to_markdown()
                    yield ''
                    yield df_sum.to_markdown()
                return '\n'.join(it())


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
