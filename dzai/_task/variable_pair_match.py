# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools

import pandas

from .._model import Variable
from .._typing import Any, Iterable, Iterator, Self, override
from .classification import BooleanClassification, BulkClassification


class VariablePairMatch1(
        BooleanClassification[tuple[Variable, Variable]],
        task_name='variable-pair-match1'):
    """Variable pair match."""

    @dataclasses.dataclass(frozen=True)
    class GroundTruthPair(BooleanClassification.GroundTruthPair[
            tuple[Variable, Variable]]):

        @classmethod
        @override
        def normalize_input(
                cls,
                input: tuple[Variable, Variable]
        ) -> tuple[Variable, Variable]:
            return tuple(sorted(input))  # type: ignore

    class GroundTruth(
            BooleanClassification.GroundTruth[tuple[Variable, Variable]],
            ground_truth_pair_class=GroundTruthPair):

        @override
        def to_dataframe(self) -> pandas.DataFrame:
            def it() -> Iterator[dict[str, Any]]:
                for (left, right), label in self.items():
                    yield {
                        'left_label': left.label,
                        'right_label': right.label,
                        'left_plain_text': left.to_plain_text(
                            single_line=True),
                        'right_plain_text': right.to_plain_text(
                            single_line=True),
                        'label': label}
            return pandas.DataFrame(list(it()))

    @dataclasses.dataclass(kw_only=True)
    class Results(BooleanClassification.Results):
        """Variable pair match results."""

        #: Left variable.
        left: Variable

        #: Right variable.
        right: Variable

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                left=Variable.of_dict(kwargs.pop('left')),
                right=Variable.of_dict(kwargs.pop('right')),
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
                super().digest(), self.left.to_json(), self.right.to_json())

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            left=self.input[0].to_plain_text(single_line=True),
            right=self.input[1].to_plain_text(single_line=True),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: BooleanClassification.GroundTruthPair[
                tuple[Variable, Variable]]
    ) -> dict[str, str]:
        (left, right), label = example.input, example.label
        return {'left': left.to_plain_text(single_line=True),
                'right': right.to_plain_text(single_line=True),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> BooleanClassification.Results:
        return super()._make_results(
            left=self.input[0],
            right=self.input[1],
            **kwargs)


class VariablePairMatch(
        BulkClassification[tuple[Variable, Variable]],
        task_name='variable-pair-match',
        subtask_class=VariablePairMatch1):
    """Variable pair match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=VariablePairMatch1.Results):

        @override
        def _to_dataframe(
                self,
                results: BooleanClassification.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, VariablePairMatch1.Results)
            yield 'left_label', results.left.label,
            yield 'right_label', results.right.label,
            yield 'left_plain_text', results.left.to_plain_text(
                single_line=True)
            yield 'right_plain_text', results.right.to_plain_text(
                single_line=True)


class PairwiseVariableMatch(
        VariablePairMatch,
        task_name='pairwise-variable-match'):
    """Pairwise variable match (bulk)."""

    def __init__(
            self,
            input: Iterable[Iterable[Variable]],
            **kwargs: Any
    ) -> None:
        super().__init__(list(self._iterate_pairs(input)), **kwargs)

    def _iterate_pairs(
            self,
            input: Iterable[Iterable[Variable]]
    ) -> Iterator[tuple[Variable, Variable]]:
        for (x, y) in itertools.combinations(input, 2):
            yield from itertools.product(x, y)
