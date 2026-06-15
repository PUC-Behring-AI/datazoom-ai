# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools

from ..model import Variable
from ..typing import Any, Iterable, Iterator, override, Self
from .classification import BooleanClassification as C
from .classification import BulkClassification as BulkC


class VariablePairMatch1(
        C[tuple[Variable, Variable]],
        task_name='variable-pair-match1',
        default_prompt_templates={
            'pt': 'variable-pair-match-pt.mustache',
            'en': 'variable-pair-match-en.mustache'}):
    """Variable pair match."""

    class GroundTruth(C.GroundTruth[tuple[Variable, Variable]]):
        """Variable pair match ground-truth mapping."""

        def symmetric(self) -> Self:
            """Extends ground-truth with converse variable pairs."""
            def it() -> Iterator[C.GroundTruthPair[tuple[Variable, Variable]]]:
                for t in self.pairs():
                    yield t
                    yield type(t)((t.input[1], t.input[0]), t.label)
            return type(self)(it())

        def to_dataframe(self) -> Any:
            """Converts ground-truth to data frame."""
            import pandas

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

        def to_summary_dataframe(self) -> Any:
            """Converts ground-truth to summary data frame."""
            import pandas
            df = self.to_dataframe()
            return pandas.concat(
                [df['label'].value_counts(),
                 df['label'].value_counts(normalize=True)], axis=1)

        def _repr_markdown_(self) -> Any:
            return self.to_summary_dataframe().to_markdown()

    @dataclasses.dataclass(kw_only=True)
    class Results(C.Results):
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
            example: C.GroundTruthPair[tuple[Variable, Variable]]
    ) -> dict[str, str]:
        (left, right), label = example.input, example.label
        return {'left': left.to_plain_text(single_line=True),
                'right': right.to_plain_text(single_line=True),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> C.Results:
        return super()._make_results(
            left=self.input[0], right=self.input[1], **kwargs)


class VariablePairMatch(
        BulkC[tuple[Variable, Variable]],
        task_name='variable-pair-match',
        subtask_class=VariablePairMatch1):
    """Variable pair match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkC.Results,
            subtask_results_class=VariablePairMatch1.Results):
        """Variable pair match task results."""

        @override
        def _to_dataframe(
                self,
                results: C.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, VariablePairMatch1.Results)
            yield 'left_label', results.left.label,
            yield 'right_label', results.right.label,
            yield 'left_plain_text', results.left.to_plain_text(
                single_line=True)
            yield 'right_plain_text', results.right.to_plain_text(
                single_line=True)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.ground_truth is not None:
            # Make sure that the converse pairs are defined in ground-truth.
            assert isinstance(
                self.ground_truth, VariablePairMatch1.GroundTruth)
            self.ground_truth = self.ground_truth.symmetric()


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
        for (X, Y) in itertools.combinations(input, 2):
            yield from itertools.product(X, Y)
