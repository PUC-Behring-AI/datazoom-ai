# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from ..model import Variable
from ..typing import Any, ClassVar, Iterator, override, Self
from .classification import BulkClassification as BulkC
from .classification import Classification as C


class ValuePairMatch1(
        C[tuple[Variable.Value, Variable.Value]],
        task_name='value-pair-match1'):
    """Value pair match."""

    #: The "subset" label.
    SUB: ClassVar[C.Label] = C.as_label('sub')

    #: The "superset" label.
    SUP: ClassVar[C.Label] = C.as_label('sup')

    #: The "equal" label.
    EQ: ClassVar[C.Label] = C.as_label('eq')

    #: The "not equal" label.
    NE: ClassVar[C.Label] = C.as_label('ne')

    #: Classification labels.
    labels = (SUB, SUP, EQ, NE)

    class GroundTruth(C.GroundTruth[
            tuple[Variable.Value, Variable.Value]]):
        """Value pair match ground-truth mapping."""

        def symmetric(self) -> Self:
            """Extends ground-truth with converse value pairs."""
            def it() -> Iterator[C.GroundTruthPair[
                    tuple[Variable.Value, Variable.Value]]]:
                for t in self.pairs():
                    yield t
                    if t.label == ValuePairMatch1.SUB:
                        label: C.Label = ValuePairMatch1.SUP
                    elif t.label == ValuePairMatch1.SUP:
                        label = ValuePairMatch1.SUB
                    else:
                        label = t.label
                    yield type(t)((t.input[1], t.input[0]), label)
            return type(self)(it())

        def to_dataframe(self) -> Any:
            """Converts ground-truth to data frame."""
            import pandas

            def it() -> Iterator[dict[str, Any]]:
                for (l, r), label in self.items():
                    assert l.variable is not None
                    assert r.variable is not None
                    yield {
                        'left_variable_label': l.variable.label,
                        'left_variable_plain_text':
                        l.variable.to_plain_text(single_line=True),
                        'left_value_label': l.label,
                        'left_value_text': l.text,
                        'right_variable_label': r.variable.label,
                        'right_variable_plain_text':
                        r.variable.to_plain_text(single_line=True),
                        'right_value_label': r.label,
                        'right_value_text': r.text,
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
        """Value pair match results."""

        #: Left value.
        left: Variable.Value

        #: Right value.
        right: Variable.Value

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            left = Variable.Value.of_dict(kwargs.pop('left_value'))
            left.variable = Variable.of_dict(kwargs.pop('left_variable'))
            right = Variable.Value.of_dict(kwargs.pop('right_value'))
            right.variable = Variable.of_dict(kwargs.pop('right_variable'))
            return super()._of_kwargs(left=left, right=right, **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            assert self.left.variable is not None
            assert self.right.variable is not None
            t['left_variable'] = self.left.variable.to_dict()
            t['left_value'] = self.left.to_dict()
            t['right_variable'] = self.right.variable.to_dict()
            t['right_value'] = self.right.to_dict()
            return t

        @override
        def digest(self) -> str:
            assert self.left.variable is not None
            assert self.right.variable is not None
            return self._hexdigest(
                super().digest(),
                self.left.variable.to_json(),
                self.left.to_json(),
                self.right.variable.to_json(),
                self.right.to_json())

    #: Prompt template indexed by language tag.
    default_prompt_templates = {
        'pt': C._load_default_prompt_template(
            'value-pair-match-pt.mustache'),
        'en': C._load_default_prompt_template(
            'value-pair-match-en.mustache')}

    @override
    def _generate_llm_input(self) -> str:
        left, right = self.input
        assert left.variable is not None
        assert right.variable is not None
        return self.prompt_template.format(
            left_variable=left.variable.to_plain_text(single_line=True),
            left_value=left.text,
            right_variable=right.variable.to_plain_text(single_line=True),
            right_value=right.text,
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: C.GroundTruthPair[
                tuple[Variable.Value, Variable.Value]]
    ) -> dict[str, str]:
        (left, right), label = example.input, example.label
        assert left.variable is not None
        assert right.variable is not None
        return {
            'left_variable': left.variable.to_plain_text(single_line=True),
            'left_value': left.text,
            'right_variable': right.variable.to_plain_text(single_line=True),
            'right_value': right.text,
            'label': label}

    @override
    def _parse_llm_output(self, text: str) -> C.Label:
        return super()._parse_llm_output(text.strip('\'" \t\n'))

    @override
    def _make_results(self, **kwargs: Any) -> C.Results:
        return super()._make_results(
            left=self.input[0],
            right=self.input[1],
            **kwargs)


class ValuePairMatch(
        BulkC[tuple[Variable.Value, Variable.Value]],
        task_name='value-pair-match',
        subtask_class=ValuePairMatch1):
    """Value pair match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkC.Results,
            subtask_results_class=ValuePairMatch1.Results):
        """Value pair match task results."""

        @override
        def _to_dataframe(
                self,
                results: C.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, ValuePairMatch1.Results)
            assert results.left.variable is not None
            assert results.right.variable is not None
            yield ('left_variable_label',
                   results.left.variable.label)
            yield ('left_variable_plain_text',
                   results.left.variable.to_plain_text(single_line=True))
            yield ('left_value_label',
                   results.left.label)
            yield ('left_value_text',
                   results.left.text)
            yield ('right_variable_label',
                   results.right.variable.label)
            yield ('right_variable_plain_text',
                   results.right.variable.to_plain_text(single_line=True))
            yield ('right_value_label',
                   results.right.label)
            yield ('right_value_text',
                   results.right.text)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.ground_truth is not None:
            # Make sure that the converse pairs are defined in ground-truth.
            assert isinstance(
                self.ground_truth, ValuePairMatch1.GroundTruth)
            self.ground_truth = self.ground_truth.symmetric()
