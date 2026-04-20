# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import itertools

import pandas

from ..model import Question
from ..typing import Any, Callable, Iterable, Iterator, override, TypeVar
from .abc import Task, TaskInput, TaskOutput
from .question_pair_match import (
    QuestionPairMatch,
    QuestionPairMatchInput,
    QuestionPairMatchOutput,
)


@dataclasses.dataclass
class QuestionMatchInput(TaskInput):
    """Question match input."""


@dataclasses.dataclass
class QuestionMatchOutput(TaskOutput):
    """Question match output."""

    #: Matching pairs (answer was "yes").
    yes: list[QuestionPairMatchOutput]

    #: Non-matching pairs (answer was "no").
    no: list[QuestionPairMatchOutput]

    #: Pairs which caused errors (no answer or erroneous answer).
    error: list[QuestionPairMatchOutput]

    #: Actual label (used to compute precision, recall and F1).
    actual_label: dict[
        tuple[Question, Question], QuestionPairMatch.Label] | None

    def __str__(self) -> str:
        f: Callable[[float], str] = (lambda x: f'{x:.3f}')

        def it() -> Iterator[str]:
            df, df_eval = self.to_summary_dataframes()
            yield df.to_string(index=False, float_format=f)
            if df_eval is not None:
                yield df_eval.to_string(index=False, float_format=f)
        return '\n'.join(it())

    def to_summary_dataframes(
            self
    ) -> tuple[pandas.DataFrame, pandas.DataFrame | None]:
        df = pandas.concat([
            res.to_dataframe() for res in itertools.chain(
                self.yes, self.no, self.error)])
        if self.evaluation_metrics is None:
            return (df, None)
        else:
            return (df, pandas.DataFrame([self.evaluation_metrics]))

    def to_markdown(self) -> str:
        def it() -> Iterator[str]:
            df, df_eval = self.to_summary_dataframes()
            yield df.to_markdown(index=False)
            if df_eval is not None:
                yield ''
                yield df_eval.to_markdown(
                    index=False, floatfmt=('.3f', '.3f', '.3f', '.3f'))
        return '\n'.join(it())

    def _repr_markdown_(self) -> str:
        return self.to_markdown()

    @property
    def evaluation_metrics(self) -> dict[str, float | None] | None:
        if self.actual_label is None:
            return None
        else:
            return {
                'accuracy': self.accuracy,
                'precision': self.precision,
                'recall': self.recall,
                'F1': self.F1,
            }

    @property
    def accuracy(self) -> float | None:
        d = (self.true_positives + self.true_negatives
             + self.false_positives + self.false_negatives)
        return ((self.true_positives + self.true_negatives) / d
                if d else None)

    @property
    def precision(self) -> float | None:
        d = self.true_positives + self.false_positives
        return self.true_positives / d if d else None

    @property
    def recall(self) -> float | None:
        d = self.true_positives + self.false_negatives
        return self.true_positives / d if d else None

    @property
    def F1(self) -> float | None:
        d = (2 * self.true_positives
             + self.false_positives
             + self.false_negatives)
        return 2 * self.true_positives / d if d else None

    @property
    def true_positives(self) -> int:
        return len(list(self.iterate_true_positives()))

    @property
    def false_positives(self) -> int:
        return len(list(self.iterate_false_positives()))

    @property
    def true_negatives(self) -> int:
        return len(list(self.iterate_true_negatives()))

    @property
    def false_negatives(self) -> int:
        return len(list(self.iterate_false_negatives()))

    def iterate_true_positives(
            self
    ) -> Iterator[QuestionPairMatchOutput]:
        return self._match_output_against_actual_label(
            self.yes, QuestionPairMatch.YES)

    def iterate_false_positives(
            self
    ) -> Iterator[QuestionPairMatchOutput]:
        return self._match_output_against_actual_label(
            self.yes, QuestionPairMatch.NO)

    def iterate_true_negatives(
            self
    ) -> Iterator[QuestionPairMatchOutput]:
        return self._match_output_against_actual_label(
            self.no, QuestionPairMatch.NO)

    def iterate_false_negatives(
            self
    ) -> Iterator[QuestionPairMatchOutput]:
        return self._match_output_against_actual_label(
            self.no, QuestionPairMatch.YES)

    def _match_output_against_actual_label(
            self,
            output: Iterable[QuestionPairMatchOutput],
            actual: QuestionPairMatch.Label
    ) -> Iterator[QuestionPairMatchOutput]:
        if self.actual_label is None:
            raise AttributeError('no actual label')
        else:
            for t in output:
                if self.actual_label[(t.left, t.right)] == actual:
                    yield t


TInput = TypeVar('TInput', bound=QuestionMatchInput)
TOutput = TypeVar('TOutput', bound=QuestionMatchOutput)


class QuestionMatch(Task[TInput, TOutput]):
    """Computes pairwise matches over collections of questions."""

    _Input = QuestionMatchInput
    _Output = QuestionMatchOutput

    #: Question collections.
    collections: Iterable[Iterable[Question]]

    #: Actual-label table  (used to compute precision, recall and F1).
    actual_label: dict[
        tuple[Question, Question], QuestionPairMatch.Label] | None

    #: Default value to assume for pairs not found in actual-label table.
    actual_label_default: QuestionPairMatch.Label | None

    #: Helper function used to build a pair match task from two questions.
    _mk_pair_match: Callable[[Question, Question], QuestionPairMatch]

    def __init__(
            self,
            collections: Iterable[Iterable[Question]],
            actual_label: Iterable[QuestionPairMatchInput] | None = None,
            actual_label_default: QuestionPairMatch.Label | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.collections = collections
        if actual_label is None:
            self.actual_label = None
        else:
            import collections as _collections
            if actual_label_default is not None:
                self.actual_label = _collections.defaultdict(
                    lambda: actual_label_default)
            else:
                self.actual_label = dict()
            for t in actual_label:
                assert t.actual_label is not None
                self.actual_label[(t.left, t.right)] = t.actual_label
                self.actual_label[(t.right, t.left)] = t.actual_label
        self._mk_pair_match = functools.partial(
            QuestionPairMatch, **kwargs)  # type: ignore

    @override
    def _pre_run(self, **kwargs: Any) -> TOutput:
        return super()._pre_run(
            yes=[],
            no=[],
            error=[],
            actual_label=self.actual_label,
            **kwargs)

    @override
    def _run(self, output: TOutput) -> TOutput:
        try:
            import tqdm
            progress = (lambda x: tqdm.tqdm(list(x)))
        except ImportError:
            progress = (lambda x: x)
        for x, y in progress(self._iterate_pairs()):
            try:
                m = self._mk_pair_match(
                    x, y, actual_label=(  # type: ignore
                        self.actual_label[(x, y)]
                        if self.actual_label else None))
                t = m.run()
                if t.predicted_label == m.YES:
                    output.yes.append(t)
                elif t.predicted_label == m.NO:
                    output.no.append(t)
                else:
                    raise RuntimeError('should not get here')
            except self.RunError as err:
                output.error.append(err.output)  # type: ignore
        return output

    def _iterate_pairs(self) -> Iterator[tuple[Question, Question]]:
        for (x, y) in itertools.combinations(self.collections, 2):
            yield from itertools.product(x, y)
