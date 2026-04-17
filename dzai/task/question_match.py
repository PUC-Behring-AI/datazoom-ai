# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import itertools

import pandas

from ..model import Question
from ..typing import Any, Callable, Iterable, Iterator, override, TypeVar
from .abc import Task
from .question_pair_match import QuestionPairMatch


TInput = TypeVar(
    'TInput', bound='QuestionMatch.Input', default='QuestionMatch.Input')
TOutput = TypeVar(
    'TOutput', bound='QuestionMatch.Output', default='QuestionMatch.Output')


class QuestionMatch(Task[TInput, TOutput]):
    """Computes pairwise matches over collections of questions."""

    @dataclasses.dataclass
    class Input(Task.Input):
        """Question match input."""

        #: Question collections.
        collections: Iterable[Iterable[Question]]

    @dataclasses.dataclass
    class Output(Task.Output):
        """Question match output."""

        #: Matching pairs (answer was "yes").
        yes: list[QuestionPairMatch.Output]

        #: Non-matching pairs (answer was "no").
        no: list[QuestionPairMatch.Output]

        #: Pairs which caused errors (no answer or erroneous answer).
        error: list[QuestionPairMatch.Output]

        #: Ground-truth (used to compute precision, recall and F1).
        ground_truth: dict[
            tuple[Question, Question], QuestionPairMatch.Class] | None

        # def __init__(self, task: QuestionMatch.TTask) -> None:
        #     assert isinstance(task, QuestionMatch)
        #     super().__init__(task)
        #     self.yes = []
        #     self.no = []
        #     self.error = []
        #     self.ground_truth = task.ground_truth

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
            if self.ground_truth is None:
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
        ) -> Iterator[QuestionPairMatch.Output]:
            return self._match_results_against_ground_truth(
                self.yes, QuestionPairMatch.YES)

        def iterate_false_positives(
                self
        ) -> Iterator[QuestionPairMatch.Output]:
            return self._match_results_against_ground_truth(
                self.yes, QuestionPairMatch.NO)

        def iterate_true_negatives(
                self
        ) -> Iterator[QuestionPairMatch.Output]:
            return self._match_results_against_ground_truth(
                self.no, QuestionPairMatch.NO)

        def iterate_false_negatives(
                self
        ) -> Iterator[QuestionPairMatch.Output]:
            return self._match_results_against_ground_truth(
                self.no, QuestionPairMatch.YES)

        def _match_results_against_ground_truth(
                self,
                results: Iterable[QuestionPairMatch.Output],
                actual: QuestionPairMatch.Class
        ) -> Iterator[QuestionPairMatch.Output]:
            if self.ground_truth is None:
                raise AttributeError('no ground truth')
            else:
                for t in results:
                    if self.ground_truth[(t.left, t.right)] == actual:
                        yield t

    #: Ground-truth (used to compute precision, recall and F1).
    ground_truth: dict[
        tuple[Question, Question], QuestionPairMatch.Class] | None

    #: Default value to assume for pairs not found in ground-truth.
    ground_truth_default: QuestionPairMatch.Class | None

    #: Helper function used to build a pair match task from two questions.
    _mk_pair_match: Callable[[Question, Question], QuestionPairMatch]

    def __init__(
            self,
            ground_truth: Iterable[QuestionPairMatch.TExample] | None = None,
            ground_truth_default: QuestionPairMatch.Class | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__()
        if ground_truth is None:
            self.ground_truth = None
        else:
            import collections as _collections
            if ground_truth_default is not None:
                self.ground_truth = _collections.defaultdict(
                    lambda: ground_truth_default)
            else:
                self.ground_truth = dict()
            for t in map(QuestionPairMatch.Example.check, ground_truth):
                self.ground_truth[(t.left, t.right)] = t.prediction
                self.ground_truth[(t.right, t.left)] = t.prediction
        self._mk_pair_match = functools.partial(QuestionPairMatch, **kwargs)

    @override
    def _pre_run(self, input: TInput, /, **kwargs: Any) -> TOutput:
        return super()._pre_run(
            input,
            yes=[],
            no=[],
            error=[],
            ground_truth=self.ground_truth,
            **kwargs)

    @override
    def _run(self, input: TInput, output: TOutput) -> None:
        try:
            import tqdm
            progress = (lambda x: tqdm.tqdm(list(x)))
        except ImportError:
            progress = (lambda x: x)
        for x, y in progress(self._iterate_pairs(input)):
            try:
                m = self._mk_pair_match(
                    ground_truth=(  # type: ignore
                        self.ground_truth[(x, y)]
                        if self.ground_truth else None))
                t = m.run(m.Input(x, y))
                if t.prediction == m.YES:
                    output.yes.append(t)
                elif t.prediction == m.NO:
                    output.no.append(t)
                else:
                    raise RuntimeError('should not get here')
            except self.RunError as err:
                output.error.append(err.results)  # type: ignore

    def _iterate_pairs(
            self,
            input: TInput
    ) -> Iterator[tuple[Question, Question]]:
        for (x, y) in itertools.combinations(input.collections, 2):
            yield from itertools.product(x, y)
