# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import functools

from ..typing import Any, Callable, override, Sequence, TypeAlias, TypeVar
from .abc import Task, TaskInput, TaskOutput
from .llm_classification_task import (
    LLM_ClassificationTask,
    LLM_ClassificationTaskInput,
    LLM_ClassificationTaskOutput,
)


@dataclasses.dataclass
class LLM_BulkClassificationTaskInput(TaskInput):
    """LLM-backed bulk classification task input."""

    #: Sequence of sub-task inputs.
    inputs: Sequence[LLM_BulkClassificationTaskInput]


@dataclasses.dataclass
class LLM_BulkClassificationTaskOutput(TaskOutput):
    """LLM-backed bulk classification task output."""

    #: Sequence of sub-task outputs.
    outputs: Sequence[LLM_BulkClassificationTaskOutput]


TInput = TypeVar(
    'TInput',
    bound=LLM_BulkClassificationTaskInput,
    default=LLM_BulkClassificationTaskInput)
TOutput = TypeVar(
    'TOutput',
    bound=LLM_BulkClassificationTaskOutput,
    default=LLM_BulkClassificationTaskOutput)


class LLM_BulkClassificationTask(Task[TInput, TOutput]):
    """LLM-backed bulk classification task."""

    _Input = LLM_BulkClassificationTaskInput
    _Output = LLM_BulkClassificationTaskOutput

    Input: TypeAlias = LLM_ClassificationTaskInput  # pyright: ignore
    Output: TypeAlias = LLM_ClassificationTaskOutput  # pyright: ignore

    #: Helper function used to build a subtask from the given input.
    _make_subtask_callback: Callable[
        [LLM_ClassificationTaskInput], LLM_ClassificationTask]

    def __init__(self, **kwargs: Any) -> None:
        self._make_subtask_callback = functools.partial(
            self._make_subtask, **kwargs)
        super().__init__(**kwargs)

    @abc.abstractmethod
    def _make_subtask(
            self,
            input: LLM_ClassificationTaskInput,
            **kwargs: Any
    ) -> LLM_ClassificationTask:
        raise NotImplementedError

    @override
    def _pre_run(self, **kwargs: Any) -> TOutput:
        return super()._pre_run(
            outputs=[],
            **kwargs)

    @override
    def _run(self, output: TOutput) -> TOutput:
        try:
            import tqdm
            progress = (lambda x: tqdm.tqdm(list(x)))
        except ImportError:
            progress = (lambda x: x)
        for input in progress(self.input.inputs):
            output.outputs.append(  # type: ignore
                self._make_subtask_callback(input).run())
        return output
