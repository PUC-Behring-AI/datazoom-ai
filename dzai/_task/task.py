# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import json
import logging
import os
import pathlib

from .._typing import (
    Any,
    ClassVar,
    Final,
    Generic,
    Iterator,
    Mapping,
    Self,
    TypeVar,
)

T = TypeVar('T')
TInput = TypeVar('TInput')
TOutput = TypeVar('TOutput')

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class Task(Generic[TInput, TOutput]):
    """Base class for tasks."""

    @dataclasses.dataclass(kw_only=True)
    class Results(Generic[T]):
        """Task results."""

        #: Task name.
        task_name: str

        #: Task run output (`None` indicates error).
        output: T | None

        #: Error message.
        error: str | None

        @classmethod
        def _of_kwargs(cls, **kwargs: Any) -> Self:
            return cls(**kwargs)

        @classmethod
        def of_dict(cls, t: dict[str, Any]) -> Self:
            """Converts dictionary to task results."""
            return cls._of_kwargs(**t)

        def to_dict(self) -> dict[str, Any]:
            """Converts task results to dictionary."""
            return {
                'task_name': self.task_name,
                'output': self.output,
                'error': self.error}

        @classmethod
        def of_json(cls, s: str) -> Self:
            """Converts JSON string to task results."""
            return cls.of_dict(json.loads(s))

        def to_json(self, **kwargs: Any) -> str:
            """Converts task results to JSON string."""
            return json.dumps(self.to_dict(), **kwargs)

        @classmethod
        def _hexdigest(cls, arg: Any, *args: Any) -> str:
            from .._model import Question
            return Question._hexdigest(arg, *args)

        @property
        def task_class(self) -> type[Task]:
            """Task class associated with results."""
            return Task.registry[self.task_name]

        def digest(self) -> str:
            """Computes digest identifier for results."""
            raise NotImplementedError  # pragma: nocover

        def dump(self) -> str:
            """Dumps results information."""
            return '\n'.join(self._dump())

        def _dump(self) -> Iterator[str]:
            raise NotImplementedError

    class Error(Exception):
        """Task error."""

        def __init__(
                self,
                message: str, *,
                results: Task.Results[TOutput] | None = None
        ) -> None:
            super().__init__(message)
            self.results = results

    #: The task registry.
    registry: ClassVar[Mapping[str, type[Task]]] = {}

    #: The name of this task plugin.
    task_name: ClassVar[str]

    #: The description of this task plugin.
    task_description: ClassVar[str]

    @classmethod
    def __init_subclass__(
            cls,
            task_name: str,
            task_description: str | None = None,
            **kwargs: Any
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls.task_name = task_name
        cls.task_description = task_description or cls.__doc__ or task_name
        assert cls.task_name not in cls.registry
        cls.registry[cls.task_name] = cls  # type: ignore

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """Gets description of task."""
        return dict(cls._describe())

    @classmethod
    def _describe(cls) -> Iterator[tuple[str, Any]]:
        yield 'class', cls.__name__
        yield 'super', [
            x.task_name for x in cls.__mro__[1:-3]]  # type: ignore
        yield 'task_name', cls.task_name
        yield 'task_description', cls.task_description

    @classmethod
    def load_results_dict(cls, t: dict[str, Any]) -> Results:
        """Loads task results from dictionary."""
        return cls.registry[t['task_name']].Results.of_dict(t)

    @classmethod
    def load_results_json(cls, s: str) -> Results:
        """Loads task results from JSON string."""
        return cls.load_results_dict(json.loads(s))

    @classmethod
    def load_results_json_file(cls, path: pathlib.Path | str) -> Results:
        """Loads task results from JSON file."""
        with open(path, 'r', encoding='utf-8') as fp:
            return cls.load_results_dict(json.load(fp))

    #: Task input.
    input: TInput

    #: Whether to cache results.
    cache: bool

    #: Cache dir.
    cache_dir: pathlib.Path | None

    def __init__(
            self,
            input: TInput,
            cache: bool | None = None,
            cache_dir: pathlib.Path | str | None = None,
            **kwargs: Any
    ) -> None:
        self.input = input
        if cache is None:
            cache = bool(os.getenv('DZAI_TASK_CACHE'))
        self.cache = bool(cache)
        if cache_dir is None:
            cache_dir = os.getenv('DZAI_TASK_CACHE_DIR')
        if cache_dir is not None:
            cache_dir = pathlib.Path(cache_dir)
        self.cache_dir = cache_dir

    def run(self) -> Results[TOutput]:
        """Run task."""
        results, status = self._make_results_trying_cached()
        assert isinstance(results, self.Results)
        if status:              # cache hit
            return results
        else:
            results = self._post_run(self._run(self._pre_run(results)))
            if (self.cache and self.cache_dir is not None):
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path = (self.cache_dir
                        / results.digest()).with_suffix('.json')
                with open(path, 'w', encoding='utf-8') as fp:
                    fp.write(results.to_json(indent=2))
                    fp.write('\n')
                _logger.debug('wrote results to cache: %s', path)
            return results

    @abc.abstractmethod
    def _run(self, results: Any) -> Results[TOutput]:
        raise NotImplementedError

    def _pre_run(self, results: Results[TOutput]) -> Results[TOutput]:
        _logger.debug('STARTING %s', self.task_name)
        return results

    def _post_run(self, results: Results[TOutput]) -> Results[TOutput]:
        _logger.debug('ENDING %s', self.task_name)
        return results

    def _make_results(self, **kwargs: Any) -> Results[TOutput]:
        return self.Results(
            task_name=self.task_name,
            output=None,
            error=None,
            **kwargs)

    def _make_results_trying_cached(self) -> tuple[Results[TOutput], bool]:
        results = self._make_results()
        if self.cache and self.cache_dir is not None:
            path = (self.cache_dir / results.digest()).with_suffix('.json')
            if path.exists():
                with open(path, 'r') as fp:
                    try:
                        cached_results = results.of_dict(json.load(fp))
                        _logger.info('cache hit: %s', path)
                        cached_results._cached = True  # type: ignore
                        return cached_results, True
                    except FileNotFoundError:
                        _logger.error(
                            'failed to load cached results: %s', path)
        return results, False
