# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import copy
import dataclasses
import functools
import itertools
import logging
import pathlib
import random
import re

import pandas

from .._langchain import BaseChatModel, PromptTemplate, base_chat_model_of_spec
from .._typing import (
    Any,
    Callable,
    ClassVar,
    Final,
    Generic,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    NewType,
    Self,
    Sequence,
    TypeAlias,
    TypedDict,
    TypeVar,
    cast,
    override,
)
from .task import Task

_logger: Final[logging.Logger] = logging.getLogger(__name__)

T = TypeVar('T', bound=Hashable)
TInput = TypeVar('TInput', bound=Hashable)

#: Type of classification labels.
Label = NewType('Label', str)

#: Type of classification-label coercible values.
TLabel: TypeAlias = Label | str


class Classification(
        Task[TInput, Label],
        task_name='.classification'):
    """LLM-backed classification."""

    #: Type alias for classification labels.
    Label: TypeAlias = Label

    #: Type alias for classification-label coercible values.
    TLabel: TypeAlias = TLabel

    #: Classification label constructor.
    as_label = Label

    @dataclasses.dataclass(frozen=True)
    class GroundTruthPair(Generic[T]):
        """Pair associating input to true label."""

        @classmethod
        def check(cls, value: Any) -> Self:
            """Coerces value to ground-truth."""
            if isinstance(value, cls):
                return value
            else:
                try:
                    return cls(*value)
                except (TypeError, ValueError) as err:
                    raise TypeError(f'bad {cls.__name__}: {value}') from err

        @classmethod
        def normalize_input(cls, input: T) -> T:
            """Normalize input."""
            return input

        #: Input.
        input: T

        #: True label.
        label: Label

        def __post_init__(self) -> None:
            object.__setattr__(
                self, 'input', self.normalize_input(self.input))

    #: Type alias for ground-truth coercible values.
    TGroundTruthPair: TypeAlias = GroundTruthPair[T] | tuple[T, TLabel]

    class GroundTruth(Mapping[T, Label]):
        """Mapping of inputs to labels."""

        class Spec(TypedDict):
            """Ground-truth registry specification."""
            task: type[Classification]
            name: str
            path: pathlib.Path

        #: The type of entries (pairs) in ground-truth.
        ground_truth_pair_class: ClassVar[
            type[Classification.GroundTruthPair[T]]]  # pyright: ignore

        @classmethod
        def __init_subclass__(
                cls,
                register: Iterable[Spec] | None = None,
                ground_truth_pair_class: type[
                    Classification.GroundTruthPair[T]] | None = None,
                **kwargs: Any
        ) -> None:
            super().__init_subclass__(**kwargs)
            if register is not None:
                for spec in register:
                    assert isinstance(spec['task'], type)
                    assert issubclass(spec['task'], Classification)
                    spec['task'].ground_truth_registry[    # type: ignore
                        spec['name']] = functools.partial(
                            cls.of_csv_file, spec['path'])
            if ground_truth_pair_class is None:
                ground_truth_pair_class = getattr(
                    cls, 'ground_truth_pair_class',
                    Classification.GroundTruthPair)
            assert isinstance(ground_truth_pair_class, type)
            assert issubclass(
                ground_truth_pair_class, Classification.GroundTruthPair)
            cls.ground_truth_pair_class = ground_truth_pair_class

        @classmethod
        def check(cls, value: Any) -> Self:
            """Coerces value to ground-truth map."""
            if isinstance(value, cls):
                return value
            elif isinstance(value, Mapping):
                value = value.items()
            try:
                return cls(map(cls.ground_truth_pair_class.check, value))
            except (TypeError, ValueError) as err:
                raise TypeError(f'bad {cls.__name__}: {value}') from err

        @classmethod
        def normalize_input(cls, input: T) -> T:
            """Normalize input."""
            return cls.ground_truth_pair_class.normalize_input(input)

        #: The underlying map.
        _map: dict[T, Label]

        def __init__(
                self,
                items: Iterable[
                    Classification.TGroundTruthPair[T]]  # pyright: ignore
        ) -> None:
            self._map = {gt.input: gt.label for gt in map(
                self.ground_truth_pair_class.check, items)}

        def __contains__(self, k: Any) -> bool:
            return self.normalize_input(k) in self._map

        def __getitem__(self, k: T) -> Label:
            return self._map[self.normalize_input(k)]

        def __iter__(self) -> Iterator[T]:
            return iter(self._map)

        def __len__(self) -> int:
            return len(self._map)

        def __str__(self) -> str:
            return str(self._map)

        def contains(self, pair: Classification.GroundTruthPair[T]) -> bool:
            """Tests whether ground-truth pair in ground-truth map."""
            return pair.input in self and self[pair.input] == pair.label

        def pairs(self) -> Iterator[Classification.GroundTruthPair[T]]:
            """Iterate over all ground-truth pairs in ground-truth map."""
            return map(
                self.ground_truth_pair_class.check, self._map.items())

        def extend(
                self,
                items: Iterable[
                    Classification.TGroundTruthPair[T]]  # pyright: ignore
        ) -> Self:
            """Extends ground-truth with items."""
            return type(self)(itertools.chain(self.pairs(), items))

        @classmethod
        def of_csv_file(
                cls,
                path: pathlib.Path | str,
                fallback_label: str | None = None,
                **kwargs: Any
        ) -> Self:
            """Reads ground-truth object from CSV file."""
            import csv
            with open(path, 'rt', encoding='utf-8', newline='') as fp:
                fp.readline()  # skip header
                gt = cls(map(cls._of_csv_file_convert, filter(  # type: ignore
                    bool, csv.reader(fp, **kwargs))))
                if fallback_label is not None:
                    return cls._of_csv_file_patch_fallback_label(
                        gt, fallback_label)
                else:
                    return gt

        @classmethod
        def _of_csv_file_patch_fallback_label(
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            return ground_truth

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> Classification.TGroundTruthPair[T]:  # pyright: ignore
            raise NotImplementedError

        def to_dataframe(self) -> pandas.DataFrame:
            """Converts ground-truth to data frame."""
            raise NotImplementedError

        def to_summary_dataframe(self) -> pandas.DataFrame:
            """Converts ground-truth to summary data frame."""
            df = self.to_dataframe()
            return pandas.concat(
                [df['label'].value_counts(),
                 df['label'].value_counts(normalize=True)],
                axis=1)

        def _repr_markdown_(self) -> Any:
            return self.to_summary_dataframe().to_markdown()

        def label_counts(self) -> dict[Label, int]:
            """Gets the total counts of distinct labels."""
            import collections
            t = collections.defaultdict(lambda: 0)  # type: ignore
            for label in self.values():
                t[label] += 1
            return t

        def label_proportions(self) -> dict[Label, float]:
            """Gets the proportion of distinct labels."""
            return {label: n / len(self)
                    for label, n in self.label_counts().items()}

        def sample(
                self,
                spec: int | Mapping[TLabel, int] = 1,
                exclude: Callable[[T], bool] | None = None,
                rng: random.Random | None = None
        ) -> Classification.GroundTruth[T]:
            """Gets a random sample of ground-truth pairs."""
            rng = cast(random.Random, rng or random)

            def it() -> Iterator[tuple[T, Label]]:
                items = [x for x in self._map.items()
                         if not (exclude and exclude(x[0]))]
                items.sort()
                if isinstance(spec, int):
                    yield from rng.sample(items, spec)
                else:
                    for label, size in spec.items():
                        population = [x for x in items if x[1] == label]
                        if len(population) < size:
                            raise ValueError(
                                f'not enough pairs with label: {label}')
                        yield from rng.sample(population, size)
            res = list(map(self.ground_truth_pair_class.check, it()))
            rng.shuffle(res)
            return type(self)(res)

        def disjoint_samples(
                self,
                specs: Iterable[int | Mapping[TLabel, int]] = (1,),
                rng: random.Random | None = None
        ) -> Sequence[Classification.GroundTruth[T]]:
            """Gets disjoint random samples of ground-truth pairs."""
            def it() -> Iterator[Classification.GroundTruth[T]]:
                seen: set[T] = set()
                for spec in specs:
                    sample = self.sample(
                        spec, exclude=seen.__contains__, rng=rng)
                    yield sample
                    seen.update(sample.keys())
            return list(it())

        def shrink(
                self,
                size: int,
                rng: random.Random | None = None
        ) -> Classification.GroundTruth[T]:
            """Shrinks ground-truth trying to keep label proportions."""
            assert size < len(self)
            return self.sample(
                {label: round(size * p) for label, p in
                 self.label_proportions().items()}, rng=rng)

    #: Type alias for ground-truth map coercible values.
    TGroundTruth: TypeAlias = Mapping[T, Label] | Iterable[TGroundTruthPair[T]]

    @dataclasses.dataclass(kw_only=True)
    class Results(Task.Results[Label]):
        """LLM-backed classification task results."""

        #: LLM model dump (obtained via LangChain).
        model_dump: dict[str, Any]

        #: The language tag used in the task.
        language: str

        #: The prompt string used in the task.
        prompt: str

        #: True label (if known).
        true_label: Label | None = None

        #: LLM message model dump (obtained via LangChain).
        message_model_dump: dict[str, Any] | None = None

        #: Message text (obtained via LangChain).
        message_text: str | None = None

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            if self.output is not None:
                t['output'] = self.output
            t['model_dump'] = self.model_dump
            t['language'] = self.language
            t['prompt'] = self.prompt
            t['true_label'] = self.true_label
            t['message_model_dump'] = self.message_model_dump
            t['message_text'] = self.message_text
            return t

        @override
        def digest(self) -> str:
            return self._hexdigest(
                self.model_dump,
                self.language,
                self.prompt)

        @property
        def _mmd(self) -> dict[str, dict[str, Any]]:
            if self.message_model_dump is None:
                raise ValueError('no message model dump')
            return self.message_model_dump

        @property
        def _mmd_response_metadata(self) -> dict[str, dict[str, Any]]:
            return self._mmd['response_metadata']

        @property
        def model_provider(self) -> str:
            """The model provider."""
            return self._mmd_response_metadata['model_provider']  # type: ignore

        @property
        def model_name(self) -> str:
            """The model name."""
            return self._mmd_response_metadata['model_name']  # type: ignore

        @property
        def _mmd_usage_metadata(self) -> dict[str, Any]:
            return self._mmd['usage_metadata']

        @property
        def input_tokens(self) -> int:
            """The input token count."""
            return self._mmd_usage_metadata['input_tokens']  # type: ignore

        @property
        def output_tokens(self) -> int:
            """The output token count."""
            return self._mmd_usage_metadata['output_tokens']  # type: ignore

        @property
        def total_tokens(self) -> int:
            """The total token count."""
            return self._mmd_usage_metadata['total_tokens']  # type: ignore

    #: Default language tag.
    default_language: ClassVar[str] = 'en'

    #: Default prompt templates (indexed by language tag).
    default_prompt_templates: ClassVar[dict[str, PromptTemplate]]

    #: Classification labels (must be set in subclass).
    labels: ClassVar[tuple[Label, ...]]

    #: Ground-truth registry.
    ground_truth_registry: Mapping[
        str, Callable[..., Classification.GroundTruth[TInput]]]

    @classmethod
    def __init_subclass__(
            cls,
            task_name: str,
            task_description: str | None = None,
            default_prompt_templates: dict[
                str, PromptTemplate] | None = None,
            labels: Sequence[Label] | None = None,
            ground_truth_registry: dict[str, Callable[
                [], Classification.GroundTruth[TInput]]] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init_subclass__(
            task_name=task_name,
            task_description=task_description,
            **kwargs)
        if default_prompt_templates:
            cls.default_prompt_templates = copy.copy(
                default_prompt_templates)
        else:
            import importlib.resources
            with importlib.resources.path('dzai._task.prompts', '') as dir:
                cls.default_prompt_templates = {}
                pat = re.compile(re.escape(cls.task_name) + r'-(\w+)$')
                for path in dir.glob(cls.task_name + '*.mustache'):
                    assert path.suffix == '.mustache', path.suffix
                    m = pat.match(path.stem)
                    if m is None:
                        continue
                    cls.default_prompt_templates[m.group(1)] =\
                        PromptTemplate.from_file(
                            path, template_format='mustache')
        if labels is not None:
            cls.labels = tuple(labels)
        if ground_truth_registry is not None:
            cls.ground_truth_registry = copy.copy(ground_truth_registry)
        else:
            cls.ground_truth_registry = {}

    @classmethod
    @override
    def _dump(cls) -> Iterator[tuple[str, Any]]:
        yield from super()._dump()
        yield 'default_language', cls.default_language
        yield 'default_prompt_templates', cls.default_prompt_templates
        yield 'labels', cls.labels
        yield 'ground_truth_registry', cls.ground_truth_registry

    @classmethod
    def load_ground_truth(
            cls,
            name: str,
            *args: Any,
            **kwargs: Any
    ) -> GroundTruth[TInput]:
        """Loads registered ground-truth."""
        return cls.ground_truth_registry[name](*args, **kwargs)

    #: Examples.
    examples: Sequence[GroundTruthPair[TInput]]

    #: True label (if known).
    true_label: Label | None

    #: Language tag.
    language: str

    #: Prompt template.
    prompt_template: PromptTemplate

    #: The underlying language model.
    _llm: BaseChatModel

    def __init__(
            self,
            input: TInput,
            examples: TGroundTruth[TInput] | None = None,
            ground_truth: TGroundTruth[TInput] | None = None,
            ground_truth_fallback_label: TLabel | None = None,
            true_label: TLabel | None = None,
            language: str | None = None,
            prompt_template: PromptTemplate | str | None = None,
            skip_biased_examples: bool | None = None,
            llm: BaseChatModel | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(input, **kwargs)
        self.examples = self._check_examples(examples, skip_biased_examples)
        if true_label is None and ground_truth is not None:
            true_label = self.GroundTruth.check(ground_truth).get(
                self.input, ground_truth_fallback_label)  # type: ignore
        self.true_label = self._check_true_label(true_label)
        self.language = self._check_language(language)
        self.prompt_template = self._check_prompt_template(
            prompt_template, self.language)
        # These conflict with LangChain parameters:
        kwargs.pop('cache', None)
        kwargs.pop('cache_dir', None)
        self._llm = base_chat_model_of_spec(llm, **kwargs)

    def _check_examples(
            self,
            examples: TGroundTruth[TInput] | None,
            skip_biased: bool | None,
    ) -> Sequence[GroundTruthPair[TInput]]:
        if isinstance(examples, Mapping):
            examples = examples.items()  # pyright: ignore
        if skip_biased is False:
            return list(examples or [])  # type: ignore
        else:
            return list(map(self.GroundTruthPair.check, (examples or [])))

    def _check_true_label(
            self,
            true_label: TLabel | None
    ) -> Label | None:
        return Label(true_label) if true_label is not None else None

    def _check_language(self, language: str | None) -> str:
        if language is None:
            return self.default_language
        else:
            return language

    def _check_prompt_template(
            self,
            prompt_template: PromptTemplate | str | None,
            language: str
    ) -> PromptTemplate:
        if prompt_template is None:
            return self.default_prompt_templates[language]
        elif isinstance(prompt_template, PromptTemplate):
            return prompt_template
        else:
            return PromptTemplate.from_template(
                prompt_template, format='mustache')

    @property
    def _llm_provider_and_model_name(self) -> str:
        t = self._llm._get_ls_params()
        return (t.get('ls_provider', 'unknown') + '-'
                + t.get('ls_model_name', 'unknown'))

    def _pre_invoke(self, input: str) -> str:
        _logger.debug(
            'invoking model <%s> with input:\n%s',
            self._llm_provider_and_model_name, input)
        return input

    def _post_invoke(self, output: str) -> str:
        _logger.debug(
            'model <%s> output:\n%s',
            self._llm_provider_and_model_name, output)
        return output

    @abc.abstractmethod
    def _generate_llm_input(self) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def _parse_llm_output(self, text: str) -> Label:
        if text not in self.labels:
            raise ValueError(f'no such classification label: {text}')
        return cast(Label, text)

    @override
    def _make_results(self, /, **kwargs: Any) -> Results:
        return super()._make_results(  # type: ignore
            model_dump=self._llm.model_dump(exclude_unset=True),
            language=self.language,
            prompt=self._generate_llm_input(),
            true_label=self.true_label,
            **kwargs)

    @override
    def _run(self, results: Any) -> Results:
        assert isinstance(results, Classification.Results)
        assert results.prompt is not None
        message = self._llm.invoke(self._pre_invoke(results.prompt))
        results.message_model_dump = message.model_dump()
        results.message_text = message.text
        try:
            predicted_label = self._parse_llm_output(
                self._post_invoke(message.text))
        except ValueError as err:
            _logger.error(err)
            results.error = str(err)
            raise self.Error(
                results.error, results=results) from err  # pyright: ignore
        else:
            assert predicted_label in self.labels
            results.output = predicted_label
        assert (results.output is None
                or results.output in self.labels), results.output
        return results


class BooleanClassification(
        Classification[TInput],
        task_name='.boolean-classification'):
    """LLM-backed boolean (yes/no) classification."""

    #: The "yes" label.
    YES: ClassVar[Classification.Label] = Label('yes')

    #: The "no" label.
    NO: ClassVar[Classification.Label] = Label('no')

    #: Boolean classification labels.
    labels = (NO, YES)

    _re_label: ClassVar[re.Pattern[str]] =\
        re.compile(r'(yes|no|sim|não)', re.IGNORECASE)

    _tr_text_to_label: ClassVar[dict[str, dict[str, Label]]] =\
        {'en': {'yes': YES, 'no': NO},
         'pt': {'sim': YES, 'não': NO}}

    _tr_label_to_text: ClassVar[dict[str, dict[Label, str]]] =\
        {'en': {YES: 'yes', NO: 'no'},
         'pt': {YES: 'sim', NO: 'não'}}

    def _label_to_text(self, label: Label) -> str:
        return self._tr_label_to_text[self.language].get(label, label)

    def _text_to_label(self, text: str) -> Label:
        m = self._re_label.match(text.strip())
        if m is None:
            raise ValueError(
                f'failed to parse (yes/no) label from: {text}')
        out = m.group(1).lower()
        try:
            label = Label(self._tr_text_to_label[self.language][out])
        except KeyError:
            raise ValueError(
                f'failed to parse {self.language} label from: {text}')
        assert label in self.labels, (label, self.labels)
        return label

    @override
    def _parse_llm_output(self, text: str) -> Label:
        return super()._parse_llm_output(self._text_to_label(text))


class BulkClassification(
        Task[Sequence[TInput], Sequence[Classification.Results]],
        task_name='.bulk-classification'):
    """LLM-backed bulk classification."""

    @dataclasses.dataclass(kw_only=True)
    class Results(Task.Results[Sequence[Classification.Results]]):
        """LLM-backed bulk classification task results."""

        # The class of results generated by subtasks.
        subtask_results_class: ClassVar[type[Classification.Results]]

        @classmethod
        def __init_subclass__(
                cls,
                subtask_results_class: type[
                    Classification.Results] | None = None,
                **kwargs: Any
        ) -> None:
            super().__init_subclass__(**kwargs)
            if subtask_results_class is None:
                subtask_results_class = cls.subtask_results_class
            assert isinstance(subtask_results_class, type)
            assert issubclass(subtask_results_class, Classification.Results)
            cls.subtask_results_class = subtask_results_class

        #: The classification labels.
        labels: tuple[Classification.Label, ...]

        #: Whether ground-truth is available.
        has_ground_truth: bool = False

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                output=[cls.subtask_results_class.of_dict(out)
                        for out in kwargs.pop('output')],
                labels=tuple(kwargs.pop('labels')),
                has_ground_truth=bool(kwargs.pop('has_ground_truth')),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            if self.output is not None:
                t['output'] = [out.to_dict() for out in self.output]
            t['labels'] = self.labels
            t['has_ground_truth'] = self.has_ground_truth
            return t

        def to_dataframe(self) -> Any:
            """Converts results to data frame."""
            assert self.output is not None
            return pandas.DataFrame(
                dict(self._to_dataframe_helper(t)) for t in self.output)

        def _to_dataframe_helper(
                self,
                results: Classification.Results
        ) -> Iterator[tuple[str, Any]]:
            yield 'model_name', results.model_name
            yield 'model_provider', results.model_provider
            yield from self._to_dataframe(results)
            yield 'predicted_label', results.output
            yield 'true_label', results.true_label
            yield 'error', results.error
            yield 'input_tokens', results.input_tokens
            yield 'output_tokens', results.output_tokens
            yield 'total_tokens', results.total_tokens

        def _to_dataframe(
                self,
                results: Classification.Results
        ) -> Iterator[tuple[str, Any]]:
            return iter([])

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

        @override
        def digest(self) -> str:
            return self._hexdigest(
                *(res.digest() for res in (self.output or ())),
                bool(self.has_ground_truth))

        @override
        def _dump(self) -> Iterator[str]:
            yield f'== {self.task_name} ({", ".join(self.labels)}) =='
            yield ''
            for i, results in enumerate(self.output or (), 1):
                yield f'-- {i} --'
                yield results.dump()
                yield ''

        def _iterate_output_attr(self, name: str) -> Iterator[Any]:
            assert self.output is not None
            return (getattr(t, name) for t in self.output)

        def _sum_output_attr(self, name: str) -> int | float:
            return sum(self._iterate_output_attr(name))  # type: ignore

        @property
        def input_tokens(self) -> int:
            """The input token count."""
            return self._sum_output_attr('input_tokens')  # type: ignore

        @property
        def output_tokens(self) -> int:
            """The output token count."""
            return self._sum_output_attr('output_tokens')  # type: ignore

        @property
        def total_tokens(self) -> int:
            """The total token count."""
            return self._sum_output_attr('total_tokens')  # type: ignore

        def _check_labels_and_ground_truth(self) -> None:
            if not self.labels:
                raise ValueError('no labels')
            if self.has_ground_truth is False:
                raise ValueError('no ground truth')

        @property
        def predicted_labels(self) -> Sequence[Label]:
            """The predicted labels of all sub-task results."""
            self._check_labels_and_ground_truth()
            assert self.output is not None
            return [t.output for t in self.output if t.output is not None]

        @property
        def predicted_indices(self) -> Sequence[int]:
            """The predicted labels as indices."""
            assert self.labels is not None
            return list(map(self.labels.index, self.predicted_labels))

        @property
        def true_labels(self) -> Sequence[Label]:
            """The true labels of all sub-task results."""
            self._check_labels_and_ground_truth()
            assert self.output is not None
            return [t.true_label for t in self.output  # type: ignore
                    if t.output is not None]

        @property
        def true_indices(self) -> Sequence[int]:
            """The true labels as indices."""
            assert self.labels is not None
            return list(map(self.labels.index, self.true_labels))

        def accuracy_score(self, **kwargs: Any) -> float:
            """Gets the accuracy score of results."""
            from sklearn.metrics import accuracy_score
            return cast(float, accuracy_score(
                self.true_labels,
                self.predicted_labels,
                **kwargs))

        def precision_score(self, **kwargs: Any) -> float:
            """Gets the precision score of results."""
            from sklearn.metrics import precision_score
            return cast(float, precision_score(
                self.true_indices,
                self.predicted_indices,
                pos_label=kwargs.pop('pos_label', 1),
                zero_division=kwargs.pop('zero_division', 0.),
                average=kwargs.pop(
                    'average',
                    'binary' if len(self.labels) == 2 else 'weighted'),
                **kwargs))

        def recall_score(self, **kwargs: Any) -> float:
            """Gets the recall score of results."""
            from sklearn.metrics import recall_score
            return cast(float, recall_score(
                self.true_indices,
                self.predicted_indices,
                pos_label=kwargs.pop('pos_label', 1),
                zero_division=kwargs.pop('zero_division', 0.),
                average=kwargs.pop(
                    'average',
                    'binary' if len(self.labels) == 2 else 'weighted'),
                **kwargs))

        def f1_score(self, **kwargs: Any) -> float:
            """Gets the recall score of results."""
            from sklearn.metrics import f1_score
            return cast(float, f1_score(
                self.true_indices,
                self.predicted_indices,
                pos_label=kwargs.pop('pos_label', 1),
                zero_division=kwargs.pop('zero_division', 0.),
                average=kwargs.pop(
                    'average',
                    'binary' if len(self.labels) == 2 else 'weighted'),
                **kwargs))

        def precision_recall_fscore_support(
                self,
                **kwargs: Any,
        ) -> tuple[Any, Any, Any, Any]:
            """Gets precision, recall, F-measure, and support of results."""
            from sklearn.metrics import (
                precision_recall_fscore_support,
            )
            return cast(
                tuple[Any, Any, Any, Any],
                precision_recall_fscore_support(
                    self.true_indices,
                    self.predicted_indices,
                    pos_label=kwargs.pop('pos_label', 1),
                    zero_division=kwargs.pop('zero_division', 0.),
                    average=kwargs.pop(
                        'average',
                        'binary' if len(self.labels) == 2 else 'weighted'),
                    **kwargs))

        def classification_report(self, **kwargs: Any) -> str | dict[str, Any]:
            """Gets the classification report of results."""
            from sklearn.metrics import (
                classification_report,
            )
            return cast(
                str | dict[str, Any],
                classification_report(
                    self.true_labels,
                    self.predicted_labels,
                    zero_division=kwargs.pop('zero_division', 0.),
                    output_dict=kwargs.pop('output_dict', True),
                    **kwargs))

        def confusion_matrix(self, **kwargs: Any) -> Any:
            """Gets the confusion matrix of results."""
            from sklearn.metrics import confusion_matrix
            return confusion_matrix(
                self.true_labels,
                self.predicted_labels,
                labels=self.labels,
                **kwargs)

        def confusion_matrix_display(self, **kwargs: Any) -> Any:
            """Gets the confusion matrix display of results."""
            from sklearn.metrics import (
                ConfusionMatrixDisplay,
            )
            return ConfusionMatrixDisplay.from_predictions(
                self.true_labels,
                self.predicted_labels,
                labels=self.labels,
                **kwargs)

    # The class of the subtask to be run in bulk.
    subtask_class: ClassVar[type[Classification[TInput]]]  # pyright: ignore

    @classmethod
    def __init_subclass__(
            cls,
            task_name: str,
            task_description: str | None = None,
            subtask_class: type[Classification[TInput]] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init_subclass__(
            task_name=task_name,
            task_description=task_description,
            **kwargs)
        if subtask_class is None:
            subtask_class = cls.subtask_class
        assert isinstance(subtask_class, type)
        assert issubclass(subtask_class, Classification)
        cls.subtask_class = subtask_class

    @classmethod
    @override
    def _dump(cls) -> Iterator[tuple[str, Any]]:
        yield from super()._dump()
        yield 'subtask_class', cls.subtask_class.task_name

    #: Ground-truth map.
    ground_truth: Classification.GroundTruth[TInput] | None

    #: Fallback label (to be assumed for inputs not found in ground-truth).
    ground_truth_fallback_label: Label | None

    #: Callback used to build a classification task from the given input.
    _subtask_cb: Callable[[TInput], Classification[TInput]]

    def __init__(
            self,
            input: Sequence[TInput],
            ground_truth: Classification.TGroundTruth[  # pyright: ignore
                TInput] | None = None,
            ground_truth_fallback_label: TLabel | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(list(input), **kwargs)
        self.ground_truth = self._check_ground_truth(ground_truth)
        self.ground_truth_fallback_label =\
            self._check_ground_truth_fallback_label(
                ground_truth_fallback_label)
        self._subtask_cb = self._make_subtask_cb(
            ground_truth=self.ground_truth,
            ground_truth_fallback_label=self.ground_truth_fallback_label,
            **kwargs)
        ##
        # FIXME: We're deliberately *not* using the cache in the bulk case.
        # To make it work, we need to be able to differentiate between
        # results generated from different inputs, which is currently not
        # supported.
        ##
        self.cache = False

    def _check_ground_truth(
            self,
            ground_truth: Classification.TGroundTruth[  # pyright: ignore
                TInput] | None
    ) -> Classification.GroundTruth[TInput] | None:
        if ground_truth is not None:
            return self.subtask_class.GroundTruth.check(ground_truth)
        else:
            return None

    def _check_ground_truth_fallback_label(
            self,
            ground_truth_fallback_label: TLabel | None
    ) -> Label | None:
        return ground_truth_fallback_label  # type: ignore

    def _make_subtask_cb(
            self,
            **kwargs: Any
    ) -> Callable[[TInput], Classification[TInput]]:
        def cb(input: TInput) -> Classification[TInput]:
            return self._make_subtask(input, **kwargs)
        return cb

    def _make_subtask(
            self,
            input: TInput,
            **kwargs: Any
    ) -> Classification[TInput]:
        return self.subtask_class(input, **kwargs)

    @override
    def _make_results(self, /, **kwargs: Any) -> Results:
        return super()._make_results(  # type: ignore
            labels=self.subtask_class.labels,
            has_ground_truth=bool(self.ground_truth),
            **kwargs)

    @override
    def _run(self, results: Any) -> Results:
        try:
            import tqdm
            progress: Callable[[Any], Any] = (lambda x: tqdm.tqdm(list(x)))
        except ImportError:
            progress = (lambda x: x)
        assert isinstance(results, BulkClassification.Results)
        assert results.output is None
        results.output = []
        for input in progress(self.input):
            try:
                task = self._subtask_cb(input)
                results.output.append(task.run())  # type: ignore
            except self.Error as err:
                assert err.results is not None
                results.error = str(err)  # last error message
                results.output.append(err.results)  # type: ignore
        return results

    @classmethod
    def evaluate(
            cls,
            input: Sequence[TInput],
            provider_model: Iterable[tuple[str, str]],
            languages: Iterable[str] | None = None,
            examples: Classification.TGroundTruth[  # pyright: ignore
                TInput] | None = None,
            ground_truth: Classification.TGroundTruth[  # pyright: ignore
                TInput] | None = None,
            output_dir: pathlib.Path | None = None,
            **kwargs: Any
    ) -> None:
        """Evaluates bulk classification task using different setups."""
        setups = itertools.product(
            provider_model,
            languages or ['en'],
            [True, False] if examples else [False])
        for (provider, model), language, use_examples in setups:
            task = cls(
                input,
                provider=provider,
                model=model,
                language=language,
                examples=examples if use_examples else None,
                ground_truth=ground_truth,
                cache_dir=kwargs.pop('cache_dir', 'cache'),
                cache=kwargs.pop('cache', True),
                temperature=kwargs.pop('temperature', 0.),
                seed=kwargs.pop('seed', 0),
                **kwargs)
            results = task.run()
            assert isinstance(results, cls.Results)
            filename = pathlib.Path(
                f'{provider}-{model}-{language}-'
                f'{"ex" if use_examples else "noex"}.json')
            output_dir = pathlib.Path(output_dir or '.')
            output_dir.mkdir(parents=True, exist_ok=True)
            path = output_dir / filename
            with open(path, 'w', encoding='utf-8') as fp:
                fp.write(results.to_json(indent=2))
                fp.write('\n')


Classification.GroundTruth.ground_truth_pair_class = (  # type: ignore
    Classification.GroundTruthPair)
