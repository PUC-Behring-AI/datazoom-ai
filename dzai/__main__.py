# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""The Datazoom AI Toolkit command-line interface."""

from __future__ import annotations

import functools
import itertools
import logging
import os
import pathlib
import pprint
import random
import sys

import click

from . import __description__, __version__
from ._model import Collection, Itemization, Question, Variable
from ._task import QuestionMatch1, QuestionTheme1, QuestionYesNo1, Task
from ._task.classification import BulkClassification, Classification
from ._typing import (
    Any,
    Callable,
    Final,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    TypeVar,
    cast,
    override,
)

S = TypeVar('S')
T = TypeVar('T')

_logger: Final[logging.Logger] = logging.getLogger('dzai')
_logger.setLevel(logging.INFO)


@click.group(help=__description__ + '.')
@click.version_option(version=__version__)
@click.option(
    '-d', '--debug',
    is_flag=True,
    help='Enable debugging.')
@click.option(
    '-l', '--log',
    type=pathlib.Path,
    required=False,
    help='Write log to PATH.')
@click.option(
    '-m', '--module',
    metavar='MOD',
    multiple=True,
    help='Load module MOD.')
def cli(
        debug: bool,
        log: pathlib.Path | None,
        module: Sequence[str] = ()
) -> None:
    """CLI entry-point."""
    logging.basicConfig(filename=log)
    if debug:
        logging.getLogger('dzai').setLevel(logging.DEBUG)
    if module:
        import importlib
        sys.path.append(os.getcwd())
        for mod in module:
            importlib.import_module(mod)


# ---
# Flask
# ---

@cli.group(help='Flask application.')
def flask() -> None:            # noqa: D103
    pass


@flask.command(help='Start application.')
@click.option(
    '-p', '--port', 'port',
    type=int,
    default=5050,
    help='Server port.')
def start(port: int) -> None:   # noqa: D103
    from ._flask import app
    app.run(port=port, debug=True)


# ---
# Markdown
# ---

class ItemizationTypeParamType(click.ParamType):
    """Itemization class parameter."""

    name: str = 'type'

    @override
    def convert(
            self,
            value: Any,
            param: click.Parameter | None,
            ctx: click.Context | None
    ) -> type[Itemization]:
        if value == 'any' or value == 'itemization':
            return Itemization
        elif value == 'question':
            return Question
        elif value == 'variable':
            return Variable
        else:
            self.fail(f'bad type: {value}')


arg_file = click.argument(
    'file',
    type=pathlib.Path,
    nargs=-1)

arg_file1 = click.argument(
    'file',
    type=pathlib.Path)

opt_format = click.option(
    '--format',
    type=click.Choice(['jsonl', 'markdown', 'repr']),
    default='repr',
    show_default=True,
    help='Output format.')

opt_limit = click.option(
    '--limit',
    type=int,
    required=False,
    help='Maximum number of inputs to process.')

opt_output = click.option(
    '-o', '--output',
    type=pathlib.Path,
    required=False,
    help='Write results to path.')

opt_type = click.option(
    '-t', '--type',
    'type_',
    type=ItemizationTypeParamType(),
    default='any',
    help='Itemization type.')


@cli.group(help='Markdown commands.')
def markdown() -> None:         # noqa: D103
    pass


@markdown.command(help='Parse questions or variables in Markdown.')
@arg_file
@opt_format
@opt_limit
@opt_output
@opt_type
def parse(                      # noqa: D103
        file: Sequence[pathlib.Path],
        format: str,
        limit: int | None,
        output: pathlib.Path | None,
        type_: type[Itemization]
) -> None:
    if format == 'repr':
        fmt: Callable[[Question], str] = pprint.pformat
    elif format == 'jsonl':
        fmt = lambda q: q.to_json()
    elif format == 'markdown':
        fmt = lambda q: q.to_markdown()
    else:
        raise RuntimeError('should not get here')
    if output:
        fp = open(output, 'wt', encoding='utf-8')  # noqa: SIM115
        put: Callable[[Question], None] = lambda q: print(fmt(q), file=fp)
    else:
        put = lambda q: click.echo(fmt(q))
    try:
        for question in _do_parse(file, type_, limit):
            put(question)
    finally:
        if output:
            fp.close()          # pyright: ignore

# ---
# Task
# ---


@cli.group(help='Task commands.')
def task() -> None:             # noqa: D103
    pass


class ExamplesSpecParamType(click.ParamType):
    """Examples spec parameter."""

    name: str = 'examples'

    @override
    def convert(
            self,
            value: Any,
            param: click.Parameter | None,
            ctx: click.Context | None
    ) -> int | list[int] | dict[str, int]:
        import json
        try:
            spec = json.loads(value)
            if isinstance(spec, dict):
                return cast(dict[str, int], spec)
            elif isinstance(spec, list):
                return spec
            else:
                return int(spec)
        except (TypeError, ValueError):
            self.fail(f'bad examples spec: {value}')


class ModelParamType(click.ParamType):
    """Model parameter."""

    name: str = 'model'

    @override
    def convert(
            self,
            value: Any,
            param: click.Parameter | None,
            ctx: click.Context | None
    ) -> tuple[str, str | None]:
        from ._langchain import _parse_provider_model
        try:
            return _parse_provider_model(value)
        except ValueError:
            self.fail(f'bad model: {value}')


class QuestionParamType(click.ParamType):
    """Question parameter."""

    name: str = 'question'

    @override
    def convert(
            self,
            value: Any,
            param: click.Parameter | None,
            ctx: click.Context | None
    ) -> Question:
        try:
            return next(Question.of_markdown(path=value))
        except ValueError:
            self.fail(f'bad question: {value}')


class ThemesParamType(click.ParamType):
    """Themes parameter."""

    name: str = 'themes'

    @override
    def convert(
            self,
            value: Any,
            param: click.Parameter | None,
            ctx: click.Context | None
    ) -> Sequence[str]:
        try:
            return [theme.strip() for theme in str(value).split(',')]
        except ValueError:
            self.fail(f'bad themes: {value}')


opt_cache = click.option(
    '--cache / --no-cache',
    is_flag=True,
    default=True,
    show_default=True,
    help='Whether to cache results.')

opt_cache_dir = click.option(
    '--cache-dir',
    type=pathlib.Path,
    default=pathlib.Path('cache'),
    show_default=True,
    help='Cache directory.')

opt_dry_run = click.option(
    '--dry-run / --no-dry-run',
    is_flag=True,
    default=False,
    show_default=True,
    help='Dry run.')

opt_graph_type = click.option(
    '--graph-type',
    type=click.Choice(['simple', 'fancy']),
    default='fancy',
    show_default=True,
    help='Type of graph to output')

opt_ground_truth = click.option(
    '--ground-truth',
    '--gt',
    type=str,
    required=False,
    help='Ground-truth.')

opt_ground_truth_dump = click.option(
    '--ground-truth-dump / --no-ground-truth-dump',
    '--gt-dump / --no-gt-dump',
    is_flag=True,
    default=False,
    show_default=True,
    help='Dump ground-truth.')

opt_ground_truth_examples = click.option(
    '--ground-truth-examples',
    '--gt-examples',
    '--examples',
    type=ExamplesSpecParamType(),
    metavar='SPEC',
    required=False,
    help='Examples specification.')

opt_ground_truth_filter = click.option(
    '--ground-truth-filter',
    '--gt-filter',
    '--filter',
    type=str,
    multiple=True,
    help='Filter specification.')

opt_ground_truth_graph = click.option(
    '--ground-truth-graph',
    '--gt-graph',
    type=pathlib.Path,
    required=False,
    help='Write ground-truth graph to path.')

opt_ground_truth_sample = click.option(
    '--ground-truth-sample',
    '--gt-sample',
    '--sample',
    type=ExamplesSpecParamType(),
    metavar='SPEC',
    required=False,
    help='Input specification.')

opt_language = click.option(
    '--language',
    type=click.Choice(['en', 'pt']),
    default='en',
    show_default=True,
    help='Language.')

opt_model = click.option(
    '--llm',
    'provider_model',
    type=ModelParamType(),
    default=None,
    help='LLM provider and model.')

opt_matrix = click.option(
    '--matrix / --no-matrix',
    is_flag=True,
    default=False,
    show_default=True,
    help='Show confusion matrix.')

opt_question_match_examples = click.option(
    '--question-match-examples',
    type=ExamplesSpecParamType(),
    metavar='SPEC',
    required=False,
    help='Examples specification for question match test.')

opt_question_match_ground_truth = click.option(
    '--question-match-ground-truth',
    '--question-match-gt',
    type=str,
    required=False,
    help='Ground-truth for question match test.')

opt_question_match_test = click.option(
    '--question-match-test / --no-question-match-test',
    is_flag=True,
    required=False,
    show_default=True,
    help='Question match test.')

opt_report = click.option(
    '--report / --no-report',
    is_flag=True,
    default=True,
    show_default=True,
    help='Show classification report.')

opt_seed = click.option(
    '--seed',
    type=int,
    default=0,
    show_default=True,
    help='LLM seed.')

opt_true_label = click.option(
    '--true-label',
    type=str,
    required=False,
    help='True label.')

opt_temperature = click.option(
    '--temperature',
    type=float,
    default=0.,
    show_default=True,
    help='LLM temperature.')

opt_themes = click.option(
    '--themes',
    type=ThemesParamType(),
    required=True,
    help='Classification themes.')

opt_theme_examples = click.option(
    '--theme-examples',
    type=ExamplesSpecParamType(),
    metavar='SPEC',
    required=False,
    help='Examples specification for theme test.')

opt_theme_ground_truth = click.option(
    '--theme-ground-truth',
    '--theme-gt',
    type=str,
    required=False,
    help='Ground-truth for theme test.')

opt_theme_test = click.option(
    '--theme-test',
    type=ThemesParamType(),
    required=False,
    show_default=True,
    help='Theme test.')

opt_verbose = click.option(
    '--verbose / --no-verbose',
    is_flag=True,
    default=False,
    show_default=True,
    help='Be verbose.')

opt_yes_no_examples = click.option(
    '--yes-no-examples',
    type=ExamplesSpecParamType(),
    metavar='SPEC',
    required=False,
    help='Examples specification for yes/no test.')

opt_yes_no_ground_truth = click.option(
    '--yes-no-ground-truth',
    '--yes-no-gt',
    type=str,
    required=False,
    help='Ground-truth for yes/no test.')

opt_yes_no_test = click.option(
    '--yes-no-test / --no-yes-no-test',
    is_flag=True,
    default=False,
    show_default=True,
    help='Yes/no test.')


@task.command(help='Dump task information.')
@click.argument(
    'task',
    metavar='[TASK]',
    type=click.Choice(list(Task.registry.keys())),
    required=False)
def info(task: str | None) -> None:    # noqa: D103
    if task is None:
        name, descr = map(list, zip(
            *((cls.task_name, cls.task_description)
              for cls in Task.registry.values())))
        n = max(map(len, name))
        click.echo_via_pager('\n'.join(
            f'{name[i]:<{n}} : {descr[i]}' for i in range(len(name))))
    else:
        import pprint
        click.echo(pprint.pformat(Task.registry[task].describe()))


@task.command(help='Dump task results.')
@arg_file1
@opt_graph_type
@opt_matrix
@opt_output
@opt_report
def results(                    # noqa: D103
        file: pathlib.Path,
        **kwargs: Any
) -> None:
    results = Task.load_results_json_file(file)
    if isinstance(results, BulkClassification.Results):
        _do_run_tail(results, **kwargs)
    else:
        click.echo(
            f'unexpected results class: {type(results).__name__}',
            err=True)


@task.command(help='Runs answer match task.')
@arg_file
@opt_cache
@opt_cache_dir
@opt_dry_run
@opt_graph_type
@opt_ground_truth
@opt_ground_truth_dump
@opt_ground_truth_examples
@opt_ground_truth_graph
@opt_ground_truth_filter
@opt_ground_truth_sample
@opt_language
@opt_limit
@opt_matrix
@opt_model
@opt_output
@opt_question_match_examples
@opt_question_match_ground_truth
@opt_question_match_test
@opt_report
@opt_seed
@opt_temperature
@opt_theme_examples
@opt_theme_ground_truth
@opt_theme_test
@opt_type
@opt_verbose
@opt_yes_no_examples
@opt_yes_no_ground_truth
@opt_yes_no_test
def answer_match(               # noqa: D103
        file: Sequence[pathlib.Path],
        dry_run: bool,
        graph_type: str,
        ground_truth_dump: bool,
        ground_truth_graph: pathlib.Path | None,
        limit: int | None,
        matrix: bool,
        output: pathlib.Path | None,
        question_match_examples: int | dict[str, int] | None,
        question_match_ground_truth: str | None,
        question_match_test: bool,
        report: bool,
        theme_examples: int | dict[str, int] | None,
        theme_ground_truth: str | None,
        theme_test: Sequence[str] | None,
        type_: type[Itemization],
        verbose: bool,
        yes_no_examples: int | dict[str, int] | None,
        yes_no_ground_truth: str | None,
        yes_no_test: bool,
        **kwargs: Any
) -> None:
    from ._task import AnswerMatch
    input = Collection.combined_answer_product(map(
        list, map(functools.partial(
            _do_parse, type_=type_, limit=limit), ((f,) for f in file))),
        include_swap=True)
    _do_run(
        task=_make_bulk_classification_task(
            constr=AnswerMatch,
            cls=AnswerMatch,
            input=input,        # pyright: ignore
            question_match_test=(_make_question_match_task_constructor(
                question_match_examples=question_match_examples,
                question_match_ground_truth=question_match_ground_truth,
                theme_test=(_make_theme_task_constructor(
                    theme_test,
                    theme_examples=theme_examples,
                    theme_ground_truth=theme_ground_truth,
                    **kwargs) if theme_test else None),
                yes_no_test=(_make_yes_no_task_constructor(
                    yes_no_examples=yes_no_examples,
                    yes_no_ground_truth=yes_no_ground_truth,
                    **kwargs) if yes_no_test else None),
                **kwargs) if question_match_test else None),
            **kwargs),
        dry_run=dry_run,
        graph_type=graph_type,
        ground_truth_dump=ground_truth_dump,
        ground_truth_graph=ground_truth_graph,
        matrix=matrix,
        output=output,
        report=report,
        verbose=verbose)


def _make_question_match_task_constructor(
        **kwargs: Any
) -> Callable[..., QuestionMatch1]:
    _, kwargs['ground_truth'] = _make_input_and_ground_truth(
         QuestionMatch1,
         input=(),
         ground_truth=kwargs.pop('question_match_ground_truth'),
         filter_spec=(),
         sample_spec=None,
         seed=kwargs.get('seed', 0))
    kwargs['examples_spec'] = kwargs.pop('question_match_examples')
    del kwargs['ground_truth_examples']
    del kwargs['ground_truth_filter']
    del kwargs['ground_truth_sample']
    return functools.partial(QuestionMatch1, **kwargs)


@task.command(help='Runs question match task.')
@arg_file
@opt_cache
@opt_cache_dir
@opt_dry_run
@opt_graph_type
@opt_ground_truth
@opt_ground_truth_dump
@opt_ground_truth_examples
@opt_ground_truth_filter
@opt_ground_truth_graph
@opt_ground_truth_sample
@opt_language
@opt_limit
@opt_matrix
@opt_model
@opt_output
@opt_report
@opt_seed
@opt_temperature
@opt_theme_examples
@opt_theme_ground_truth
@opt_theme_test
@opt_type
@opt_verbose
@opt_yes_no_examples
@opt_yes_no_ground_truth
@opt_yes_no_test
def question_match(        # noqa: D103
        file: Sequence[pathlib.Path],
        dry_run: bool,
        graph_type: str,
        ground_truth_dump: bool,
        ground_truth_graph: pathlib.Path | None,
        limit: int | None,
        matrix: bool,
        output: pathlib.Path | None,
        report: bool,
        theme_test: Sequence[str] | None,
        theme_examples: int | dict[str, int] | None,
        theme_ground_truth: str | None,
        type_: type[Itemization],
        verbose: bool,
        yes_no_test: bool,
        yes_no_examples: int | dict[str, int] | None,
        yes_no_ground_truth: str | None,
        **kwargs: Any
) -> None:
    from ._task import QuestionMatch
    input = map(frozenset, Collection.combined_product(map(
        list, map(functools.partial(
            _do_parse, type_=type_, limit=limit),
                  ((f,) for f in file)))))
    _do_run(
        task=_make_bulk_classification_task(
            constr=QuestionMatch,
            cls=QuestionMatch,
            input=input,
            theme_test=(_make_theme_task_constructor(
                theme_test,
                theme_examples=theme_examples,
                theme_ground_truth=theme_ground_truth,
                **kwargs) if theme_test else None),
            yes_no_test=(_make_yes_no_task_constructor(
                yes_no_examples=yes_no_examples,
                yes_no_ground_truth=yes_no_ground_truth,
                **kwargs) if yes_no_test else None),
            **kwargs),
        dry_run=dry_run,
        graph_type=graph_type,
        ground_truth_dump=ground_truth_dump,
        ground_truth_graph=ground_truth_graph,
        matrix=matrix,
        output=output,
        report=report,
        verbose=verbose)


def _make_theme_task_constructor(
        themes: Sequence[str],
        **kwargs: Any
) -> Callable[..., QuestionTheme1]:
    _, kwargs['ground_truth'] = _make_input_and_ground_truth(
         QuestionTheme1,
         input=(),
         ground_truth=kwargs.pop('theme_ground_truth'),
         filter_spec=(),
         sample_spec=None,
         seed=kwargs.get('seed', 0))
    kwargs['examples_spec'] = kwargs.pop('theme_examples')
    del kwargs['ground_truth_examples']
    del kwargs['ground_truth_filter']
    del kwargs['ground_truth_sample']
    return functools.partial(QuestionTheme1, themes=themes, **kwargs)


def _make_yes_no_task_constructor(
        **kwargs: Any
) -> Callable[..., QuestionYesNo1]:
    _, kwargs['ground_truth'] = _make_input_and_ground_truth(
         QuestionYesNo1,
         input=(),
         ground_truth=kwargs.pop('yes_no_ground_truth'),
         filter_spec=(),
         sample_spec=None,
         seed=kwargs.get('seed', 0))
    kwargs['examples_spec'] = kwargs.pop('yes_no_examples')
    del kwargs['ground_truth_examples']
    del kwargs['ground_truth_filter']
    del kwargs['ground_truth_sample']
    return functools.partial(QuestionYesNo1, **kwargs)


@task.command(help='Run question theme task.')
@arg_file
@opt_cache
@opt_cache_dir
@opt_dry_run
@opt_ground_truth
@opt_ground_truth_dump
@opt_ground_truth_examples
@opt_ground_truth_filter
@opt_ground_truth_sample
@opt_language
@opt_limit
@opt_matrix
@opt_model
@opt_output
@opt_report
@opt_seed
@opt_temperature
@opt_themes
@opt_verbose
@opt_type
def question_theme(             # noqa: D103
        file: Sequence[pathlib.Path],
        dry_run: bool,
        ground_truth_dump: bool,
        limit: int | None,
        matrix: bool,
        output: pathlib.Path | None,
        report: bool,
        themes: Sequence[str],
        type_: type[Itemization],
        verbose: bool,
        **kwargs: Any
) -> None:
    from ._task import QuestionTheme
    _do_run(
        task=_make_bulk_classification_task(
            constr=QuestionTheme,
            cls=QuestionTheme,
            input=_do_parse(file, type_, limit),
            limit=limit,
            themes=themes,
            **kwargs),
        dry_run=dry_run,
        ground_truth_dump=ground_truth_dump,
        matrix=matrix,
        output=output,
        report=report,
        verbose=verbose)


@task.command(name='question-yes-no', help='Run question yes/no task.')
@arg_file
@opt_cache
@opt_cache_dir
@opt_dry_run
@opt_ground_truth
@opt_ground_truth_dump
@opt_ground_truth_examples
@opt_ground_truth_filter
@opt_ground_truth_sample
@opt_language
@opt_limit
@opt_matrix
@opt_model
@opt_output
@opt_report
@opt_seed
@opt_temperature
@opt_type
@opt_verbose
def question_yes_no(            # noqa: D103
        file: Sequence[pathlib.Path],
        dry_run: bool,
        ground_truth_dump: bool,
        limit: int | None,
        matrix: bool,
        output: pathlib.Path | None,
        report: bool,
        type_: type[Itemization],
        verbose: bool,
        **kwargs: Any
) -> None:
    from ._task import QuestionYesNo
    _do_run(
        task=_make_bulk_classification_task(
            constr=QuestionYesNo,
            cls=QuestionYesNo,
            input=_do_parse(file, type_, limit),
            limit=limit,
            **kwargs),
        dry_run=dry_run,
        ground_truth_dump=ground_truth_dump,
        matrix=matrix,
        output=output,
        report=report,
        verbose=verbose)


def _make_bulk_classification_task(
        constr: Callable[..., BulkClassification[T]],
        cls: type[BulkClassification[T]],
        input: Iterable[T],
        *args: Any,
        **kwargs: Any
) -> BulkClassification[T]:
    input, kwargs['ground_truth'] = _make_input_and_ground_truth(
         cls.subtask_class,     # pyright: ignore
         input=input,
         ground_truth=kwargs.pop('ground_truth'),
         filter_spec=kwargs.pop('ground_truth_filter'),
         sample_spec=kwargs.pop('ground_truth_sample'),
         seed=kwargs.get('seed', 0))
    limit = kwargs.pop('limit', None)
    if limit and limit > 0:
        input = input[:limit]
    kwargs['examples_spec'] = kwargs.pop('ground_truth_examples')
    return constr(input, *args, **kwargs)


def _make_input_and_ground_truth(
        cls: type[Classification[T]],
        input: Iterable[T],
        ground_truth: str | None,
        filter_spec: Sequence[str],
        sample_spec: int | Mapping[str, int] | None,
        seed: int | None
) -> tuple[list[T], Classification.GroundTruth[T] | None]:
    input = list(input)
    gt: Classification.GroundTruth[T] | None = None
    if ground_truth:
        try:
            gt = cls.load_ground_truth(ground_truth)
        except KeyError as err:
            raise click.BadParameter(
                f'bad --ground-truth: {ground_truth}') from err
        else:
            if not input:
                if filter_spec:
                    def it() -> Iterator[T]:
                        for t in itertools.chain(
                                *(s.split(';') for s in
                                  itertools.chain(filter_spec))):
                            yield from gt._csv_read_input(t.split(','))
                    input = list(it())
                elif sample_spec:
                    input = sorted(gt.sample(
                        sample_spec, rng=random.Random(seed)))  # type: ignore
    return input, gt


def _do_parse(
        paths: Sequence[pathlib.Path],
        type_: type[Itemization],
        limit: int | None = None
) -> Iterator[Question]:
    def read() -> Iterator[Question]:
        for path in paths:
            assert isinstance(path, pathlib.Path), type(path)
            if type_ is Itemization:
                yield from Question.of_markdown(path=path, exclusive=False)
            else:
                assert isinstance(type_, type)
                assert issubclass(type_, Question)
                yield from type_.of_markdown(path=path, exclusive=True)
    it = read()
    for _ in range(max(0, limit or sys.maxsize)):
        try:
            yield next(it)
        except StopIteration:
            break


def _do_run(
        task: BulkClassification[T],
        dry_run: bool | None = None,
        graph_type: str | None = None,
        ground_truth_dump: bool | None = None,
        ground_truth_graph: pathlib.Path | None = None,
        matrix: bool | None = None,
        output: pathlib.Path | None = None,
        report: bool | None = None,
        verbose: bool | None = None
) -> None:
    if dry_run:
        fmt = task.subtask_class.GroundTruth.format
        for input in task.input:
            click.echo(fmt(input, verbose=verbose))
            if verbose:
                click.echo()
        raise SystemExit(0)
    if task.ground_truth and (ground_truth_dump or ground_truth_graph):
        if ground_truth_dump:
            fmt = task.subtask_class.GroundTruth.format
            for input, label in task.ground_truth.items():
                if verbose:
                    click.echo(click.style(f'-- {label} --', bold=True))
                    click.echo(fmt(input, verbose=True))
                    click.echo()
                else:
                    click.echo(fmt(input) + '\t' + label)
        if ground_truth_graph:
            gt = task.ground_truth
            if graph_type == 'simple' and hasattr(gt, 'to_graph'):
                gt.to_graph().to_pydot().write_svg(ground_truth_graph)  # pyright: ignore
            elif hasattr(gt, 'to_pydot'):
                # gt.to_pydot().write(ground_truth_graph.with_suffix('.dot'))
                gt.to_pydot().write_svg(ground_truth_graph)  # pyright: ignore
            else:
                click.echo(
                    "don't know how to generate graph from ground-truth",
                    err=True)
        raise SystemExit(0)
    _do_run_tail(
        task.run(),             # type: ignore
        graph_type=graph_type,
        matrix=matrix,
        output=output,
        report=report)


def _do_run_tail(
        results: BulkClassification.Results,
        graph_type: str | None = None,
        matrix: bool | None = None,
        output: pathlib.Path | None = None,
        report: bool | None = None
) -> None:
    assert isinstance(results, BulkClassification.Results)
    if output:
        if str(output) == '-':
            click.echo(results.to_json(indent=2))
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.suffix == '.csv':
                results.to_ground_truth().write_csv(output)
            elif output.suffix == '.svg':
                gt = results.to_ground_truth()
                if graph_type == 'simple' and hasattr(gt, 'to_graph'):
                    gt.to_graph().to_pydot().write_svg(output)  # pyright: ignore
                elif hasattr(gt, 'to_pydot'):
                    gt.to_pydot().write_svg(output)  # pyright: ignore
                else:
                    click.echo(
                        "don't know how to generate graph from results",
                        err=True)
            else:
                with open(output, 'wt', encoding='utf-8') as fp:
                    fp.write(results.to_json(indent=2))
                    fp.write('\n')
    else:
        click.echo(results.dump())
        if results.output and results.has_ground_truth:
            if report:
                p, r, f, *_ = results.precision_recall_fscore_support()
                click.echo('======================')
                click.echo(f'  PRECISION:  {p:.4f}')
                click.echo(f'     RECALL:  {r:.4f}')
                click.echo(f'         F1:  {f:.4f}')
                click.echo('======================')
                click.echo()
                click.echo(results.classification_report(
                    digits=4, output_dict=False))
            if matrix:
                import matplotlib.pyplot as plt
                results.confusion_matrix_display()
                plt.show()


if __name__ == '__main__':
    cli()
