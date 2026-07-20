# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""The Datazoom AI Toolkit command-line interface."""

from __future__ import annotations

import functools
import logging
import os
import pathlib
import pprint
import random
import sys

import click
import tabulate

from . import __description__, __version__
from ._model import Itemization, Question, Variable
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

logging.basicConfig()
_logger: Final[logging.Logger] = logging.getLogger('dzai')
_logger.setLevel(logging.INFO)


@click.group(help=__description__ + '.')
@click.version_option(version=__version__)
@click.option(
    '-d', '--debug',
    is_flag=True,
    help='Enable debugging.')
@click.option(
    '-m', '--module',
    metavar='MOD',
    multiple=True,
    help='Load module MOD.')
def cli(debug: bool, module: Sequence[str] = ()) -> None:
    """CLI entry-point."""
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
    def convert(                # noqa: D102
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
    metavar='FILE',
    help='Write results to FILE.')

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
    def convert(                # noqa: D102
            self,
            value: Any,
            param: click.Parameter | None,
            ctx: click.Context | None
    ) -> int | dict[str, int]:
        import json
        try:
            spec = json.loads(value)
            if isinstance(spec, dict):
                return cast(dict[str, int], spec)
            else:
                return int(spec)
        except (TypeError, ValueError):
            self.fail(f'bad examples spec: {value}')


class ModelParamType(click.ParamType):
    """Model parameter."""

    name: str = 'model'

    @override
    def convert(                # noqa: D102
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
    def convert(                # noqa: D102
            self,
            value: Any,
            param: click.Parameter | None,
            ctx: click.Context | None
    ) -> Question:
        try:
            return next(Question.of_markdown_file(value))
        except ValueError:
            self.fail(f'bad question: {value}')


class ThemesParamType(click.ParamType):
    """Themes parameter."""

    name: str = 'themes'

    @override
    def convert(                # noqa: D102
            self,
            value: Any,
            param: click.Parameter | None,
            ctx: click.Context | None
    ) -> Sequence[str]:
        try:
            return [theme.strip() for theme in str(value).split(',')]
        except ValueError:
            self.fail(f'bad themes: {value}')


arg_task = click.argument(
    'task',
    metavar='[TASK]',
    type=click.Choice(list(Task.registry.keys())),
    required=False)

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
    help='Dry run.')

opt_examples = click.option(
    '--examples',
    type=ExamplesSpecParamType(),
    metavar='SPEC',
    required=False,
    help='Examples specification.')

opt_ground_truth = click.option(
    '--ground-truth',
    type=str,
    required=False,
    help='Ground-truth.')

opt_ground_truth_fallback_label = click.option(
    '--ground-truth-fallback-label',
    type=str,
    required=False,
    help='Ground-truth fallback label.')

opt_language = click.option(
    '--language',
    type=click.Choice(['en', 'pt']),
    default='en',
    help='Language.')

opt_model = click.option(
    '--llm',
    'provider_model',
    type=ModelParamType(),
    default=None,
    show_default=True,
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
    type=str,
    required=False,
    help='Ground-truth for question match test.')

opt_question_match_ground_truth_fallback_label = click.option(
    '--question-match-ground-truth-fallback-label',
    type=str,
    required=False,
    help='Ground-truth fallback label for question match test.')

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
    type=str,
    required=False,
    help='Ground-truth for theme test.')

opt_theme_ground_truth_fallback_label = click.option(
    '--theme-ground-truth-fallback-label',
    type=str,
    required=False,
    help='Ground-truth fallback label for theme test.')

opt_theme_test = click.option(
    '--theme-test',
    type=ThemesParamType(),
    required=False,
    help='Theme test.')

opt_yes_no_examples = click.option(
    '--yes-no-examples',
    type=ExamplesSpecParamType(),
    metavar='SPEC',
    required=False,
    help='Examples specification for yes/no test.')

opt_yes_no_ground_truth = click.option(
    '--yes-no-ground-truth',
    type=str,
    required=False,
    help='Ground-truth for yes/no test.')

opt_yes_no_ground_truth_fallback_label = click.option(
    '--yes-no-ground-truth-fallback-label',
    type=str,
    required=False,
    help='Ground-truth fallback label for yes/no test.')

opt_yes_no_test = click.option(
    '--yes-no-test / --no-yes-no-test',
    is_flag=True,
    default=False,
    show_default=True,
    help='Yes/no test.')


@task.command(help='Dump task information.')
@arg_task
def info(task: str | None) -> None:    # noqa: D103
    if task is None:
        click.echo(tabulate.tabulate(
            [(cls.task_name, cls.task_description)
             for cls in Task.registry.values()],
            headers=('task', 'description')))
    else:
        import pprint
        click.echo(pprint.pformat(Task.registry[task].dump()))


@task.command(help='Dump task results.')
@arg_file1
@opt_matrix
@opt_report
def results(                    # noqa: D103
        file: pathlib.Path,
        matrix: bool,
        report: bool
) -> None:
    results = Task.load_results_json_file(file)
    click.echo(results.dump())
    if (isinstance(results, BulkClassification.Results)
            and results.has_ground_truth):
        if report:
            click.echo()
            click.echo(results.classification_report(output_dict=False))
        if matrix:
            import matplotlib.pyplot as plt
            results.confusion_matrix_display()
            plt.show()


@task.command(help='Runs answer match task.')
@arg_file
@opt_cache
@opt_cache_dir
@opt_dry_run
@opt_examples
@opt_ground_truth
@opt_ground_truth_fallback_label
@opt_language
@opt_limit
@opt_matrix
@opt_model
@opt_output
@opt_question_match_examples
@opt_question_match_ground_truth
@opt_question_match_ground_truth_fallback_label
@opt_question_match_test
@opt_report
@opt_seed
@opt_temperature
@opt_theme_examples
@opt_theme_ground_truth
@opt_theme_ground_truth_fallback_label
@opt_theme_test
@opt_type
@opt_yes_no_examples
@opt_yes_no_ground_truth
@opt_yes_no_ground_truth_fallback_label
@opt_yes_no_test
def answer_match(               # noqa: D103
        file: Sequence[pathlib.Path],
        dry_run: bool,
        limit: int | None,
        matrix: bool,
        output: pathlib.Path | None,
        question_match_examples: int | dict[str, int] | None,
        question_match_ground_truth: str | None,
        question_match_ground_truth_fallback_label: str | None,
        question_match_test: bool,
        report: bool,
        theme_examples: int | dict[str, int] | None,
        theme_ground_truth: str | None,
        theme_ground_truth_fallback_label: str | None,
        theme_test: Sequence[str] | None,
        type_: type[Itemization],
        yes_no_examples: int | dict[str, int] | None,
        yes_no_ground_truth: str | None,
        yes_no_ground_truth_fallback_label: str | None,
        yes_no_test: bool,
        **kwargs: Any
) -> None:
    from ._task import AnswerMatch
    input = map(functools.partial(
        _do_parse, type_=type_, limit=limit), ((f,) for f in file))
    _do_run(
        task=_make_bulk_classification_task(
            constr=AnswerMatch.of_pairwise_combination,
            cls=AnswerMatch,
            input=input,
            question_match_test=(_make_question_match_task_constructor(
                question_match_examples=question_match_examples,
                question_match_ground_truth=question_match_ground_truth,
                question_match_ground_truth_fallback_label=(
                    question_match_ground_truth_fallback_label),
                theme_test=(_make_theme_task_constructor(
                    theme_test,
                    theme_examples=theme_examples,
                    theme_ground_truth=theme_ground_truth,
                    theme_ground_truth_fallback_label=(
                        theme_ground_truth_fallback_label),
                    **kwargs) if theme_test else None),
                yes_no_test=(_make_yes_no_task_constructor(
                    yes_no_examples=yes_no_examples,
                    yes_no_ground_truth=yes_no_ground_truth,
                    yes_no_ground_truth_fallback_label=(
                        yes_no_ground_truth_fallback_label),
                    **kwargs) if yes_no_test else None),
                **kwargs) if question_match_test else None),
            **kwargs),
        dry_run=dry_run,
        format_input=lambda t: (
            f'{t[0].question.label}({t[0].label})',  # type: ignore
            f'{t[1].question.label}({t[1].label})'),  # type: ignore
        matrix=matrix,
        output=output,
        report=report)


def _make_question_match_task_constructor(
        **kwargs: Any
) -> Callable[..., QuestionMatch1]:
    (kwargs['ground_truth'],
     kwargs['ground_truth_fallback_label'],
     kwargs['examples']) = _make_ground_truth_and_examples(
         QuestionMatch1,
         kwargs.pop('question_match_ground_truth'),
         kwargs.pop('question_match_ground_truth_fallback_label'),
         kwargs.pop('question_match_examples'),
         kwargs.get('seed', 0))
    return functools.partial(QuestionMatch1, **kwargs)


@task.command(help='Runs question match task.')
@arg_file
@opt_cache
@opt_cache_dir
@opt_dry_run
@opt_examples
@opt_ground_truth
@opt_ground_truth_fallback_label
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
@opt_theme_ground_truth_fallback_label
@opt_theme_test
@opt_type
@opt_yes_no_examples
@opt_yes_no_ground_truth
@opt_yes_no_ground_truth_fallback_label
@opt_yes_no_test
def question_match(        # noqa: D103
        file: Sequence[pathlib.Path],
        dry_run: bool,
        limit: int | None,
        matrix: bool,
        output: pathlib.Path | None,
        report: bool,
        theme_test: Sequence[str] | None,
        theme_examples: int | dict[str, int] | None,
        theme_ground_truth: str | None,
        theme_ground_truth_fallback_label: str | None,
        type_: type[Itemization],
        yes_no_test: bool,
        yes_no_examples: int | dict[str, int] | None,
        yes_no_ground_truth: str | None,
        yes_no_ground_truth_fallback_label: str | None,
        **kwargs: Any
) -> None:
    from ._task import QuestionMatch
    input = map(functools.partial(
        _do_parse, type_=type_, limit=limit), ((f,) for f in file))
    _do_run(
        task=_make_bulk_classification_task(
            constr=QuestionMatch.of_pairwise_combination,
            cls=QuestionMatch,
            input=input,
            theme_test=(_make_theme_task_constructor(
                theme_test,
                theme_examples=theme_examples,
                theme_ground_truth=theme_ground_truth,
                theme_ground_truth_fallback_label=(
                    theme_ground_truth_fallback_label),
                **kwargs) if theme_test else None),
            yes_no_test=(_make_yes_no_task_constructor(
                yes_no_examples=yes_no_examples,
                yes_no_ground_truth=yes_no_ground_truth,
                yes_no_ground_truth_fallback_label=(
                    yes_no_ground_truth_fallback_label),
                **kwargs) if yes_no_test else None),
            **kwargs),
        dry_run=dry_run,
        format_input=lambda t: (t[0].label, t[1].label),
        matrix=matrix,
        output=output,
        report=report)


def _make_theme_task_constructor(
        themes: Sequence[str],
        **kwargs: Any
) -> Callable[..., QuestionTheme1]:
    (kwargs['ground_truth'],
     kwargs['ground_truth_fallback_label'],
     kwargs['examples']) = _make_ground_truth_and_examples(
         QuestionTheme1,
         kwargs.pop('theme_ground_truth'),
         kwargs.pop('theme_ground_truth_fallback_label'),
         kwargs.pop('theme_examples'),
         kwargs.get('seed', 0))
    return functools.partial(QuestionTheme1, themes=themes, **kwargs)


def _make_yes_no_task_constructor(
        **kwargs: Any
) -> Callable[..., QuestionYesNo1]:
    (kwargs['ground_truth'],
     kwargs['ground_truth_fallback_label'],
     kwargs['examples']) = _make_ground_truth_and_examples(
         QuestionYesNo1,
         kwargs.pop('yes_no_ground_truth'),
         kwargs.pop('yes_no_ground_truth_fallback_label'),
         kwargs.pop('yes_no_examples'),
         kwargs.get('seed', 0))
    return functools.partial(QuestionYesNo1, **kwargs)


@task.command(help='Run question theme task.')
@arg_file
@opt_cache
@opt_cache_dir
@opt_dry_run
@opt_examples
@opt_ground_truth
@opt_ground_truth_fallback_label
@opt_language
@opt_limit
@opt_matrix
@opt_model
@opt_output
@opt_report
@opt_seed
@opt_temperature
@opt_themes
@opt_type
def question_theme(             # noqa: D103
        file: Sequence[pathlib.Path],
        dry_run: bool | None,
        limit: int | None,
        matrix: bool,
        output: pathlib.Path | None,
        report: bool,
        themes: Sequence[str],
        type_: type[Itemization],
        **kwargs: Any
) -> None:
    from ._task import QuestionTheme
    _do_run(
        task=_make_bulk_classification_task(
            constr=QuestionTheme,
            cls=QuestionTheme,
            input=_do_parse(file, type_, limit),
            themes=themes,
            **kwargs),
        dry_run=dry_run,
        format_input=lambda q: (q.label,),
        matrix=matrix,
        output=output,
        report=report)


@task.command(name='question-yes-no', help='Run question yes/no task.')
@arg_file
@opt_cache
@opt_cache_dir
@opt_dry_run
@opt_examples
@opt_ground_truth
@opt_ground_truth_fallback_label
@opt_language
@opt_limit
@opt_matrix
@opt_model
@opt_output
@opt_report
@opt_seed
@opt_temperature
@opt_type
def question_yes_no(            # noqa: D103
        file: Sequence[pathlib.Path],
        dry_run: bool | None,
        limit: int | None,
        matrix: bool,
        output: pathlib.Path | None,
        report: bool,
        type_: type[Itemization],
        **kwargs: Any
) -> None:
    from ._task import QuestionYesNo
    _do_run(
        task=_make_bulk_classification_task(
            constr=QuestionYesNo,
            cls=QuestionYesNo,
            input=_do_parse(file, type_, limit),
            **kwargs),
        dry_run=dry_run,
        format_input=lambda q: (q.label,),
        matrix=matrix,
        output=output,
        report=report)


def _make_bulk_classification_task(
        constr: Callable[..., BulkClassification[T]],
        cls: type[BulkClassification[T]],
        input: Iterable[S],
        *args: Any,
        **kwargs: Any
) -> BulkClassification[T]:
    (kwargs['ground_truth'],
     kwargs['ground_truth_fallback_label'],
     kwargs['examples']) = _make_ground_truth_and_examples(
         cls.subtask_class,     # pyright: ignore
         kwargs.pop('ground_truth'),
         kwargs.pop('ground_truth_fallback_label'),
         kwargs.pop('examples'),
         kwargs.get('seed', 0))
    return constr(list(input), *args, **kwargs)


def _make_ground_truth_and_examples(
        cls: type[Classification[T]],
        ground_truth: str | None,
        ground_truth_fallback_label: str | None,
        examples_spec: int | Mapping[str, int] | None,
        seed: int | None
) -> tuple[Classification.GroundTruth[T] | None,
           Classification.TLabel | None,
           Classification.GroundTruth[T] | None]:
    gt: Classification.GroundTruth[T] | None = None
    fl: Classification.TLabel | None = None
    ex: Classification.GroundTruth[T] | None = None
    if ground_truth:
        gt = _load_ground_truth(
            cls, ground_truth, ground_truth_fallback_label)
        if examples_spec:
            ex = gt.sample(
                examples_spec, rng=random.Random(seed))
    if ground_truth_fallback_label:
        fl = ground_truth_fallback_label
    return gt, fl, ex


def _load_ground_truth(
        cls: type[Classification[T]],
        ground_truth: str,
        ground_truth_fallback_label: str | None
) -> Classification.GroundTruth[T]:
    if ground_truth not in cls.ground_truth_registry:  # pyright: ignore
        raise click.BadParameter(
            f'bad --ground-truth: {ground_truth}')
    return cls.ground_truth_registry[ground_truth](  # pyright: ignore
        fallback_label=ground_truth_fallback_label)


def _do_parse(
        paths: Sequence[pathlib.Path],
        type_: type[Itemization],
        limit: int | None = None
) -> Iterator[Question]:
    def read() -> Iterator[Question]:
        for path in paths:
            assert isinstance(path, pathlib.Path), type(path)
            if path.is_dir():
                yield from type_.of_markdown_dir(path)  # type: ignore
            else:
                yield from type_.of_markdown_file(path)  # type: ignore
    it = read()
    for _ in range(max(0, limit or sys.maxsize)):
        try:
            yield next(it)
        except StopIteration:
            break


def _do_run(
        task: BulkClassification[T],
        dry_run: bool | None = None,
        format_input: Callable[[T], Iterable[str]] | None = None,
        matrix: bool | None = None,
        output: pathlib.Path | None = None,
        report: bool | None = None
) -> None:
    if dry_run:
        assert format_input is not None
        for i, entry in enumerate(task.input, 1):
            input = '\t'.join(format_input(entry))
            click.echo(f'{i}\t{input}')
        return
    results = task.run()
    if output:
        if str(output) == '-':
            click.echo(results.to_json(indent=2))
        else:
            with open(output, 'wt', encoding='utf-8') as fp:
                fp.write(results.to_json(indent=2))
                fp.write('\n')
    else:
        click.echo(results.dump())
        if (isinstance(results, BulkClassification.Results)
                and results.has_ground_truth):
            if report:
                click.echo()
                click.echo(results.classification_report(output_dict=False))
            if matrix:
                import matplotlib.pyplot as plt
                results.confusion_matrix_display()
                plt.show()


if __name__ == '__main__':
    cli()
