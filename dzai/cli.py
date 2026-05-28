# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
import pathlib
import pprint
import sys

import click
import tabulate

from . import __description__, __version__
from .task import Task
from .typing import Final, Sequence

logging.basicConfig()
_logger: Final[logging.Logger] = logging.getLogger('dzai')
_logger.setLevel(logging.INFO)


@click.group(help=__description__ + '.')
@click.version_option(version=__version__)
@click.option(
    '--module',
    '-m',
    metavar='MOD',
    multiple=True,
    help='Load module MOD.')
def cli(module: Sequence[str] = ()) -> None:
    if module:
        import importlib
        sys.path.append(os.getcwd())
        for mod in module:
            importlib.import_module(mod)


@cli.group(help='Task commands.')
def task() -> None:
    pass


@task.command(help='List available tasks.')
def list() -> None:
    click.echo(tabulate.tabulate(
        [(cls.task_name, cls.task_description)
         for cls in Task.registry.values()],
        headers=('task', 'description')))


@cli.group(help='Markdown commands.')
def markdown() -> None:
    pass


@markdown.command(help='Parse questions or variables in Markdown.')
@click.argument(
    'path',
    type=pathlib.Path,
    nargs=-1)
@click.option(
    '-t', '--type',
    'itemization_type',
    type=click.Choice(['any', 'question', 'variable']),
    default='any',
    help='Itemization type.')
def parse(path: tuple[pathlib.Path, ...], itemization_type: str) -> None:
    from .model import Itemization, Question, Variable
    ty: type[Itemization]
    if itemization_type == 'any':
        ty = Itemization
    elif itemization_type == 'question':
        ty = Question
    elif itemization_type == 'variable':
        ty = Variable
    else:
        raise RuntimeError('should not get here')
    for p in path:
        if p.is_dir():
            f = ty.of_markdown_dir
        else:
            f = ty.of_markdown_file
        for entry in f(p):
            try:
                pprint.pprint(entry)
            except ValueError as err:
                _logger.error(err)


if __name__ == '__main__':
    cli()
