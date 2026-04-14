# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import pathlib
import pprint

try:
    import click
except ImportError as err:
    raise ImportError(
        f'{__name__} requires click https://pypi.org/project/click/'
    ) from err

from . import __description__, __version__
from .typing import Final

logging.basicConfig()
_logger: Final[logging.Logger] = logging.getLogger('dzai')
_logger.setLevel(logging.INFO)


@click.group(help=__description__ + '.')
@click.version_option(version=__version__)
def cli() -> None:
    pass


@cli.command(help='Parse questions or variables in Markdown.')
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
