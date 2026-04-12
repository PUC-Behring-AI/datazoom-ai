# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import logging
import pathlib
import sys

try:
    import click
except ImportError as err:
    raise ImportError(
        f'{__name__} requires click https://pypi.org/project/click/'
    ) from err

from . import __description__, __version__
from .model import Itemization
from .typing import Any, ClassVar, Iterator, override, Self

logging.basicConfig()
logging.getLogger('dzai').setLevel(logging.INFO)


class ParamType(click.ParamType):

    _instance: ClassVar[Self | None] = None

    @classmethod
    def get_instance(cls) -> Self:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance


@click.group(help=__description__ + '.')
@click.version_option(version=__version__)
def cli() -> None:
    pass


@cli.command(help='Parse markdown.')
@click.argument(
    'path',
    type=pathlib.Path,
    nargs=-1)
def parse(path: tuple[pathlib.Path, ...]) -> None:
    for p in path:
        if p.is_dir():
            f = Itemization.of_markdown_dir
        else:
            f = Itemization.of_markdown_file
        for entry in f(p):
            print(entry)


if __name__ == '__main__':
    cli()
