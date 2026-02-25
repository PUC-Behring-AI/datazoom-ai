# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

try:
    import click
except ImportError as err:
    raise ImportError(
        f'{__name__} requires click https://pypi.org/project/click/'
    ) from err

from . import (
    __description__,
    __version__,
)

@click.group(help=f'dzai: {__description__}.')
@click.version_option(version=__version__)
def cli() -> None:
    pass

if __name__ == '__main__':
    cli()
