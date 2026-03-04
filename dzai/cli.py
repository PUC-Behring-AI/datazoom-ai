# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pathlib

try:
    import click
except ImportError as err:
    raise ImportError(
        f'{__name__} requires click https://pypi.org/project/click/'
    ) from err

from . import __description__, __version__
from .document import Document, TTokenizeMethod


@click.group(help=__description__ + '.')
@click.version_option(version=__version__)
def cli() -> None:
    pass


@cli.command(help='Show configuration.')
@click.argument(
    'target',
    type=click.Choice(['detectors', 'mime-types', 'parsers']),
    required=True)
def info(target: str) -> None:
    if target == 'detectors':
        for detector in sorted(Document._it_config_detectors()):
            print(detector)
    elif target == 'mime-types':
        for mime_type in sorted(Document._it_config_mime_types()):
            print(mime_type)
    elif target == 'parsers':
        for parser in sorted(Document._it_config_parsers()):
            print(parser)
    else:
        raise RuntimeError('should not get here')


@cli.command(help='Detect document language.')
@click.argument(
    'file',
    type=pathlib.Path,
    required=True,
    envvar='FILE')
def detect_language(file: pathlib.Path) -> None:
    print(Document(file).detect_language().language)


@cli.command(help='Detect document mime-type.')
@click.argument(
    'file',
    type=pathlib.Path,
    required=True,
    envvar='FILE')
def detect_mime_type(file: pathlib.Path) -> None:
    print(Document(file).detect_mime_type().mime_type)


# class ParamType(click.ParamType):

#     _instance: ClassVar[Self | None] = None

#     @classmethod
#     def get_instance(cls) -> Self:
#         if cls._instance is None:
#             cls._instance = cls()
#         return cls._instance


@cli.command(help='Parse document.')
@click.argument(
    'file',
    type=pathlib.Path,
    required=True,
    envvar='FILE')
@click.option(
    '--language',
    type=str,
    default='en',
    required=False,
    envvar='LANGUAGE',
    help='Language.')
def parse(file: pathlib.Path, language: str) -> None:
    print(Document(file, language=language).parse().content)


@cli.command(help='Tokenize document.')
@click.argument(
    'file',
    type=pathlib.Path,
    required=True,
    envvar='FILE')
@click.option(
    '--language',
    type=str,
    default='en',
    required=False,
    envvar='LANGUAGE',
    help='Language.')
@click.option(
    '--method',
    type=click.Choice([
        'default',
        'paragraph',
        'paragraph-nltk-blank-line',
        'paragraph-nltk-text-tiling',
        'paragraph-phrasplit-regex',
        'paragraph-phrasplit-spacy',
        'sentence',
        'sentence-nltk-punkt-tab',
        'sentence-phrasplit-regex',
        'sentence-phrasplit-spacy',
    ]),
    default='default',
    envvar='TOKENIZE_METHOD',
    help='Tokenize method.')
def tokenize(
        file: pathlib.Path,
        language: str,
        method: TTokenizeMethod
) -> None:
    doc = Document(file, language=language)
    for i, tok in enumerate(doc.parse().tokenize(method), 1):
        print('========== #', i, ' ==========', sep='')
        print()
        print(tok)
        print()


if __name__ == '__main__':
    cli()
