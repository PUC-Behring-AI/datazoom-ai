# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import pathlib

try:
    import click
except ImportError as err:
    raise ImportError(
        f'{__name__} requires click https://pypi.org/project/click/'
    ) from err

from . import __description__, __version__
from .document import Document

logging.basicConfig()
logging.getLogger('dzai').setLevel(logging.INFO)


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


arg_file = click.argument(
    'file',
    type=pathlib.Path,
    required=True,
    envvar='FILE')

option_language = click.option(
    '-l', '--language',
    type=click.Choice(['en', 'pt']),
    default='en',
    envvar='LANGUAGE',
    help='Language.')

option_parse_flags = click.option(
    '-p', '--parse-flag',
    'parse_flags',
    type=click.Choice([
        'ALL',
        'CLEANUP_NEWLINES',
        'CLEANUP_PAGE_NUMBERS',
        'CLEANUP_WHITESPACE',
        'DEHYPHENATE_SOFT',
        'JOIN_PARTIAL_SENTENCES',
        'NONE',
    ]),
    multiple=True,
    default=['ALL'],
    help='Parse flags.',
)

option_tokenize_method = click.option(
    '-t', '--tokenize-method',
    'tokenize_method',
    type=click.Choice([
        'DEFAULT',
        'PARAGRAPH_NLTK',
        'PARAGRAPH_NLTK_BLANK_LINE',
        'PARAGRAPH_NLTK_TEXT_TILING',
        'PARAGRAPH_PHRASPLIT',
        'PARAGRAPH_PHRASPLIT_REGEX',
        'PARAGRAPH_PHRASPLIT_SPACY',
        'SENTENCE_NLTK_PUNKT_TAB',
        'SENTENCE_NTLK',
        'SENTENCE_PHRASPLIT',
        'SENTENCE_PHRASPLIT_REGEX',
        'SENTENCE_PHRASPLIT_SPACY',
    ]),
    default='DEFAULT',
    help='Tokenize method.')


@cli.command(help='Parse document.')
@arg_file
@option_language
@option_parse_flags
def parse(
        file: pathlib.Path,
        language: str,
        parse_flags: tuple[str]
) -> None:
    print(Document(file, language=language).parse(
        flags=Document.ParseFlags.ofNames(parse_flags),
        language=language,
    ).content)


@cli.command(help='Tokenize document.')
@arg_file
@option_language
@option_parse_flags
@option_tokenize_method
def tokenize(
        file: pathlib.Path,
        language: str,
        parse_flags: tuple[str],
        tokenize_method: str
) -> None:
    doc = Document(file, language=language)
    it = doc\
        .parse(flags=Document.ParseFlags.ofNames(parse_flags))\
        .tokenize(method=Document.TokenizeMethod.ofName(tokenize_method))
    for i, tok in enumerate(it, 1):
        print('========== #', i, ' ==========', sep='')
        print()
        print(tok)
        print()


if __name__ == '__main__':
    cli()
