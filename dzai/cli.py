# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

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
from .document import Document
from .typing import Any, ClassVar, override, Self
from .vectordb import VectorDB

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
        .parse(Document.ParseFlags.ofNames(parse_flags))\
        .tokenize(Document.TokenizeMethod.ofName(tokenize_method))
    for i, tok in enumerate(it, 1):
        print('========== #', i, ' ==========', sep='')
        print()
        print(tok)
        print()


arg_collection = click.argument(
    'collection',
    type=str,
    required=True,
    envvar='COLLECTION')


class VectorDB_ParamType(ParamType):

    name: str = 'vdb'

    @override
    def convert(
            self,
            value: Any,
            param: click.Parameter | None,
            ctx: click.Context | None
    ) -> VectorDB:
        try:
            return VectorDB(value)
        except (ValueError, TypeError) as err:
            return self.fail(str(err), param, ctx)


option_vdb = click.option(
    '-v', '--vdb',
    type=VectorDB_ParamType.get_instance(),
    default='v.db',
    envvar='VDB')


@cli.command(help='Create document collection.')
@arg_collection
@option_vdb
def create(collection: str, vdb: VectorDB) -> None:
    assert vdb.create_collection(collection)
    print(f"collection '{collection}' created in {vdb.path}")


@cli.command(help='Delete document collection.')
@arg_collection
@option_vdb
def delete(collection: str, vdb: VectorDB) -> None:
    _do_get_collection(vdb, collection)
    assert vdb.delete_collection(collection)
    print(f"collection '{collection}' deleted in {vdb.path}")


@cli.command(help='List document collections.')
@option_vdb
def list(vdb: VectorDB) -> None:
    for col in vdb.iterate_collections():
        print(col.name)


@cli.command(help='Dump document collection.')
@arg_collection
@option_vdb
def dump(collection: str, vdb: VectorDB) -> None:
    for row in _do_get_collection(vdb, collection):
        print(row)


def _do_get_collection(
        vdb: VectorDB,
        collection: str
) -> VectorDB.Collection:
    try:
        return vdb.get_collection(collection, create=False)
    except KeyError:
        print(f"no collection '{collection}' in {vdb.path}")
        sys.exit(1)


if __name__ == '__main__':
    cli()
