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
from .document import Document
from .typing import Any, ClassVar, Iterator, override, Self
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


@cli.command(help='Show dzai configuration.')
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


@cli.group(help='Process single document.')
@click.version_option(version=__version__)
def doc() -> None:
    pass


@doc.command(help='Detect document language.')
@click.argument(
    'file',
    type=pathlib.Path,
    required=True,
    envvar='FILE')
def detect_language(file: pathlib.Path) -> None:
    print(Document(file).detect_language().language)


@doc.command(help='Detect document mime-type.')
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

option_type = click.option(
    '-d', '--type',
    'type',
    type=click.Choice(sorted(type.name for type in Document.Type)),
    default='UNKNOWN',
    help='Document type.')

option_year = click.option(
    '-y', '--year',
    'year',
    type=int,
    default=0,
    help='Document year.')

option_language = click.option(
    '-l', '--language',
    type=click.Choice(['en', 'pt']),
    default='en',
    envvar='LANGUAGE',
    help='Language.')

option_parse_flags = click.option(
    '-p', '--parse-flag',
    'parse_flags',
    type=click.Choice(sorted(itertools.chain(
        (flag.name for flag in Document.ParseFlags),  # type: ignore
        ['ALL', 'NONE', 'DEFAULT']))),
    multiple=True,
    default=['DEFAULT'],
    help='Parse flags.')

option_tokenize_method = click.option(
    '-t', '--tokenize-method',
    'tokenize_method',
    type=click.Choice(sorted(itertools.chain(
        (method.name for method in Document.TokenizeMethod),
        ['PARAGRAPH', 'SENTENCE', 'DEFAULT']))),
    default='DEFAULT',
    help='Tokenize method.')


@doc.command(help='Parse document.')
@arg_file
@option_type
@option_year
@option_language
@option_parse_flags
def parse(
        file: pathlib.Path,
        type: str,
        year: int,
        language: str,
        parse_flags: tuple[str, ...]
) -> None:
    print(Document(
        file,
        type=Document.Type.ofName(type),
        year=year,
        language=language,
    ).parse(
        flags=Document.ParseFlags.ofNames(parse_flags),
        language=language,
    ).content)


@doc.command(help='Tokenize document.')
@arg_file
@option_type
@option_year
@option_language
@option_parse_flags
@option_tokenize_method
def tokenize(
        file: pathlib.Path,
        type: str,
        year: int,
        language: str,
        parse_flags: tuple[str, ...],
        tokenize_method: str
) -> None:
    it = Document(
        file,
        type=Document.Type.ofName(type),
        year=year,
        language=language,
    ).parse(
        flags=Document.ParseFlags.ofNames(parse_flags),
    ).tokenize(
        method=Document.TokenizeMethod.ofName(tokenize_method))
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
    if vdb.has_collection(collection):
        print(f"collection '{collection}' already exists in {vdb.path}")
    else:
        assert vdb.create_collection(collection)
        print(f"collection '{collection}' created in {vdb.path}")


@cli.command(help='Delete document collection.')
@arg_collection
@option_vdb
def delete(collection: str, vdb: VectorDB) -> None:
    _do_get_collection(vdb, collection)
    assert vdb.delete_collection(collection)
    print(f"collection '{collection}' deleted in {vdb.path}")


def _do_get_collection(
        vdb: VectorDB,
        collection: str
) -> VectorDB.Collection:
    try:
        return vdb.get_collection(collection, create=False)
    except KeyError:
        print(f"no collection '{collection}' in {vdb.path}")
        sys.exit(1)


@cli.command(help='List document collections.')
@option_vdb
def list(vdb: VectorDB) -> None:
    for col in vdb.iterate_collections():
        print(col.name)


option_format = click.option(
    '-f', '--format',
    type=click.Choice(['json', 'pretty']),
    default='pretty',
    help='Format.')


option_limit = click.option(
    '-l', '--limit',
    type=int,
    required=False,
    envvar='LIMIT',
    help='Maximum number of responses.')


@cli.command(help='Dump document collection.')
@arg_collection
@option_format
@option_limit
@option_vdb
def dump(
        collection: str,
        format: str,
        limit: int | None,
        vdb: VectorDB
) -> None:
    f = _do_dump_json if format == 'json' else _do_dump_pretty
    for t in _do_get_collection(vdb, collection).query(limit):
        print(f(t))


def _do_dump_json(t: dict[str, Any]) -> str:
    import json
    return json.dumps(t)


def _do_dump_pretty(t: dict[str, Any]) -> str:
    def it() -> Iterator[str]:
        if 'distance' in t:
            distance = f" [{t['distance']:.4f}]"
        else:
            distance = ' '
        yield f"========== #{t['id']}{distance}=========="
        if 'path' in t:
            yield f"path: {t['path']}"
        if 'type' in t:
            type = Document.Type(t['type'])
            yield f"type: {type}"
        if 'year' in t:
            yield f"year: {t['year']}"
        if 'language' in t:
            yield f"language: {t['language']}"
        if 'parse_flags' in t:
            parse_flags = Document.ParseFlags(t['parse_flags'])
            yield f"parse_flags: {parse_flags}"
        if 'tokenize_method' in t:
            tokenize_method = Document.TokenizeMethod(t['tokenize_method'])
            yield f"tokenize_method: {tokenize_method}"
        if 'offset' in t:
            yield f"offset: {t['offset']}"
        if 'embedding' in t:
            yield f"embedding: [... {len(t['embedding'])} floats ...]"
        if 'text' in t:
            yield 'text:'
            for line in t['text'].splitlines():
                yield '> ' + line.rstrip()
    return '\n'.join(it())


arg_files = click.argument(
    'file',
    type=pathlib.Path,
    required=True,
    nargs=-1,
    envvar='FILE')


@cli.command(help='Process and insert documents into collection.')
@arg_collection
@arg_files
@option_type
@option_year
@option_language
@option_parse_flags
@option_tokenize_method
@option_vdb
def insert(
        collection: str,
        file: tuple[pathlib.Path, ...],
        type: str,
        year: int,
        language: str,
        parse_flags: tuple[str],
        tokenize_method: str,
        vdb: VectorDB
) -> None:
    _do_get_collection(vdb, collection).insert_many(
        map(lambda path: Document(
            path,
            type=Document.Type.ofName(type),
            year=year,
            language=language), file),
        Document.ParseFlags.ofNames(parse_flags),
        Document.TokenizeMethod.ofName(tokenize_method))


option_where = click.option(
    '-w', '--where',
    type=str,
    required=False,
    envvar='WHERE',
    help='Filter.')


@cli.command(help='Search against document collection.')
@arg_collection
@click.argument(
    'text',
    type=str,
    required=True,
    envvar='TEXT')
@option_type
@option_format
@option_language
@option_limit
@option_parse_flags
@option_tokenize_method
@option_vdb
@option_where
@option_year
def search(
        collection: str,
        text: str,
        type: str,
        year: int,
        language: str,
        parse_flags: tuple[str],
        tokenize_method: str,
        format: str,
        where: str | None,
        limit: int | None,
        vdb: VectorDB
) -> None:
    f = _do_dump_json if format == 'json' else _do_dump_pretty
    it = _do_get_collection(vdb, collection).search(
        text,
        type=Document.Type.ofName(type),
        year=year,
        language=language,
        parse_flags=Document.ParseFlags.ofNames(parse_flags),
        tokenize_method=Document.TokenizeMethod.ofName(tokenize_method),
        filter=where,
        limit=limit)
    for t in it:
        t['entity']['id'] = t['id']
        t['entity']['distance'] = t['distance']
        print(f(t['entity']))


if __name__ == '__main__':
    cli()
