# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import logging
import pathlib

import pymilvus as m  # type: ignore
import sentence_transformers

from .document import Document
from .typing import Any, cast, Final, Iterable, Iterator, Self

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class VectorDB:
    """Vector database."""

    #: Database file path.
    path: pathlib.Path

    #: The underlying database engine.
    _vdb: m.MilvusClient

    def __init__(self, path: pathlib.Path | str) -> None:
        self.path = pathlib.Path(path)
        self._vdb = m.MilvusClient(str(self.path))

    #: Maximum length for the path field.
    _default_path_max_length: Final[int] = 4096

    #: Maximum length for the text field.
    _default_text_max_length: Final[int] = 40960

    #: The database schema.
    _default_schema: Final[m.CollectionSchema] = m.CollectionSchema(
        fields=[
            m.FieldSchema(
                name='id',
                dtype=m.DataType.INT64,
                is_primary=True,
                auto_id=True),
            m.FieldSchema(
                name='path',
                dtype=m.DataType.VARCHAR,
                max_length=_default_path_max_length),
            m.FieldSchema(
                name='offset',
                dtype=m.DataType.INT64),
            m.FieldSchema(
                name='embedding',
                dtype=m.DataType.FLOAT_VECTOR,
                dim=384),
            m.FieldSchema(
                name='text',
                dtype=m.DataType.VARCHAR,
                max_length=_default_text_max_length),
        ], enable_dynamic_field=False)

    class Collection:
        """A collection within a Vector DB."""

        #: Parent VDB.
        vdb: VectorDB

        #: Collection name.
        name: str

        #: Flags to be used when parsing documents.
        parse_flags: Document.ParseFlags

        #: Method to be used when tokenizing documents.
        tokenize_method: Document.TokenizeMethod

        #: Model to be used to encode tokens.
        model: sentence_transformers.SentenceTransformer | None

        def __init__(self, vdb: VectorDB, name: str) -> None:
            self.vdb = vdb
            self.name = name
            self.model = None

        def __eq__(self, other: Any) -> bool:
            if isinstance(other, VectorDB.Collection):
                return (type(self) is type(other)
                        and self.vdb == other.vdb
                        and self.name == other.name)
            else:
                return NotImplemented

        def __iter__(self) -> Iterator[Any]:
            return iter(self.vdb._vdb.query(self.name, limit=16384))

        def insert(
                self,
                doc: Document,
                parse_flags: Document.ParseFlags | None = None,
                tokenize_method: Document.TokenizeMethod | None = None
        ) -> Self:
            return self.insert_many([doc], parse_flags, tokenize_method)

        def insert_many(
                self,
                docs: Iterable[Document],
                parse_flags: Document.ParseFlags | None = None,
                tokenize_method: Document.TokenizeMethod | None = None
        ) -> Self:
            self.vdb._vdb.insert(self.name, list(itertools.chain(*map(
                self._insert_data_of_document, docs))))
            return self

        def _insert_data_of_document(
                self,
                doc: Document,
                parse_flags: Document.ParseFlags | None = None,
                tokenize_method: Document.TokenizeMethod | None = None
        ) -> Iterator[dict[str, Any]]:
            _logger.info('inserting %s into %s', doc.path, self.name)
            it = list(self._encode(doc, parse_flags, tokenize_method))
            for i, (text, embedding) in enumerate(it):
                _logger.info('#%d: %s', i, text)
                yield {
                    'path': str(doc.path)[:self.vdb._default_path_max_length],
                    'offset': i,
                    'embedding': embedding,
                    'text': text,
                }

        def _encode(
                self,
                doc: Document,
                parse_flags: Document.ParseFlags | None = None,
                tokenize_method: Document.TokenizeMethod | None = None
        ) -> Iterator[tuple[str, Any]]:
            if self.model is None:
                self.model = sentence_transformers.SentenceTransformer(
                    'all-MiniLM-L12-v2')
            assert self.model is not None
            it = doc.parse(parse_flags).tokenize(tokenize_method)
            return map(lambda t: (
                t[:self.vdb._default_text_max_length],
                cast(sentence_transformers.SentenceTransformer,
                     self.model).encode(
                         t[:self.vdb._default_text_max_length])), it)

        def get_statistics(self) -> dict[str, Any]:
            return self.vdb._vdb.get_collection_stats(self.name)

    def create_collection(self, name: str) -> VectorDB.Collection:
        self._vdb.create_collection(
            collection_name=name,
            schema=self._default_schema)
        ip = self._vdb.prepare_index_params()
        ip.add_index(
            field_name='embedding', index_type='FLAT', metric_type='IP')
        self._vdb.create_index(name, ip)
        return self.Collection(self, name)

    def delete_collection(self, name: str) -> Self:
        self._vdb.drop_collection(collection_name=name)
        return self

    def get_collection(
            self,
            name: str,
            create: bool = True
    ) -> VectorDB.Collection:
        if self.has_collection(name):
            return VectorDB.Collection(self, name)
        elif create:
            return self.create_collection(name)
        else:
            raise KeyError('no such collection: ' + name)

    def has_collection(self, name: str) -> bool:
        return bool(self._vdb.has_collection(name))

    def iterate_collections(self) -> Iterable[Collection]:
        return map(  # pyright: ignore
            lambda name: self.Collection(self, name),
            self._vdb.list_collections())
