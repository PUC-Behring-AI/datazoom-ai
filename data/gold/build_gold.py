# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Builds gold harmonization datasets from census answer lists.

Responsibility:
    Generate collection, MatchGraph, and HarmonizationExample JSON files for
    harmonization experiments.

Depends on:
    Plain-text answer lists under ``data/{year}/*.txt``.

Does not depend on:
    Runtime model providers or task execution code.

Important modeling decision:
    The 1991 variable is named ``LOCALIZAÇÃO`` and combines dwelling type with
    location context. It is grouped under the ``tipo`` theme so that 1991 can
    be harmonized against 1980/2000/2010/2022 type variables. The generated
    collection file is ``data/1991/collection_tipo.json`` with question text
    ``LOCALIZAÇÃO`` to preserve provenance.
"""

from __future__ import annotations

import itertools
import json
import pathlib

from dzai.typing import Final, Literal, TypeAlias

TRelation: TypeAlias = Literal["equal", "subset", "superset", "different"]
TEdge: TypeAlias = tuple[str, str, TRelation]
TYearPair: TypeAlias = tuple[int, int]
TThemeSources: TypeAlias = dict[int, tuple[str, str]]
TThemeAnnotations: TypeAlias = dict[TYearPair, list[TEdge]]

NON_DIFFERENT_RELATIONS: Final[set[TRelation]] = {
    "equal",
    "subset",
    "superset",
}

THEME_SOURCES: Final[dict[str, TThemeSources]] = {
    "cond_ocup": {
        1970: (
            "data/1970/4_Condicao_de_ocupacao_1970.txt",
            "CONDIÇÃO DE OCUPAÇÃO",
        ),
        1980: (
            "data/1980/9_CONDICAO_DE_OCUPACAO_1980.txt",
            "CONDIÇÃO DE OCUPAÇÃO",
        ),
        1991: (
            "data/1991/8_CONDICAO_DE_OCUPACAO_1991.txt",
            "CONDIÇÃO DE OCUPAÇÃO",
        ),
        2000: ("data/2000/2_05_ESTE_DOMICILIO_E_2000.txt", "ESTE DOMICÍLIO É"),
        2010: ("data/2010/2_01_ESTE_DOMICILIO_E_2010.txt", "ESTE DOMICÍLIO É"),
        2022: ("data/2022/3_01_ESTE_DOMICILIO_E_2022.txt", "ESTE DOMICÍLIO É"),
    },
    "tipo": {
        1980: ("data/1980/2_TIPO_1980.txt", "TIPO"),
        1991: (
            "data/1991/2_LOCALIZACAO_1991.txt",
            "LOCALIZAÇÃO",
        ),
        2000: ("data/2000/2_02_TIPO_2000.txt", "TIPO"),
        2010: ("data/2010/1_09_TIPO_2010.txt", "TIPO"),
        2022: ("data/2022/1_12_TIPO_2022.txt", "TIPO"),
    },
    "paredes": {
        1980: ("data/1980/3_PAREDES_1980.txt", "PAREDES"),
        1991: ("data/1991/3_PAREDES_1991.txt", "PAREDES"),
        2010: (
            "data/2010/2_02_O_MATERIAL_PREDOMINANTE_NAS_PAREDES_EXTERNAS_E_2010.txt",
            "PAREDES",
        ),
        2022: (
            "data/2022/3_02_DE_QUAL_MATERIAL_E_FEITA_A_MAIOR_PARTE_DAS_PAREDES_EXTERNAS_DESTE_DOMICILIO_2022.txt",
            "PAREDES",
        ),
    },
}

ANNOTATIONS: Final[dict[str, TThemeAnnotations]] = {
    "cond_ocup": {
        (1970, 1980): [
            ("Já pago (Próprio)", "Já acabou de pagar (Próprio)", "equal"),
            ("Em aquisição (Próprio)", "Não acabou de pagar (Próprio)", "equal"),
            ("Alugado", "Alugado", "equal"),
            ("Cedido", "Empregador (Cedido por)", "superset"),
            ("Cedido", "Particular (Cedido por)", "superset"),
            ("Outra", "Outra", "equal"),
        ],
        (1970, 1991): [
            ("Alugado", "Alugado", "equal"),
            ("Cedido", "Por empregador (Cedido)", "superset"),
            ("Cedido", "Por particular (Cedido)", "superset"),
            ("Outra", "Outra", "equal"),
        ],
        (1970, 2000): [
            ("Já pago (Próprio)", "PRÓPRIO - JÁ PAGO", "equal"),
            ("Em aquisição (Próprio)", "PRÓPRIO - AINDA PAGANDO", "equal"),
            ("Alugado", "ALUGADO", "equal"),
            ("Cedido", "CEDIDO POR EMPREGADOR", "superset"),
            ("Cedido", "CEDIDO DE OUTRA FORMA", "superset"),
            ("Outra", "OUTRA CONDIÇÃO", "equal"),
        ],
        (1970, 2010): [
            (
                "Já pago (Próprio)",
                "PRÓPRIO DE ALGUM MORADOR - JÁ PAGO",
                "equal",
            ),
            (
                "Em aquisição (Próprio)",
                "PRÓPRIO DE ALGUM MORADOR - AINDA PAGANDO",
                "equal",
            ),
            ("Alugado", "ALUGADO", "equal"),
            ("Cedido", "CEDIDO POR EMPREGADOR", "superset"),
            ("Cedido", "CEDIDO DE OUTRA FORMA", "superset"),
            ("Outra", "OUTRA CONDIÇÃO", "equal"),
        ],
        (1970, 2022): [
            (
                "Já pago (Próprio)",
                "JÁ PAGO, HERDADO OU GANHO (PRÓPRIO DE ALGUM MORADOR)",
                "subset",
            ),
            (
                "Em aquisição (Próprio)",
                "AINDA PAGANDO (PRÓPRIO DE ALGUM MORADOR)",
                "equal",
            ),
            ("Alugado", "ALUGADO", "equal"),
            (
                "Cedido",
                "POR EMPREGADOR (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            ("Cedido", "POR FAMILIAR (CEDIDO OU EMPRESTADO)", "superset"),
            (
                "Cedido",
                "OUTRA FORMA (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            ("Outra", "OUTRA CONDIÇÃO", "equal"),
        ],
        (1980, 1991): [
            ("Alugado", "Alugado", "equal"),
            ("Empregador (Cedido por)", "Por empregador (Cedido)", "equal"),
            ("Particular (Cedido por)", "Por particular (Cedido)", "equal"),
            ("Outra", "Outra", "equal"),
        ],
        (1980, 2000): [
            ("Já acabou de pagar (Próprio)", "PRÓPRIO - JÁ PAGO", "equal"),
            (
                "Não acabou de pagar (Próprio)",
                "PRÓPRIO - AINDA PAGANDO",
                "equal",
            ),
            ("Alugado", "ALUGADO", "equal"),
            ("Empregador (Cedido por)", "CEDIDO POR EMPREGADOR", "equal"),
            ("Particular (Cedido por)", "CEDIDO DE OUTRA FORMA", "equal"),
            ("Outra", "OUTRA CONDIÇÃO", "equal"),
        ],
        (1980, 2010): [
            (
                "Já acabou de pagar (Próprio)",
                "PRÓPRIO DE ALGUM MORADOR - JÁ PAGO",
                "equal",
            ),
            (
                "Não acabou de pagar (Próprio)",
                "PRÓPRIO DE ALGUM MORADOR - AINDA PAGANDO",
                "equal",
            ),
            ("Alugado", "ALUGADO", "equal"),
            ("Empregador (Cedido por)", "CEDIDO POR EMPREGADOR", "equal"),
            ("Particular (Cedido por)", "CEDIDO DE OUTRA FORMA", "equal"),
            ("Outra", "OUTRA CONDIÇÃO", "equal"),
        ],
        (1980, 2022): [
            (
                "Já acabou de pagar (Próprio)",
                "JÁ PAGO, HERDADO OU GANHO (PRÓPRIO DE ALGUM MORADOR)",
                "subset",
            ),
            (
                "Não acabou de pagar (Próprio)",
                "AINDA PAGANDO (PRÓPRIO DE ALGUM MORADOR)",
                "equal",
            ),
            ("Alugado", "ALUGADO", "equal"),
            (
                "Empregador (Cedido por)",
                "POR EMPREGADOR (CEDIDO OU EMPRESTADO)",
                "equal",
            ),
            (
                "Particular (Cedido por)",
                "POR FAMILIAR (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            (
                "Particular (Cedido por)",
                "OUTRA FORMA (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            ("Outra", "OUTRA CONDIÇÃO", "equal"),
        ],
        (1991, 2000): [
            ("Alugado", "ALUGADO", "equal"),
            ("Por empregador (Cedido)", "CEDIDO POR EMPREGADOR", "equal"),
            ("Por particular (Cedido)", "CEDIDO DE OUTRA FORMA", "equal"),
            ("Outra", "OUTRA CONDIÇÃO", "equal"),
        ],
        (1991, 2010): [
            ("Alugado", "ALUGADO", "equal"),
            ("Por empregador (Cedido)", "CEDIDO POR EMPREGADOR", "equal"),
            ("Por particular (Cedido)", "CEDIDO DE OUTRA FORMA", "equal"),
            ("Outra", "OUTRA CONDIÇÃO", "equal"),
        ],
        (1991, 2022): [
            ("Alugado", "ALUGADO", "equal"),
            (
                "Por empregador (Cedido)",
                "POR EMPREGADOR (CEDIDO OU EMPRESTADO)",
                "equal",
            ),
            (
                "Por particular (Cedido)",
                "POR FAMILIAR (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            (
                "Por particular (Cedido)",
                "OUTRA FORMA (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            ("Outra", "OUTRA CONDIÇÃO", "equal"),
        ],
        (2000, 2010): [
            (
                "PRÓPRIO - JÁ PAGO",
                "PRÓPRIO DE ALGUM MORADOR - JÁ PAGO",
                "equal",
            ),
            (
                "PRÓPRIO - AINDA PAGANDO",
                "PRÓPRIO DE ALGUM MORADOR - AINDA PAGANDO",
                "equal",
            ),
            ("ALUGADO", "ALUGADO", "equal"),
            ("CEDIDO POR EMPREGADOR", "CEDIDO POR EMPREGADOR", "equal"),
            ("CEDIDO DE OUTRA FORMA", "CEDIDO DE OUTRA FORMA", "equal"),
            ("OUTRA CONDIÇÃO", "OUTRA CONDIÇÃO", "equal"),
        ],
        (2000, 2022): [
            (
                "PRÓPRIO - JÁ PAGO",
                "JÁ PAGO, HERDADO OU GANHO (PRÓPRIO DE ALGUM MORADOR)",
                "subset",
            ),
            (
                "PRÓPRIO - AINDA PAGANDO",
                "AINDA PAGANDO (PRÓPRIO DE ALGUM MORADOR)",
                "equal",
            ),
            ("ALUGADO", "ALUGADO", "equal"),
            (
                "CEDIDO POR EMPREGADOR",
                "POR EMPREGADOR (CEDIDO OU EMPRESTADO)",
                "equal",
            ),
            (
                "CEDIDO DE OUTRA FORMA",
                "POR FAMILIAR (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            (
                "CEDIDO DE OUTRA FORMA",
                "OUTRA FORMA (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            ("OUTRA CONDIÇÃO", "OUTRA CONDIÇÃO", "equal"),
        ],
        (2010, 2022): [
            (
                "PRÓPRIO DE ALGUM MORADOR - JÁ PAGO",
                "JÁ PAGO, HERDADO OU GANHO (PRÓPRIO DE ALGUM MORADOR)",
                "subset",
            ),
            (
                "PRÓPRIO DE ALGUM MORADOR - AINDA PAGANDO",
                "AINDA PAGANDO (PRÓPRIO DE ALGUM MORADOR)",
                "equal",
            ),
            ("ALUGADO", "ALUGADO", "equal"),
            (
                "CEDIDO POR EMPREGADOR",
                "POR EMPREGADOR (CEDIDO OU EMPRESTADO)",
                "equal",
            ),
            (
                "CEDIDO DE OUTRA FORMA",
                "POR FAMILIAR (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            (
                "CEDIDO DE OUTRA FORMA",
                "OUTRA FORMA (CEDIDO OU EMPRESTADO)",
                "superset",
            ),
            ("OUTRA CONDIÇÃO", "OUTRA CONDIÇÃO", "equal"),
        ],
    },
    "tipo": {
        (1980, 1991): [
            ("Casa", "Isolada ou de condomínio (Casa)", "superset"),
            ("Casa", "Em conjunto residencial popular (Casa)", "superset"),
            ("Casa", "Em aglomerado subnormal (Casa)", "superset"),
            (
                "Apartamento",
                "Isolado ou de condomínio (Apartamento)",
                "superset",
            ),
            (
                "Apartamento",
                "Em conjunto residencial popular (Apartamento)",
                "superset",
            ),
            (
                "Apartamento",
                "Em aglomerado subnormal (Apartamento)",
                "superset",
            ),
        ],
        (1980, 2000): [
            ("Casa", "CASA", "equal"),
            ("Apartamento", "APARTAMENTO", "equal"),
        ],
        (1980, 2010): [
            ("Casa", "CASA", "superset"),
            ("Casa", "CASA DE VILA OU EM CONDOMÍNIO", "superset"),
            ("Apartamento", "APARTAMENTO", "equal"),
        ],
        (1980, 2022): [
            ("Casa", "CASA", "superset"),
            ("Casa", "CASA DE VILA OU EM CONDOMÍNIO", "superset"),
            ("Apartamento", "APARTAMENTO", "equal"),
        ],
        (1991, 2000): [
            ("Isolada ou de condomínio (Casa)", "CASA", "subset"),
            ("Em conjunto residencial popular (Casa)", "CASA", "subset"),
            ("Em aglomerado subnormal (Casa)", "CASA", "subset"),
            ("Isolado ou de condomínio (Apartamento)", "APARTAMENTO", "subset"),
            (
                "Em conjunto residencial popular (Apartamento)",
                "APARTAMENTO",
                "subset",
            ),
            (
                "Em aglomerado subnormal (Apartamento)",
                "APARTAMENTO",
                "subset",
            ),
            ("Cômodo(s)", "CÔMODO", "equal"),
        ],
        (1991, 2010): [
            ("Isolada ou de condomínio (Casa)", "CASA", "superset"),
            (
                "Isolada ou de condomínio (Casa)",
                "CASA DE VILA OU EM CONDOMÍNIO",
                "superset",
            ),
            (
                "Em conjunto residencial popular (Casa)",
                "CASA DE VILA OU EM CONDOMÍNIO",
                "subset",
            ),
            ("Em aglomerado subnormal (Casa)", "CASA", "subset"),
            ("Isolado ou de condomínio (Apartamento)", "APARTAMENTO", "subset"),
            (
                "Em conjunto residencial popular (Apartamento)",
                "APARTAMENTO",
                "subset",
            ),
            (
                "Em aglomerado subnormal (Apartamento)",
                "APARTAMENTO",
                "subset",
            ),
            (
                "Cômodo(s)",
                "HABITAÇÃO EM: CASA DE CÔMODOS, CORTIÇO OU CABEÇA DE PORCO",
                "equal",
            ),
        ],
        (1991, 2022): [
            ("Isolada ou de condomínio (Casa)", "CASA", "superset"),
            (
                "Isolada ou de condomínio (Casa)",
                "CASA DE VILA OU EM CONDOMÍNIO",
                "superset",
            ),
            (
                "Em conjunto residencial popular (Casa)",
                "CASA DE VILA OU EM CONDOMÍNIO",
                "subset",
            ),
            ("Em aglomerado subnormal (Casa)", "CASA", "subset"),
            ("Isolado ou de condomínio (Apartamento)", "APARTAMENTO", "subset"),
            (
                "Em conjunto residencial popular (Apartamento)",
                "APARTAMENTO",
                "subset",
            ),
            (
                "Em aglomerado subnormal (Apartamento)",
                "APARTAMENTO",
                "subset",
            ),
            ("Cômodo(s)", "HABITAÇÃO EM CASA DE CÔMODOS OU CORTIÇO", "equal"),
        ],
        (2000, 2010): [
            ("CASA", "CASA", "superset"),
            ("CASA", "CASA DE VILA OU EM CONDOMÍNIO", "superset"),
            ("APARTAMENTO", "APARTAMENTO", "equal"),
            (
                "CÔMODO",
                "HABITAÇÃO EM: CASA DE CÔMODOS, CORTIÇO OU CABEÇA DE PORCO",
                "equal",
            ),
        ],
        (2000, 2022): [
            ("CASA", "CASA", "superset"),
            ("CASA", "CASA DE VILA OU EM CONDOMÍNIO", "superset"),
            ("APARTAMENTO", "APARTAMENTO", "equal"),
            ("CÔMODO", "HABITAÇÃO EM CASA DE CÔMODOS OU CORTIÇO", "equal"),
        ],
        (2010, 2022): [
            ("CASA", "CASA", "equal"),
            (
                "CASA DE VILA OU EM CONDOMÍNIO",
                "CASA DE VILA OU EM CONDOMÍNIO",
                "equal",
            ),
            ("APARTAMENTO", "APARTAMENTO", "equal"),
            (
                "HABITAÇÃO EM: CASA DE CÔMODOS, CORTIÇO OU CABEÇA DE PORCO",
                "HABITAÇÃO EM CASA DE CÔMODOS OU CORTIÇO",
                "equal",
            ),
            (
                "OCA OU MALOCA",
                "HABITAÇÃO INDÍGENA SEM PAREDES OU MALOCA",
                "equal",
            ),
        ],
    },
    "paredes": {
        (1980, 1991): [
            ("Alvenaria", "Alvenaria", "equal"),
            ("Madeira Preparada", "Madeira Aparelhada", "equal"),
            ("Taipa não revestida", "Taipa não revestida", "equal"),
            ("Madeira aproveitada", "Material aproveitado", "subset"),
            ("Outro", "Palha", "superset"),
            ("Outro", "Outro", "superset"),
        ],
        (1980, 2010): [
            ("Alvenaria", "ALVENARIA COM REVESTIMENTO", "superset"),
            ("Alvenaria", "ALVENARIA SEM REVESTIMENTO", "superset"),
            (
                "Madeira Preparada",
                "MADEIRA APROPRIADA PARA CONSTRUÇÃO (APARELHADA)",
                "equal",
            ),
            ("Taipa não revestida", "TAIPA NÃO REVESTIDA", "equal"),
            ("Madeira aproveitada", "MADEIRA APROVEITADA", "equal"),
            ("Outro", "PALHA", "superset"),
            ("Outro", "OUTRO MATERIAL", "superset"),
            ("Outro", "SEM PAREDE", "superset"),
        ],
        (1980, 2022): [
            ("Alvenaria", "ALVENARIA SEM REVESTIMENTO", "superset"),
            ("Madeira Preparada", "MADEIRA PARA CONSTRUÇÃO", "equal"),
            ("Taipa não revestida", "TAIPA SEM REVESTIMENTO", "equal"),
            (
                "Madeira aproveitada",
                "MADEIRA APROVEITADA DE TAPUME, EMBALAGENS, ANDAIMES",
                "equal",
            ),
            ("Outro", "OUTRO MATERIAL", "superset"),
            ("Outro", "SEM PAREDE", "superset"),
        ],
        (1991, 2010): [
            ("Alvenaria", "ALVENARIA COM REVESTIMENTO", "superset"),
            ("Alvenaria", "ALVENARIA SEM REVESTIMENTO", "superset"),
            (
                "Madeira Aparelhada",
                "MADEIRA APROPRIADA PARA CONSTRUÇÃO (APARELHADA)",
                "equal",
            ),
            ("Taipa não revestida", "TAIPA NÃO REVESTIDA", "equal"),
            ("Material aproveitado", "MADEIRA APROVEITADA", "superset"),
            ("Palha", "PALHA", "equal"),
            ("Outro", "TAIPA REVESTIDA", "superset"),
            ("Outro", "OUTRO MATERIAL", "superset"),
            ("Outro", "SEM PAREDE", "superset"),
        ],
        (1991, 2022): [
            ("Alvenaria", "ALVENARIA SEM REVESTIMENTO", "superset"),
            ("Madeira Aparelhada", "MADEIRA PARA CONSTRUÇÃO", "equal"),
            ("Taipa não revestida", "TAIPA SEM REVESTIMENTO", "equal"),
            (
                "Material aproveitado",
                "MADEIRA APROVEITADA DE TAPUME, EMBALAGENS, ANDAIMES",
                "superset",
            ),
            ("Palha", "OUTRO MATERIAL", "subset"),
            ("Outro", "OUTRO MATERIAL", "superset"),
            ("Outro", "SEM PAREDE", "superset"),
        ],
        (2010, 2022): [
            (
                "ALVENARIA COM REVESTIMENTO",
                "ALVENARIA OU TAIPA COM REVESTIMENTO",
                "subset",
            ),
            ("ALVENARIA SEM REVESTIMENTO", "ALVENARIA SEM REVESTIMENTO", "equal"),
            (
                "MADEIRA APROPRIADA PARA CONSTRUÇÃO (APARELHADA)",
                "MADEIRA PARA CONSTRUÇÃO",
                "equal",
            ),
            ("TAIPA REVESTIDA", "ALVENARIA OU TAIPA COM REVESTIMENTO", "subset"),
            ("TAIPA NÃO REVESTIDA", "TAIPA SEM REVESTIMENTO", "equal"),
            (
                "MADEIRA APROVEITADA",
                "MADEIRA APROVEITADA DE TAPUME, EMBALAGENS, ANDAIMES",
                "equal",
            ),
            ("PALHA", "OUTRO MATERIAL", "subset"),
            ("OUTRO MATERIAL", "OUTRO MATERIAL", "subset"),
            ("SEM PAREDE", "SEM PAREDE", "equal"),
        ],
    },
}


def parse_txt_answers(path: pathlib.Path) -> list[str]:
    """Parses answer options from the source text files.

    Parameters:
        path: Input ``.txt`` path.

    Returns:
        Ordered list of answer labels.

    Raises:
        ValueError: If no answer bullet line is found.
    """
    answers: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("*"):
            answer = line[1:].strip()
            if answer:
                answers.append(answer)
    if not answers:
        raise ValueError(f"No answer options found in source file: {path}")
    return answers


def validate_annotations(
    theme: str,
    year_pair: TYearPair,
    answers1: list[str],
    answers2: list[str],
    edges: list[TEdge],
) -> None:
    """Validates annotated edges against source answer lists.

    Parameters:
        theme: Theme identifier.
        year_pair: Pair of census years.
        answers1: Source answers for first year.
        answers2: Source answers for second year.
        edges: Annotated non-DIFFERENT edges.

    Raises:
        ValueError: If an edge references unknown answers, uses invalid
            relations, or duplicates the same answer pair.
    """
    answer_set_1 = set(answers1)
    answer_set_2 = set(answers2)
    seen_pairs: set[tuple[str, str]] = set()

    for idx, edge in enumerate(edges):
        a1, a2, relation = edge
        if relation not in NON_DIFFERENT_RELATIONS:
            raise ValueError(
                f"{theme} {year_pair} edge[{idx}] has invalid relation '{relation}'."
            )
        if a1 not in answer_set_1:
            raise ValueError(
                f"{theme} {year_pair} edge[{idx}] unknown c1 answer: '{a1}'."
            )
        if a2 not in answer_set_2:
            raise ValueError(
                f"{theme} {year_pair} edge[{idx}] unknown c2 answer: '{a2}'."
            )
        key = (a1, a2)
        if key in seen_pairs:
            raise ValueError(
                f"{theme} {year_pair} has duplicate annotation for pair "
                f"({a1!r}, {a2!r})."
            )
        seen_pairs.add(key)


def build_matchgraph(
    question1: str,
    answers1: list[str],
    question2: str,
    answers2: list[str],
    edges: list[TEdge],
) -> dict[str, object]:
    """Builds a MatchGraph JSON payload.

    Parameters:
        question1: Question label for collection 1.
        answers1: Answers for collection 1.
        question2: Question label for collection 2.
        answers2: Answers for collection 2.
        edges: Non-DIFFERENT annotated edges.

    Returns:
        JSON-serializable dict in ``MatchGraph.to_dict()`` shape.
    """
    return {
        "q1": {"question": question1, "answers": answers1},
        "q2": {"question": question2, "answers": answers2},
        "edges": [
            {
                "c1_answer": c1_answer,
                "c2_answer": c2_answer,
                "relation": relation,
            }
            for c1_answer, c2_answer, relation in edges
        ],
    }


def build_examples(
    question1: str,
    answers1: list[str],
    question2: str,
    answers2: list[str],
    edges: list[TEdge],
) -> list[dict[str, object]]:
    """Builds HarmonizationExample payloads with full negative coverage.

    Parameters:
        question1: Question label for pair1.
        answers1: Candidate answers for pair1.
        question2: Question label for pair2.
        answers2: Candidate answers for pair2.
        edges: Non-DIFFERENT annotated edges.

    Returns:
        A full set of examples containing:
        1) all annotated non-DIFFERENT pairs,
        2) all remaining cartesian pairs as DIFFERENT.
    """
    examples: list[dict[str, object]] = []
    existing_pairs: set[tuple[str, str]] = set()

    for c1_answer, c2_answer, relation in edges:
        existing_pairs.add((c1_answer, c2_answer))
        examples.append(
            {
                "pair1": {"question": question1, "answer": c1_answer},
                "pair2": {"question": question2, "answer": c2_answer},
                "relation": relation,
            }
        )

    for c1_answer, c2_answer in itertools.product(answers1, answers2):
        if (c1_answer, c2_answer) in existing_pairs:
            continue
        examples.append(
            {
                "pair1": {"question": question1, "answer": c1_answer},
                "pair2": {"question": question2, "answer": c2_answer},
                "relation": "different",
            }
        )

    return examples


def write_json(path: pathlib.Path, payload: object) -> None:
    """Writes a JSON payload with UTF-8 and stable formatting.

    Parameters:
        path: Output path.
        payload: JSON-serializable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_collections(repo_root: pathlib.Path) -> int:
    """Generates ``collection_{theme}.json`` files for each year/theme.

    Parameters:
        repo_root: Repository root path.

    Returns:
        Total number of collection files written.
    """
    count = 0
    for theme, year_map in THEME_SOURCES.items():
        for year, (source_rel_path, question_text) in year_map.items():
            source_path = repo_root / source_rel_path
            answers = parse_txt_answers(source_path)
            output_path = repo_root / "data" / str(year) / f"collection_{theme}.json"
            write_json(
                output_path,
                [{"question": question_text, "answers": answers}],
            )
            count += 1
    return count


def build_gold_pairs(repo_root: pathlib.Path) -> tuple[int, int]:
    """Generates MatchGraph and HarmonizationExample files for all themes.

    Parameters:
        repo_root: Repository root path.

    Returns:
        Tuple ``(matchgraph_count, examples_count)``.

    Raises:
        ValueError: If annotation keys do not match expected year pairs.
    """
    matchgraph_count = 0
    examples_count = 0
    answers_cache: dict[tuple[str, int], list[str]] = {}

    for theme, year_map in THEME_SOURCES.items():
        theme_annotations = ANNOTATIONS[theme]
        years = sorted(year_map)
        expected_pairs = set(itertools.combinations(years, 2))
        annotated_pairs = set(theme_annotations)

        missing_pairs = expected_pairs - annotated_pairs
        extra_pairs = annotated_pairs - expected_pairs
        if missing_pairs or extra_pairs:
            raise ValueError(
                f"Theme '{theme}' has mismatched pair coverage. "
                f"Missing={sorted(missing_pairs)} Extra={sorted(extra_pairs)}"
            )

        for year_pair in sorted(expected_pairs):
            year1, year2 = year_pair
            source1, question1 = year_map[year1]
            source2, question2 = year_map[year2]

            cache_key_1 = (theme, year1)
            cache_key_2 = (theme, year2)

            if cache_key_1 not in answers_cache:
                answers_cache[cache_key_1] = parse_txt_answers(repo_root / source1)
            if cache_key_2 not in answers_cache:
                answers_cache[cache_key_2] = parse_txt_answers(repo_root / source2)

            answers1 = answers_cache[cache_key_1]
            answers2 = answers_cache[cache_key_2]
            edges = theme_annotations[year_pair]

            validate_annotations(theme, year_pair, answers1, answers2, edges)

            matchgraph = build_matchgraph(
                question1=question1,
                answers1=answers1,
                question2=question2,
                answers2=answers2,
                edges=edges,
            )
            examples = build_examples(
                question1=question1,
                answers1=answers1,
                question2=question2,
                answers2=answers2,
                edges=edges,
            )

            gold_dir = repo_root / "data" / "gold"
            matchgraph_path = gold_dir / f"matchgraph_{theme}_{year1}_{year2}.json"
            examples_path = gold_dir / f"examples_{theme}_{year1}_{year2}.json"

            write_json(matchgraph_path, matchgraph)
            write_json(examples_path, examples)

            matchgraph_count += 1
            examples_count += 1

    return matchgraph_count, examples_count


def main() -> None:
    """Entry point for gold dataset generation."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    collections_count = build_collections(repo_root)
    matchgraph_count, examples_count = build_gold_pairs(repo_root)

    print("Gold dataset build complete.")
    print(f"- Collections written: {collections_count}")
    print(f"- MatchGraphs written: {matchgraph_count}")
    print(f"- Examples written: {examples_count}")


if __name__ == "__main__":
    main()
