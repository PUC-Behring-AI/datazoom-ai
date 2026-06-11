# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pathlib

import flask
import mistune

from ..census_br import CensusBR
from ..model import Question
from ..typing import cast


"""Census BR routes and question-rendering logic."""

def _render_question(
        q: object,
        pdf_map: dict[str, str],
        app: flask.Flask,
) -> str:
    """Render a single question as an HTML card, with an optional PDF link."""
    assert isinstance(q, Question)
    year = q.label.split('.')[0]
    html = cast(str, mistune.html(q.to_markdown()))
    if year in pdf_map:
        pdf_url = flask.url_for('census_br_doc', filename=pdf_map[year])
        link = (
            f'<a class="pdf-link" href="{pdf_url}" target="_blank"'
            f' title="Questionário {year} (PDF)">📄 Questionário {year}</a>'
        )
        html = html + link
    return '<div class="census-section">' + html + '<hr/></div>'


def register_routes(
        app: flask.Flask,
        docs_dir: pathlib.Path,
        pdf_map: dict[str, str],
) -> None:
    """Register Census BR routes on *app*."""

    @app.route('/docs/census_br/<path:filename>')
    def census_br_doc(filename: str) -> flask.Response:
        return flask.send_from_directory(docs_dir, filename)

    @app.route('/census-br')
    def census_br() -> str:
        census = CensusBR()
        questions = '\n'.join(
            _render_question(q, pdf_map, app) for q in census.questions)
        return flask.render_template('census-br.html', questions=questions)
