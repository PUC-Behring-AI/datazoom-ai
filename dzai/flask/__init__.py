# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import pathlib

import flask

from . import census_br as census_br_module
from . import evals as evals_module
from ..typing import Final

#: The Flask application.
app: Final[flask.Flask] = flask.Flask(__name__)

SECRET_KEY: str | None = os.environ.get('SECRET_KEY')
if not SECRET_KEY:
    import secrets
    SECRET_KEY = secrets.token_hex()
app.config['SECRET_KEY'] = SECRET_KEY

#: Directory containing census PDF documentation.
_DOCS_DIR: Final[pathlib.Path] = (
    pathlib.Path(__file__).parent.parent.parent / 'docs' / 'census_br')

#: Map from census year to questionnaire PDF filename (only years that exist).
_CENSUS_PDF: Final[dict[str, str]] = {
    p.stem.split('-')[2]: p.name
    for p in _DOCS_DIR.glob('Censo-demografico-*-Questionario-Amostra.pdf')
} if _DOCS_DIR.exists() else {}


# ── Simple routes ─────────────────────────────────────────────────────────────

@app.route('/')
@app.route('/index')
def index() -> str:
    return flask.render_template('index.html')


@app.route('/pnad')
def pnad() -> str:
    return flask.render_template('pnad.html')


# ── Feature routes ────────────────────────────────────────────────────────────

census_br_module.register_routes(app, _DOCS_DIR, _CENSUS_PDF)
evals_module.register_routes(app)
