# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

import flask
import mistune

from .._typing import Final, cast
from ..census_br import CensusBR

#: The Flask application.
app: Final[flask.Flask] = flask.Flask(__name__)

SECRET_KEY: str | None = os.environ.get('SECRET_KEY')
if not SECRET_KEY:
    import secrets
    SECRET_KEY = secrets.token_hex()  # pyright: ignore
app.config['SECRET_KEY'] = SECRET_KEY


@app.route('/')
@app.route('/index')
def index() -> str:
    return flask.render_template('index.html')


@app.route('/census-br')
def census_br() -> str:
    census = CensusBR()
    questions = '\n<hr/>'.join(
        cast(str, mistune.html(q.to_markdown()))
        for q in census.questions)
    return flask.render_template('census-br.html', questions=questions)
