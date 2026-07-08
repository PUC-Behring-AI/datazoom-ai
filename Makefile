# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

ME:= $(firstword $(MAKEFILE_LIST))
PERL?= perl

# Prints usage message and exits.
perl_usage=\
  BEGIN {\
    $$/ = "";\
    print "Usage: ${MAKE} -f ${me} TARGET";\
    print "Maintainer\047s makefile; the following targets are supported:";\
    print "";\
    my @tgts;\
  }\
  /\#\s([^\n]+)\n(\.PHONY:)\s([\w-]+)\n/ and do {\
    my $$tgt = $$3;\
    my $$doc = $$1;\
    push(@tgts, sprintf("  %-20s  %s", $$tgt, $$doc));\
  };\
  END {\
    print(join("\n", sort(@tgts)));\
    print "";\
  }\
  ${NULL}

.PHONY: usage
usage:
	@${PERL} -wnle '${perl_usage}' ${MAKEFILE_LIST}

perl_package= /\[project\]\nname = '(\w+)'\n/ and print \$$1;
PACKAGE:= $(shell ${PERL} -s -0777 -wlne "${perl_package}" pyproject.toml)

MYPY?= ${PYTHON} -m mypy
PIP?= ${PYTHON} -m pip
PYRIGHT?= ${PYTHON} -m pyright
PYTEST?= ${PYTHON} -m pytest
PYTHON?= python
RUFF?= ${PYTHON} -m ruff
TOX?= tox
TOX_DEBUG_COMMAND?= ${PYTHON}

CHECK_RUFF?= yes
CHECK_MYPY?= yes
CHECK_PYRIGHT?= yes
CHECK_PYTEST?= yes

CHECK_DEPS=
CHECK_DEPS+= $(if $(filter yes,${CHECK_RUFF}),check-ruff)
CHECK_DEPS+= $(if $(filter yes,${CHECK_MYPY}),check-mypy)
CHECK_DEPS+= $(if $(filter yes,${CHECK_PYRIGHT}),check-pyright)
CHECK_DEPS+= $(if $(filter yes,${CHECK_PYTEST}),check-pytest)

# check sources and run testsuite
.PHONY: check
check: ${CHECK_DEPS}

# check sources using mypy
.PHONY: check-mypy
check-mypy:
	${MYPY}

# check sources using pyright
.PHONY: check-pyright
check-pyright:
	${PYRIGHT}

# check sources using pytest
.PHONY: check-pytest
check-pytest:
	${PYTEST}

# check sources using ruff
.PHONY: check-ruff
check-ruff:
	${RUFF} check

# install package
.PHONY: install
install:
	${PIP} install --upgrade -e .

# install extra dependencies
.PHONY: install-extra
install-extra:
	${PIP} install --upgrade '.[extra]'

# install development dependencies
.PHONY: install-dev
install-dev: install-extra
	${PIP} install --upgrade '.[dev]'

# run tox
.PHONY: tox
tox:
	${TOX} ${TOX_OPTIONS} $(if ${ENV},-e ${ENV})

# debug tox environment
.PHONY: tox-debug
tox-debug:
	${TOX} -e $(or ${ENV},py311) -- ${TOX_DEBUG_COMMAND}

# uninstall package
.PHONY: uninstall
uninstall:
	${PIP} uninstall ${PACKAGE}

# publish package
.PHONY: publish
publish: dist-clean
	${PYTHON} -m build
	${PYTHON} -m twine upload dist/*
