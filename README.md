# DataZoom AI

An AI assistant for the harmonization of survey questionnaire data at scale using LLMs.

DataZoom AI is a joint project of [PUC-Behring AI](https://www.puc-rio.br/ai) and the [DataZoom](https://github.com/datazoompuc) group of the Department of Economics of PUC-Rio.

## Overview

Harmonization of survey questionnaire data is a time-consuming and error prone task traditionally done by hand.  A human expert reads the questionnaires and manually builds correspondences between the items of one wave and those of another.

DataZoom AI is an AI assistant that automates the most labor-intensive parts of servery questionnaire harmonization.  It takes as input Markdown representations of survey questionnaires and run these through a *data harmonization pipeline* that uses LLMs to construct correspondences between items of different survey instruments.  The output is a match graph that allows for easy visual inspection by human experts.

DataZoom AI's data harmonization pipeline consists of two stages:

![pipeline](docs/figs/pipeline.svg#gh-jlight-mode-only)

## Installation

The DataZoom AI Python package can be installed directly from [GitHub](https://github.com/PUC-Behring-AI/datazoom-ai/) using:

```shell
$ pip install https://github.com/PUC-Behring-AI/datazoom-ai.git
```

## Development

Install the development dependencies:
```shell
$ make install-dev
```

Run the test suite, use:

```shell
$ make check
```
