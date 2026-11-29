# DataZoom AI

An AI assistant for the harmonization of survey questionnaire data at scale using LLMs.

DataZoom AI is a joint project of [PUC-Behring AI](https://www.puc-rio.br/ai) and the [DataZoom](https://github.com/datazoompuc) group of the Department of Economics of PUC-Rio.

## Overview

Harmonization of survey questionnaire data is a time-consuming and error prone task traditionally done by hand.  A human expert reads the questionnaires and manually builds correspondences between the items of one wave and those of another.

DataZoom AI is an AI assistant that automates the most labor-intensive parts of survey questionnaire harmonization.  It takes as input Markdown representations of survey questionnaires and run these through a *data harmonization pipeline* that uses LLMs to construct correspondences between items of different survey instruments.  The output is a match graph that allows for easy visual inspection by human experts.

DataZoom AI's data harmonization pipeline consists of two stages:

<p align="center">
  <img src="docs/figs/pipeline.svg" alt="Data harmonization pipeline" width="600" />
</p>

The first stage, *question match*, uses an LLM to select harmonization candidates, i.e., pairs of questions which are deemed “harmonizable”.  The second stage, *answer match*, harmonizes the possible answers of the selected candidate pairs.

Answer match takes a pair of answers `(A,B)` from different questions `Qi` and `Qj` and uses an LLM to decide the entailment `(Qi,A) ⊨ (Qj,B)`, i.e., whether the assumption that `A` is the answer of `Qi` most likely implies that `B` is the answer of `Qj`.  The result is a set of entailment decisions which are used to construct a *match graph*.

## Installation

The DataZoom AI Python package can be installed directly from [GitHub](https://github.com/PUC-Behring-AI/datazoom-ai/) using:

```shell
$ pip install https://github.com/PUC-Behring-AI/datazoom-ai.git
```

### Development

Install the development dependencies and run the test suite:
```shell
$ make install-dev
$ make check
```
