# Notebooks

This directory contains Jupyter notebooks demonstrating how to use dzai.

## Available Notebooks

| Notebook | Description |
|----------|-------------|
| [01_ollama_inference.ipynb](01_ollama_inference.ipynb) | Complete guide to using Ollama for local LLM inference |

## Prerequisites

1. **Install Jupyter**:
   ```bash
   pip install jupyter
   ```

2. **Install dzai with providers**:
   ```bash
   pip install -e ".[providers]"
   ```

3. **Start Jupyter**:
   ```bash
   jupyter notebook
   ```

## Running the Notebooks

From the project root:

```bash
cd notebooks
jupyter notebook
```

Then open `01_ollama_inference.ipynb` to follow along.

## Ollama Setup

Before running the Ollama notebook, ensure:

1. **Ollama installed**: [Download from ollama.com](https://ollama.com/download)
2. **Server running**: `ollama serve`
3. **Model pulled**: `ollama pull llama3.2:3b`

```bash
# Check available models
ollama list

# Pull a model
ollama pull llama3.2:3b
```