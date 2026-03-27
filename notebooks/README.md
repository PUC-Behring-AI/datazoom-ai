# Notebooks

This directory contains Jupyter notebooks demonstrating how to use dzai.

## Available Notebooks

| Notebook | Description |
|----------|-------------|
| [01_local_inference.ipynb](01_local_inference.ipynb) | Local LLM inference via LM Studio or Ollama using `dzai.providers` |
| [02_harmonization.ipynb](02_harmonization.ipynb) | Semantic relationship classification for survey data harmonization |

## Prerequisites

1. **Install Jupyter**:
   ```bash
   pip install jupyter
   ```

2. **Install dzai with providers** (installs `openai>=1.0`):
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

Then open `01_local_inference.ipynb` (for provider basics) or `02_harmonization.ipynb` (for the harmonization task).

## Local Server Setup

The notebooks support both **LM Studio** (recommended on macOS) and **Ollama**.

### LM Studio (recommended on macOS — Apple MLX support)

1. **Install**: [Download from lmstudio.ai](https://lmstudio.ai/)
2. **Download a model** via the LM Studio UI (e.g., `lmstudio-community/qwen3-4b-mlx`)
3. **Start the server**: `lms server start`

### Ollama (alternative)

1. **Install**: [Download from ollama.com](https://ollama.com/download)
2. **Start the server**: `ollama serve`
3. **Pull a model**: `ollama pull llama3:8b`