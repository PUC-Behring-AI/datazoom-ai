import re
import csv
from pathlib import Path

MODELS = [
    "ChatGPT (GPT-4o mini)",
    "Gemini (Gemini 3)",
    "Claude (Sonnet 4.6)",
    "Deepseek R1 (14b)",
    "GPT-OSS (20b High Thinking)",
    "Ministral 3 (8b No Thinking)",
]

# Display names for the Modelo column
MODEL_LABELS = {
    "ChatGPT (GPT-4o mini)": "GPT-4o mini",
    "Gemini (Gemini 3)": "Gemini 3",
    "Claude (Sonnet 4.6)": "Sonnet 4.6",
    "Deepseek R1 (14b)": "Deepseek R1 (14b)",
    "GPT-OSS (20b High Thinking)": "GPT-OSS (20b High Thinking)",
    "Ministral 3 (8b No Thinking)": "Ministral 3 (8b No Thinking)",
}

ENTRADA_RE = re.compile(r'\* Entrada: (\[".+?", ".+?"\] e \[".+?", ".+?"\])')


def parse_prompt_file(path):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    # Find the test Entrada line (after "Questões e alternativas:" or the last one)
    # It's the one on line 32 in each file — easier: find lines matching pattern
    # after the examples section. We want the one after "Considerando os exemplos acima"
    entrada_label = ""
    in_test_section = False
    for line in lines:
        if "Considerando os exemplos acima" in line:
            in_test_section = True
        if in_test_section:
            m = ENTRADA_RE.search(line)
            if m:
                entrada_label = m.group(1)
                break

    responses = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        for model in MODELS:
            if line == f"- {model}:":
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines):
                    # Strip surrounding quotes from values: "R1" ⊇ "R2" → R1 ⊇ R2
                    responses[model] = lines[j].strip().replace('"', '')
                i = j
                break
        i += 1

    # Also strip quotes from entrada label
    entrada_label = entrada_label.replace('"', '')

    return {"entrada": entrada_label, "responses": responses}


def main():
    base = Path(__file__).parent
    prompts = []
    for n in range(1, 7):
        prompts.append(parse_prompt_file(base / f"prompt_{n}.txt"))

    prompt_cols = [f"Prompt {n}" for n in range(1, 7)]
    fieldnames = ["Modelo"] + prompt_cols

    rows = []

    # Row 1: Pares avaliado
    pares_row = {"Modelo": "Pares avaliado"}
    for n, p in enumerate(prompts, 1):
        pares_row[f"Prompt {n}"] = p["entrada"]
    rows.append(pares_row)

    # One row per model
    for model in MODELS:
        row = {"Modelo": MODEL_LABELS[model]}
        for n, p in enumerate(prompts, 1):
            row[f"Prompt {n}"] = p["responses"].get(model, "")
        rows.append(row)

    out = base / "results.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Written: {out}")
    for row in rows:
        print(f"  {row['Modelo']}: {row.get('Prompt 1', '')[:60]}")


if __name__ == "__main__":
    main()
