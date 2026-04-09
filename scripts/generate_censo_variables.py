# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""
Parser-based generator for CENSO harmonized variables JSON.

Fetches and parses:
  https://raw.githubusercontent.com/datazoompuc/datazoom_social_Stata/master/Censo/datazoom_censo.ado

Generates: dzai/data/censo_variables.json
"""

import json
import pathlib
import re
import urllib.request

SOURCE_URL = (
    "https://raw.githubusercontent.com/datazoompuc/datazoom_social_Stata"
    "/master/Censo/datazoom_censo.ado"
)

FUNC_META = {
    "compat_censo70":     ("1970", "both"),
    "compat_censo80":     ("1980", "both"),
    "compat_censo91dom":  ("1991", "household"),
    "compat_censo91pess": ("1991", "person"),
    "compat_censo00dom":  ("2000", "household"),
    "compat_censo00pess": ("2000", "person"),
    "compat_censo10dom":  ("2010", "household"),
    "compat_censo10pess": ("2010", "person"),
}

# Raw census variable codes to exclude (pre-harmonization names)
RAW_VAR_PAT = re.compile(r'^[Vv]\d+$')


def fetch_ado(url: str) -> str:
    with urllib.request.urlopen(url) as resp:
        return resp.read().decode("utf-8")


def join_continuations(text: str) -> str:
    """Join Stata line continuations (///...)."""
    return re.sub(r'\s*///[^\n]*\n\s*', ' ', text)


def split_functions(text: str) -> list[tuple[str, str]]:
    """Split text into (func_name, block_text) pairs for known compat functions."""
    pattern = re.compile(r'^program define (compat_censo\w+)', re.MULTILINE)
    matches = list(pattern.finditer(text))
    blocks = []
    for i, m in enumerate(matches):
        name = m.group(1)
        if name not in FUNC_META:
            continue
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        blocks.append((name, text[start:end]))
    return blocks


def extract_labels(block: str) -> dict[str, str]:
    """Extract {varname: label} from lab[el] var statements."""
    return dict(
        re.findall(
            r'^\s*lab(?:el)?\s+var\s+(\w+)\s+"([^"]+)"',
            block,
            re.MULTILINE,
        )
    )


def extract_coded_values(block: str) -> dict[str, dict[str, str]]:
    """
    Extract coded values from Stata comment lines like:
      * varname = N - value_text
    """
    result: dict[str, dict[str, str]] = {}
    current_var: str | None = None
    for line in block.splitlines():
        # New variable definition in comment
        m = re.match(r'^\s*\*\s+(\w+)\s*=\s*(\d+)\s*[-–]\s*(.+)', line)
        if m:
            current_var = m.group(1)
            code = m.group(2)
            label = m.group(3).strip()
            result.setdefault(current_var, {})[code] = label
            continue
        # Continuation line (indented code - label, no variable prefix)
        if current_var:
            m2 = re.match(r'^\s*\*\s+(\d+)\s*[-–]\s*(.+)', line)
            if m2:
                code = m2.group(1)
                label = m2.group(2).strip()
                result[current_var][code] = label
            else:
                # Non-matching comment or code line resets context
                if not re.match(r'^\s*\*', line):
                    current_var = None
    return result


def extract_var_names(block: str) -> list[str]:
    """Extract harmonized variable names from rename and gen statements."""
    names: list[str] = []

    # rename vXXXX varname
    for m in re.finditer(r'^\s*rename\s+\S+\s+(\w+)', block, re.MULTILINE):
        names.append(m.group(1))

    # gen[erate] varname = ...
    for m in re.finditer(r'^\s*g(?:en(?:erate)?)?\s+(\w+)\s*=', block, re.MULTILINE):
        names.append(m.group(1))

    # Filter raw census codes
    return [n for n in names if not RAW_VAR_PAT.match(n)]


def parse_both_block(
    block: str,
    year: str,
    labels: dict[str, str],
    coded: dict[str, dict[str, str]],
) -> list[dict]:
    """
    For 1970/1980 functions that contain both person and household sections.
    Household-only lines are inside "if `d'==1 {" blocks.
    Person-only lines are outside those blocks.
    Lines that appear in both contexts are treated as 'both'.
    """
    hh_vars: set[str] = set()
    person_vars: set[str] = set()

    depth = 0  # brace depth relative to if `d'==1 block
    in_hh_block = False

    for line in block.splitlines():
        # Detect entry into household-only block
        if re.match(r"^\s*if\s+`d'==1\s*\{", line):
            in_hh_block = True
            depth = 1
            continue

        if in_hh_block:
            depth += line.count('{') - line.count('}')
            if depth <= 0:
                in_hh_block = False
                depth = 0
                continue

            # Inside household block — collect var names
            for m in re.finditer(r'^\s*rename\s+\S+\s+(\w+)', line):
                if not RAW_VAR_PAT.match(m.group(1)):
                    hh_vars.add(m.group(1))
            for m in re.finditer(r'^\s*g(?:en(?:erate)?)?\s+(\w+)\s*=', line):
                if not RAW_VAR_PAT.match(m.group(1)):
                    hh_vars.add(m.group(1))
        else:
            # Outside household block — person context
            for m in re.finditer(r'^\s*rename\s+\S+\s+(\w+)', line):
                if not RAW_VAR_PAT.match(m.group(1)):
                    person_vars.add(m.group(1))
            for m in re.finditer(r'^\s*g(?:en(?:erate)?)?\s+(\w+)\s*=', line):
                if not RAW_VAR_PAT.match(m.group(1)):
                    person_vars.add(m.group(1))

    entries = []
    for vname in hh_vars:
        entries.append(_make_entry(vname, year, "household", labels, coded))
    for vname in person_vars - hh_vars:
        entries.append(_make_entry(vname, year, "person", labels, coded))
    # Variables in both person and household contexts
    for vname in person_vars & hh_vars:
        entries.append(_make_entry(vname, year, "both", labels, coded))

    return entries


def _make_entry(
    name: str,
    year: str,
    file_type: str,
    labels: dict[str, str],
    coded: dict[str, dict[str, str]],
) -> dict:
    entry: dict = {
        "name": name,
        "description": labels.get(name, ""),
        "file_type": file_type,
        "years": [year],
    }
    if name in coded:
        entry["values"] = coded[name]
    return entry


def parse_single_block(
    block: str,
    year: str,
    file_type: str,
    labels: dict[str, str],
    coded: dict[str, dict[str, str]],
) -> list[dict]:
    names = extract_var_names(block)
    seen: set[str] = set()
    entries = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        entries.append(_make_entry(name, year, file_type, labels, coded))
    return entries


def merge_entries(all_entries: list[dict]) -> list[dict]:
    """Merge entries with the same (name, file_type), accumulating years."""
    merged: dict[tuple[str, str], dict] = {}
    for entry in all_entries:
        key = (entry["name"], entry["file_type"])
        if key not in merged:
            merged[key] = {**entry}
        else:
            existing = merged[key]
            for yr in entry["years"]:
                if yr not in existing["years"]:
                    existing["years"].append(yr)
            if not existing["description"] and entry["description"]:
                existing["description"] = entry["description"]
            if "values" not in existing and "values" in entry:
                existing["values"] = entry["values"]
    # Sort years within each entry
    for entry in merged.values():
        entry["years"] = sorted(set(entry["years"]))
    return list(merged.values())


def main() -> None:
    print("Fetching .ado file...")
    raw = fetch_ado(SOURCE_URL)
    raw = join_continuations(raw)

    blocks = split_functions(raw)
    print(f"Found {len(blocks)} compat functions: {[b[0] for b in blocks]}")

    all_entries: list[dict] = []
    for func_name, block in blocks:
        year, file_type = FUNC_META[func_name]
        labels = extract_labels(block)
        coded = extract_coded_values(block)

        if file_type == "both":
            entries = parse_both_block(block, year, labels, coded)
        else:
            entries = parse_single_block(block, year, file_type, labels, coded)

        all_entries.extend(entries)
        print(f"  {func_name}: {len(entries)} variables, {len(labels)} labels")

    variables = merge_entries(all_entries)
    variables.sort(key=lambda v: (v["file_type"], v["name"]))
    print(f"\nTotal unique variables after merge: {len(variables)}")

    out = pathlib.Path("dzai/data/censo_variables.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "source": "https://github.com/datazoompuc/datazoom_social_Stata",
                "survey": "Censo Demográfico",
                "years": ["1970", "1980", "1991", "2000", "2010"],
                "variables": variables,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"Wrote {len(variables)} variables to {out}")


if __name__ == "__main__":
    main()
