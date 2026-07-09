# Stata Graph Generator

## Setup

```
source venv/bin/activate        # (or venv\Scripts\activate on Windows)
pip install openpyxl networkx pydot
```

## 1. `generate_dictionary.py`

```
python generate_dictionary.py <ano>
```

Output: `graphs/dictionaries/{ano}_dictionary.py`

```
python generate_dictionary.py 1980
```

## 2. `generate_harmonized_dictionary.py`

```
python generate_harmonized_dictionary.py <caminho_do_xlsx>
```

Output: `graphs/dictionaries/harmonized_dictionary.py`

```
python generate_harmonized_dictionary.py "C:\Users\admin\Downloads\CENSO_Dicionario_compatibilizado.xlsx"
```

## 3. `stata_parser.py`

```
python stata_parser.py <dictionary_path> <ado_path> <harmonized_dictionary_path> <output_json_path>
```
Output: `graphs/json-graphs/1980_parsed.json`

```
python stata_parser.py graphs/dictionaries/1980_dictionary.py stata-files/compat_censo80.ado graphs/dictionaries/harmonized_dictionary.py graphs/json-graphs/1980_parsed.json
```

## 4. `generate_graph.py`

```
python generate_graph.py <ano> <caminho_do_json>
```

Output: `graphs/{ano}_graph.py`

```
python generate_graph.py 1980 graphs/json-graphs/1980_parsed.json
```

Then run the generated script from the repository root:

```
python graphs/1980_graph.py
```