# Questionnaire dataset

## General instructions

Try to be as faithful as possible to the original questionnaire document.
* Preserve all capitalization and punctuation.
* Each question should start with a section char (`#`) followed by the question id followed by a dot (`.`).
* Each response should start with a bullet `*`.
  - Use parentheses `()` immediately after the response bullet to register the id of the response in the question (if any).
  - Use square brackets `[]` to register additional information of the responses, such as response class, comments, etc., in parentheses whenever possible.

For example, the question:
```
3 Condição de presença.
  0 Presente               \ Morador
  1 Ausente                /
  2 Não morador presente
```
Should be transcribed as:
```
# 3. Condição de presença.
* (0) Presente [Morador]
* (1) Ausente [Morador]
* (2) Não morador presente
```

## File-name convention

Use the following name convention for question files:
```
<QUESTION-ID>-<VARIABLE-ID>-<VARIABLE-DESC>.md`
```
where
* `<QUESTION-ID>` is the id of the question in the questionnaire.
* `<VARIABLE-ID>` is the id of the variable of the question in the corresponding dct file.
* `<VARIABLE-DESC>` is the English description of the variable of the question in the corresponding dct file (with spaces replaced by dashes "-").

For example, consider this question of the 1970's questionnaire:

```
# 7. Religião
* (1) Católica romana
* (2) Evangélica
* (3) Espírita
* (4) Outra
* (5) Sem religião
```

Its id is `7` and its corresponding variable is `v028` with description "religion".  Hence, the md file should be named `7-v028-religion.md`.
