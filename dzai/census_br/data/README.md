# Brazilian Census Questionnaires

## General instructions for transcription

Try to be as faithful as possible to the original questionnaire document.
* Preserve all capitalization and punctuation.
* Each question should start with a section char (`#`), followed by the word `Question`, followed by the question label followed by a dot (`.`).
* Each response should start with a bullet `*`.
  - Use parentheses `()` immediately after the response bullet to register the label of the response in the question (if any).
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
# Question 3. Condição de presença.
* (0) Presente [Morador]
* (1) Ausente [Morador]
* (2) Não morador presente
```

## The "Variable" subsection

Questions that can be linked to a variable should have a corresponding "Variable" subsection:
* The variable subsection should start with `##` followed by the word `Variable`, the variable label, a dot `.`, and a description (if any).
* Each possible value for the variable should start with a bullet `*`.
  - Use the notation `(V:=A)` immediately after the bullet to register the mapping between the variable value `V` and the question answer `A`.  For example, `(1:=1)` means that the value `1` of the variable corresponds to the answer with label `1` in the question.
  - Leave `A` empty if there is no question alternative corresponding to value `V`.
  - The mapping notation should be followed by a description of the meaning of the variable value.

For example:

```markdown
# 2.5. ABASTECIMENTO DE ÁGUA
* (1) Rede geral [Com canalização interna]
* (2) Poço ou nascente [Com canalização interna]
* (3) Outra forma [Com canalização interna]
* (4) Rede geral [Sem canalização interna]
* (5) Poço ou nascente [Sem canalização interna]
* (6) Outra forma [Sem canalização interna]

## Variable v205. Abastecimento de Água
* (1:=1) Rede geral com canalização interna
* (2:=2) Poço ou nascente com canalização interna
* (3:=3) Outra forma com canalização interna
* (4:=4) Rede geral sem canalização interna
* (5:=5) Poço ou nascente sem canalização interna
* (6:=6) Outra forma sem canalização interna
* (branco:=) Domicílios improvisados ou Domicílios coletivos
```

## File-name convention

Use the following name convention for question files:
```
<QUESTION-LABEL>-<VARIABLE-LABEL>-<VARIABLE-DESC>.md`
```
where
* `<QUESTION-LABEL>` is the label of the question in the questionnaire.
* `<VARIABLE-LABEL>` is the label of the variable of the question in the corresponding dct file.
* `<VARIABLE-DESC>` is the English description of the variable of the question in the corresponding dct file (with spaces replaced by dashes "-").

For example, consider this question of the 1970's questionnaire:

```markdown
# 7. Religião
* (1) Católica romana
* (2) Evangélica
* (3) Espírita
* (4) Outra
* (5) Sem religião
```

Its label is `7` and its corresponding variable is `v028` with description "religion".  Hence, the md file should be named `7-v028-religion.md`.
