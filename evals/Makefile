.PHONY: all
all:
	@echo usage: make run [DEBUG=1] [DRY_RUN=1] [VERBOSE=1]

# Configuration.
GROUND_TRUTHS?= census-br:common-sense
LANGUAGES?= en
MODELS?= ollama-llama3.2
FEW_SHOT?= yes
ZERO_SHOT?= no
SAMPLE?= [1,1]

# Fixed configuration.
SEED?= 0
EXAMPLES?= [1,1]
THEMES?= domicílio,pessoa
SAMPLE_QTHEME?= ${SAMPLE}
SAMPLE_QMATCH?= ${SAMPLE}
SAMPLE_AMATCH?= ${SAMPLE}

DEBUG?= 1
LOG?= log.txt

PYTHON?= python
DZAI?= python -m dzai
RUNS_DIR?= runs
RUNS=

QTHEME?= 1
QMATCH?= 1
AMATCH?= 1
ENDEND?= 1

ENDEND_TAIL=\
  --theme-test='${THEMES}'\
  --theme-examples='${EXAMPLES}'\
  --theme-ground-truth='$(strip $1)[patch]'\
  --question-match-test\
  --question-match-examples='${EXAMPLES}'\
  --question-match-ground-truth='$(strip $1)[patch]'\
  ${NULL}

norm= $(strip $(subst :,-,$1))

define _run_tpl=
RUNS+= ${RUNS_DIR}/$(call norm,$1)-$(call norm,$2)-$3-$4-$5.json
${RUNS_DIR}/$(call norm,$1)-$(call norm,$2)-$3-$4-$5.json:
	${DZAI} $(if ${DEBUG},-d) -l ${LOG} -m dzai.census_br -m dzai.pnad_br\
	task $(strip $1)\
	$(if $(filter $1,question-theme),--themes='$${THEMES}')\
	$(if $3,--llm='$(strip $3)')\
	$(if $4,--language='$(strip $4)')\
	--seed=${SEED}\
	$(if $(filter $5,ex),--examples='$${EXAMPLES}')\
	--ground-truth='$2[patch]'\
	$(if $(filter $1,question-theme),--sample='$${SAMPLE_QTHEME}')\
	$(if $(filter $1,question-match),--sample='$${SAMPLE_QMATCH}')\
	$(if $(filter $1,answer-match),--sample='$${SAMPLE_AMATCH}')\
	$6\
	--output='$$@'\
	$(if ${DRY_RUN},--dry-run)\
	$(if ${VERBOSE},--verbose)\
	${NULL}
endef

run_tpl=\
  $(foreach gt,${GROUND_TRUTHS},\
  $(foreach model,${MODELS},\
  $(foreach lang,${LANGUAGES},\
    $(if $(filter ${FEW_SHOT},yes),\
      $(if ${QTHEME},$(eval $(call _run_tpl,question-theme,${gt},${model},${lang},ex)))\
      $(if ${QMATCH},$(eval $(call _run_tpl,question-match,${gt},${model},${lang},ex)))\
      $(if ${AMATCH},$(eval $(call _run_tpl,answer-match,${gt},${model},${lang},ex,)))\
      $(if ${ENDEND},$(eval $(call _run_tpl,answer-match,${gt}-full,${model},${lang},ex,$(call ENDEND_TAIL,${gt})))))\
    $(if $(filter ${ZERO_SHOT},yes),\
      $(if ${QTHEME},$(eval $(call _run_tpl,question-theme,${gt},${model},${lang},noex)))\
      $(if ${QMATCH},$(eval $(call _run_tpl,question-match,${gt},${model},${lang},noex)))\
      $(if ${AMATCH},$(eval $(call _run_tpl,answer-match,${gt},${model},${lang},noex)))\
      $(if ${ENDEND},$(eval $(call _run_tpl,answer-match,${gt}-full,${model},${lang},noex,$(call ENDEND_TAIL,${gt}))))))))\
  ${NULL}

$(call run_tpl)

run: ${RUNS}
