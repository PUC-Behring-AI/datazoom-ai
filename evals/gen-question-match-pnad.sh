#!/bin/sh
set -x
dzai -d -l question-match-pnad.log -m dzai.census_br\
     task question-match\
     --gt=census-br:common-sense[patch]\
     --examples=[1,1]\
     --llm=openai-gpt-5.4\
     ../dzai/pnad_br/data/{1985,1993,2009}\
     --output=question-match-pnad.json "$@"
