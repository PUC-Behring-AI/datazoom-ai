#!/bin/sh
set -x
dzai -d -l question-match.log -m dzai.census_br\
     task question-match\
     --gt=census-br:common-sense[patch]\
     --examples=[1,1]\
     --llm=openai-gpt-5.4\
     "$@"
