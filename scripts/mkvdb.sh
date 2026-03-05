#dzai insert sentences -d MANUAL -y 2022 -l pt -t SENTENCE_NLTK_PUNKT_TAB ~/doc/work/2026/02-projeto-datazoom-censo/Censo\ demografico\ 2022\ Manual\ Recenseador.pdf 
dzai create sentences
dzai create paragraphs
for file in "$@"; do
    args=""
    case "$file" in
        *1970*) args="$args -y 1970" ;;
        *1980*) args="$args -y 1980" ;;
        *1991*) args="$args -y 1991" ;;
        *2000*) args="$args -y 2000" ;;
        *2010*) args="$args -y 2010" ;;
        *2022*) args="$args -y 2022" ;;
        *) continue ;;
    esac
    case "$file" in
        *Manual*)       args="$args -d MANUAL" ;;
        *Questionario*) args="$args -d QUESTIONNAIRE" ;;
        *) continue ;;
    esac
    set -x
    dzai insert sentences -t SENTENCE_PHRASPLIT_SPACY -l pt $args "$file"
    dzai insert paragraphs -t PARAGRAPH_NLTK_TEXT_TILING -l pt $args "$file"
    set +x
done
