#!/bin/sh
# Preserve the failed comparison before adapting to those examples.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed speaker study directory}
cmp "$folder/speech.json" docs/benchmarks/unconscious-cue-roles-speech.metrics.json
mkdir "$folder/boundaries"
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
extract boundaries d3128b0eae8d9af2f971f4e1dd2092ef3a668487

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in speech boundaries; do
        echo "Additional speaker inventory, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_speech_roles.py" repair boundaries --engine-root "$folder/engines/$arm/$src" \
            --rows "$folder/boundaries/$arm.$seed.json"
    done
    "$python_bin" "$scripts/benchmark_speech_roles.py" repair speech --engine-root "$folder/engines/boundaries/$src" \
        --rows "$folder/speech/boundaries.$seed.json"
done
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for panel in direction same_word new_words; do
        echo "Recheck $panel, boundaries, seed $seed"
        command=$panel
        if [ "$panel" = same_word ]; then command=word; fi
        "$python_bin" "$scripts/benchmark_speech_roles.py" repair "$command" \
            --engine-root "$folder/engines/boundaries/$src" --rows "$folder/$panel/boundaries.$seed.json"
    done
done

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in boundaries; do
        engine=$folder/engines/$arm/$src
        echo "Role boundaries, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_speech_roles.py" repair transfer --arm "$arm" \
            --engine-root "$engine" --rows "$folder/transfer/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_speech_roles.py" repair roles --arm "$arm" \
            --engine-root "$engine" --rows "$folder/roles/$arm.$seed.json"
        "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" \
            --engine-root "$engine" --rows "$folder/saved/$arm.$seed.rows.json" \
            > "$folder/saved/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_speech_roles.py" repair returns --engine-root "$engine" \
            --rows "$folder/returns/$arm.$seed.json"
        for split in context fresh; do
            echo "Earlier $split, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_speech_roles.py" repair recheck --engine-root "$engine" \
                --split "$split" --rows "$folder/$split/$arm.$seed.json"
        done
    done
done


"$python_bin" "$scripts/score_speech_roles.py" --repair "$folder" > "$folder/boundaries.json"
cmp "$folder/boundaries.json" docs/benchmarks/unconscious-cue-roles-boundaries.metrics.json
echo "Reproduced role boundaries and protected episodes."
