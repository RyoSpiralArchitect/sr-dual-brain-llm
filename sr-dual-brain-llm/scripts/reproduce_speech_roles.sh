#!/bin/sh
# Use a complete run of reproduce_compact_episode.sh once.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed compact study directory}
cmp "$folder/compact.json" docs/benchmarks/unconscious-cue-roles-compact.metrics.json
mkdir "$folder/speech"
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
extract speech a9190a429c0bc5efe1442f7bfd56f96963dc6df0

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in compact speech; do
        echo "Speaker and episode, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_speech_roles.py" speech --engine-root "$folder/engines/$arm/$src" \
            --rows "$folder/speech/$arm.$seed.json"
    done
done
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for panel in direction same_word new_words; do
        echo "Recheck $panel, speech, seed $seed"
        command=$panel
        if [ "$panel" = same_word ]; then command=word; fi
        "$python_bin" "$scripts/benchmark_speech_roles.py" "$command" \
            --engine-root "$folder/engines/speech/$src" --rows "$folder/$panel/speech.$seed.json"
    done
done

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in speech; do
        engine=$folder/engines/$arm/$src
        echo "Speech roles, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_speech_roles.py" transfer --arm "$arm" \
            --engine-root "$engine" --rows "$folder/transfer/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_speech_roles.py" roles --arm "$arm" \
            --engine-root "$engine" --rows "$folder/roles/$arm.$seed.json"
        "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" \
            --engine-root "$engine" --rows "$folder/saved/$arm.$seed.rows.json" \
            > "$folder/saved/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_speech_roles.py" returns --engine-root "$engine" \
            --rows "$folder/returns/$arm.$seed.json"
        for split in context fresh; do
            echo "Earlier $split, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_speech_roles.py" recheck --engine-root "$engine" \
                --split "$split" --rows "$folder/$split/$arm.$seed.json"
        done
    done
done

# Preserve the failed speaker gate on the new examples.
rc=0
"$python_bin" "$scripts/score_speech_roles.py" "$folder" > "$folder/speech.json" || rc=$?
test "$rc" -eq 1
cmp "$folder/speech.json" docs/benchmarks/unconscious-cue-roles-speech.metrics.json
echo "Reproduced speaker roles and protected episodes."
