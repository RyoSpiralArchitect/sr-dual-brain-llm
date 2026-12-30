#!/bin/sh
# Preserve the failed comparison before adapting to those examples.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
mode=repair
arm=boundaries
if [ "${1:-}" = --forms ]; then
    shift
    mode=forms
    arm=forms
elif [ "${1:-}" = --repeat ]; then
    shift
    mode=repeat
    arm=repeat
elif [ "${1:-}" = --voice ]; then
    shift
    mode=voice
    arm=voice
fi
folder=${1:?Pass the prior study directory}
if [ "$mode" = repair ]; then
    cmp "$folder/speech.json" docs/benchmarks/unconscious-cue-roles-speech.metrics.json
    mkdir "$folder/boundaries"
elif [ "$mode" = repeat ]; then
    cmp "$folder/forms.json" docs/benchmarks/unconscious-cue-roles-forms.metrics.json
elif [ "$mode" = voice ]; then
    cmp "$folder/repeat.json" docs/benchmarks/unconscious-cue-roles-repeat.metrics.json
else
    cmp "$folder/boundaries.json" docs/benchmarks/unconscious-cue-roles-boundaries.metrics.json
fi
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
if [ "$mode" = repair ]; then
    extract boundaries d3128b0eae8d9af2f971f4e1dd2092ef3a668487
elif [ "$mode" = repeat ]; then
    extract repeat b4dd09512dbf43e20aaf93b402c59a38097c4d42
elif [ "$mode" = voice ]; then
    extract voice 49e7a4ccb1f43b3768f7f6080fb0e6abd14f5f3a
else
    extract forms 5faed3b3d801de8964b9e67f2e84b6234e4f7b4f
fi

engine=$folder/engines/$arm/$src
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    if [ "$mode" = repair ]; then
        "$python_bin" "$scripts/benchmark_speech_roles.py" repair boundaries \
            --engine-root "$folder/engines/speech/$src" --rows "$folder/boundaries/speech.$seed.json"
    fi
    for panel in boundaries speech direction same_word new_words; do
        echo "Recheck $panel, $arm, seed $seed"
        command=$panel
        if [ "$panel" = same_word ]; then command=word; fi
        "$python_bin" "$scripts/benchmark_speech_roles.py" "$mode" "$command" \
            --engine-root "$engine" --rows "$folder/$panel/$arm.$seed.json"
    done
done
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for panel in transfer roles; do
        echo "Recheck $panel, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_speech_roles.py" "$mode" "$panel" --arm "$arm" \
            --engine-root "$engine" --rows "$folder/$panel/$arm.$seed.json"
    done
    "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" \
        --engine-root "$engine" --rows "$folder/saved/$arm.$seed.rows.json" \
        > "$folder/saved/$arm.$seed.json"
    "$python_bin" "$scripts/benchmark_speech_roles.py" "$mode" returns --engine-root "$engine" \
        --rows "$folder/returns/$arm.$seed.json"
    for split in context fresh; do
        echo "Earlier $split, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_speech_roles.py" "$mode" recheck --engine-root "$engine" \
            --split "$split" --rows "$folder/$split/$arm.$seed.json"
    done
done

if [ "$mode" = repair ]; then
    # The uncontracted proposal produced one unwanted return. Preserve that failure.
    rc=0
    "$python_bin" "$scripts/score_speech_roles.py" --repair "$folder" > "$folder/boundaries.json" || rc=$?
    test "$rc" -eq 1
elif [ "$mode" = repeat ]; then
    "$python_bin" "$scripts/score_role_forms.py" --repeat "$folder" > "$folder/repeat.json"
elif [ "$mode" = voice ]; then
    # The combined scorer also checks the independent worker results.
    exit 0
else
    "$python_bin" "$scripts/score_role_forms.py" "$folder" > "$folder/forms.json"
fi
cmp "$folder/$arm.json" "docs/benchmarks/unconscious-cue-roles-$arm.metrics.json"
echo "Reproduced $arm and protected episodes."
