#!/bin/sh
# Use a complete run of reproduce_episode_direction.sh once.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed direction study directory}
cmp "$folder/direction.json" docs/benchmarks/unconscious-cue-roles-direction.metrics.json
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
extract compact 59f833bbf58d30ff8da08dc514fc213465ef7874

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for panel in direction same_word new_words; do
        echo "Recheck $panel, compact, seed $seed"
        command=$panel
        if [ "$panel" = same_word ]; then command=word; fi
        "$python_bin" "$scripts/benchmark_episode_direction.py" compact "$command" \
            --engine-root "$folder/engines/compact/$src" --rows "$folder/$panel/compact.$seed.json"
    done
done

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in compact; do
        engine=$folder/engines/$arm/$src
        echo "Compact episode, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_episode_direction.py" compact transfer --arm "$arm" \
            --engine-root "$engine" --rows "$folder/transfer/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_episode_direction.py" compact roles --arm "$arm" \
            --engine-root "$engine" --rows "$folder/roles/$arm.$seed.json"
        "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" \
            --engine-root "$engine" --rows "$folder/saved/$arm.$seed.rows.json" \
            > "$folder/saved/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_episode_direction.py" compact returns --engine-root "$engine" \
            --rows "$folder/returns/$arm.$seed.json"
        for split in context fresh; do
            echo "Earlier $split, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_episode_direction.py" compact recheck --engine-root "$engine" \
                --split "$split" --rows "$folder/$split/$arm.$seed.json"
        done
    done
done

"$python_bin" "$scripts/score_compact_episode.py" "$folder" > "$folder/compact.json"
cmp "$folder/compact.json" docs/benchmarks/unconscious-cue-roles-compact.metrics.json
echo "Reproduced compact episode rechecks."
