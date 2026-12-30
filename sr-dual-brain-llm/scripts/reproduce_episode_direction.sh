#!/bin/sh
# Use a complete run of reproduce_role_repair.sh once.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed repair study directory}
cmp "$folder/repair.json" docs/benchmarks/unconscious-cue-roles-repair.metrics.json
mkdir "$folder/direction"
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
extract direction 8008b76798f0f84ffe7cb1e93e8efa3b4f194c6a

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in repair direction; do
        echo "Direct competition, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_episode_direction.py" direction --engine-root "$folder/engines/$arm/$src" \
            --rows "$folder/direction/$arm.$seed.json"
    done
    for panel in same_word new_words; do
        command=$panel
        if [ "$panel" = same_word ]; then command=word; fi
        "$python_bin" "$scripts/benchmark_episode_direction.py" "$command" \
            --engine-root "$folder/engines/direction/$src" --rows "$folder/$panel/direction.$seed.json"
    done
done

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in direction; do
        engine=$folder/engines/$arm/$src
        echo "Direct role revision, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_episode_direction.py" transfer --arm "$arm" \
            --engine-root "$engine" --rows "$folder/transfer/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_episode_direction.py" roles --arm "$arm" \
            --engine-root "$engine" --rows "$folder/roles/$arm.$seed.json"
        "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" \
            --engine-root "$engine" --rows "$folder/saved/$arm.$seed.rows.json" \
            > "$folder/saved/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_episode_direction.py" returns --engine-root "$engine" \
            --rows "$folder/returns/$arm.$seed.json"
        for split in context fresh; do
            echo "Earlier $split, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_episode_direction.py" recheck --engine-root "$engine" \
                --split "$split" --rows "$folder/$split/$arm.$seed.json"
        done
    done
done

"$python_bin" "$scripts/score_episode_direction.py" "$folder" > "$folder/direction.json"
cmp "$folder/direction.json" docs/benchmarks/unconscious-cue-roles-direction.metrics.json
echo "Reproduced direct competition and protected episodes."
