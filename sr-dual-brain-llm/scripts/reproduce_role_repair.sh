#!/bin/sh
# Use a complete run of reproduce_same_word.sh once.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed same-word study directory}
cmp "$folder/same_word.json" docs/benchmarks/unconscious-cue-roles-same-word.metrics.json
mkdir "$folder/new_words"
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
extract repair c248e892e298ad3e8ab59a05f8729c30944945f9

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in repair; do
        engine=$folder/engines/$arm/$src
        echo "Role repair, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_same_word.py" repair transfer --arm "$arm" \
            --engine-root "$engine" --rows "$folder/transfer/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_same_word.py" repair roles --arm "$arm" \
            --engine-root "$engine" --rows "$folder/roles/$arm.$seed.json"
        "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" \
            --engine-root "$engine" --rows "$folder/saved/$arm.$seed.rows.json" \
            > "$folder/saved/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_same_word.py" repair returns --engine-root "$engine" \
            --rows "$folder/returns/$arm.$seed.json"
        for split in context fresh; do
            echo "Earlier $split, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_same_word.py" repair recheck --engine-root "$engine" \
                --split "$split" --rows "$folder/$split/$arm.$seed.json"
        done
    done
done

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in repair; do
        echo "Same-word repair, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_same_word.py" repair word --engine-root "$folder/engines/$arm/$src" \
            --rows "$folder/same_word/$arm.$seed.json"
    done
done
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in clause owner repair; do
        echo "Additional words, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_same_word.py" repair new_words --engine-root "$folder/engines/$arm/$src" \
            --rows "$folder/new_words/$arm.$seed.json"
    done
done

"$python_bin" "$scripts/score_role_repair.py" "$folder" > "$folder/repair.json"
cmp "$folder/repair.json" docs/benchmarks/unconscious-cue-roles-repair.metrics.json
echo "Reproduced role repair and additional words."
