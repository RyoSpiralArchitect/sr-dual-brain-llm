#!/bin/sh
# Use a fresh, complete run of reproduce_cue_roles.sh once.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed role study directory}
cmp "$folder/roles.json" docs/benchmarks/unconscious-cue-roles.metrics.json
mkdir "$folder/transfer"
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
extract intake bd31f05c702d81e10e1d2fb510ce763df064eca0
extract clause c959821b147565f25064afaa57567bc9593edfd1

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in intake clause; do
        engine=$folder/engines/$arm/$src
        echo "Adaptive revision, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_role_admission.py" roles --arm "$arm" \
            --engine-root "$engine" --rows "$folder/roles/$arm.$seed.json"
        "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" \
            --engine-root "$engine" --rows "$folder/saved/$arm.$seed.rows.json" \
            > "$folder/saved/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_role_admission.py" returns --engine-root "$engine" \
            --rows "$folder/returns/$arm.$seed.json"
        for split in context fresh; do
            echo "Earlier $split, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_role_admission.py" recheck --engine-root "$engine" \
                --split "$split" --rows "$folder/$split/$arm.$seed.json"
        done
    done
done

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in bound intake clause; do
        echo "Prospective transfer, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_role_admission.py" transfer --arm "$arm" \
            --engine-root "$folder/engines/$arm/$src" --rows "$folder/transfer/$arm.$seed.json"
    done
done

"$python_bin" "$scripts/score_role_admission.py" "$folder" > "$folder/admission.json"
cmp "$folder/admission.json" docs/benchmarks/unconscious-cue-roles-admission.metrics.json
echo "Reproduced both admission and transfer observations."
