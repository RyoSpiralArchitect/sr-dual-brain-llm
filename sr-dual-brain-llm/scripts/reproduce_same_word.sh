#!/bin/sh
# Use a complete run of reproduce_role_admission.sh once.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed admission study directory}
cmp "$folder/admission.json" docs/benchmarks/unconscious-cue-roles-admission.metrics.json
mkdir "$folder/same_word"
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
extract inhibit 685f37dd22c2827186707a23898495b9191aba39
extract owner ea81527094b9ec4d7e02a985cb1b1fcd947fbb89

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in inhibit owner; do
        engine=$folder/engines/$arm/$src
        echo "Shared word revision, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_same_word.py" transfer --arm "$arm" \
            --engine-root "$engine" --rows "$folder/transfer/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_same_word.py" roles --arm "$arm" \
            --engine-root "$engine" --rows "$folder/roles/$arm.$seed.json"
        "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" \
            --engine-root "$engine" --rows "$folder/saved/$arm.$seed.rows.json" \
            > "$folder/saved/$arm.$seed.json"
        "$python_bin" "$scripts/benchmark_same_word.py" returns --engine-root "$engine" \
            --rows "$folder/returns/$arm.$seed.json"
        for split in context fresh; do
            echo "Earlier $split, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_same_word.py" recheck --engine-root "$engine" \
                --split "$split" --rows "$folder/$split/$arm.$seed.json"
        done
    done
done

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in clause inhibit owner; do
        echo "Same-word comparison, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_same_word.py" word --engine-root "$folder/engines/$arm/$src" \
            --rows "$folder/same_word/$arm.$seed.json"
    done
done

# The owner revision lost an earlier switch. Preserve its failed check.
rc=0
"$python_bin" "$scripts/score_same_word.py" "$folder" > "$folder/same_word.json" || rc=$?
test "$rc" -eq 1
cmp "$folder/same_word.json" docs/benchmarks/unconscious-cue-roles-same-word.metrics.json
echo "Reproduced role inhibition and owner comparisons."
