#!/bin/sh
# Use a checkout with the PR history and the project Python dependencies.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=$(mktemp -d "${TMPDIR:-/tmp}/sr-competition.XXXXXXXX")
echo "Writing new observations in $folder"
mkdir "$folder/engines" "$folder/context" "$folder/fresh" "$folder/saved"
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
extract original 83388af93aa8f53add5251675e32389185053584
extract context 271c773b26cf3ae3c2ec6ebc6d318d9c63ab6aeb
extract focus b82de7ca6b4c00d4d4ae5e46d073d5649d6eac58
extract refusal e5a8eafd9023fa808ec6ebfca8865b40732ceeb3
extract combined 655c3bb30ab858da0887f0c6a1a26aa109c3e3cb

# F and R both touch the parser. Their joint code is copied from the tested
# merge. Only C changes the associative and hippocampal modules.
copy_modules() {
    origin=$folder/engines/$1/$src/core
    into=$folder/engines/$2/$src/core
    shift 2
    for module do
        cp "$origin/$module.py" "$into/"
    done
}
cp -R "$folder/engines/context" "$folder/engines/focus_refusal"
copy_modules combined focus_refusal prefrontal_cortex intent_echo
for start in context focus refusal; do
    dest=${start}_competition
    if [ "$start" = context ]; then dest=competition; fi
    cp -R "$folder/engines/$start" "$folder/engines/$dest"
    copy_modules combined "$dest" associative_echo hippocampal_lexicon temporal_hippocampal_indexing
done

# Rebuild the old receipts from the original controller. Its original
# acceptance check failed. The replayer verifies all three archive hashes.
export PYTHONHASHSEED=0
rc=0
"$python_bin" "$folder/engines/original/$scripts/benchmark_unconscious_intent_echo.py" \
    --native --transfer --rows "$folder/old.rows.json" > "$folder/old.json" || rc=$?
test "$rc" -eq 1
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    set --
    if [ "$seed" = 0 ]; then set -- --restore-from-rows "$folder/old.rows.json"; fi
    "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" "$@" \
        --engine-root "$folder/engines/combined/$src" --rows "$folder/saved/combined.$seed.rows.json" \
        > "$folder/saved/combined.$seed.json"
done

for split in context fresh; do
    for seed in 0 818; do
        export PYTHONHASHSEED=$seed
        for arm in context focus refusal focus_refusal competition focus_competition refusal_competition combined; do
            echo "$split, seed $seed, $arm"
            "$python_bin" "$scripts/benchmark_cue_competition.py" \
                --engine-root "$folder/engines/$arm/$src" --split "$split" \
                --rows "$folder/$split/$arm.$seed.json"
        done
    done
done
# Exit 1 denotes the original failed release gate. Exact reproduction
# requires the complete JSON to match, including failures.
rc=0
"$python_bin" "$scripts/score_cue_competition.py" "$folder" > "$folder/metrics.json" || rc=$?
test "$rc" -eq 1
cmp "$folder/metrics.json" docs/benchmarks/unconscious-cue-competition.metrics.json
echo "Reproduced both matrices and the saved control."

export PYTHONHASHSEED=0
for arm in context combined; do
    "$python_bin" "$scripts/probe_cue_interference.py" "$folder" "$arm" > "$folder/$arm.interference.json"
    case "$arm" in
        context) expected=8dae665b9b30cb686ec870f64ec861a8c843d781daa2be64223695e3600f3441 ;;
        combined) expected=db2592b27cfe45d9256f6962da5a58b54831c5bab1257292e9a39a24351e9fcc ;;
    esac
    "$python_bin" -c 'from pathlib import Path
import hashlib, sys
if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    raise SystemExit("Different detour intervention results")' "$folder/$arm.interference.json" "$expected"
done
echo "Reproduced both interference checks."
