#!/bin/sh
# A checkout with the PR history and the project dependencies is sufficient.
set -eu
umask 077
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != --scripted ] && [ "$1" != --all ]; }; then
    echo "Usage: sh $0 [--scripted|--all]" >&2
    exit 2
fi
extent=${1:-primary}
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=$(mktemp -d "${TMPDIR:-/tmp}/sr-roles.XXXXXXXX")
echo "Writing new observations in $folder"
mkdir "$folder/engines" "$folder/context" "$folder/fresh" "$folder/returns" "$folder/saved" "$folder/roles"
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO

extract() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}
extract original 83388af93aa8f53add5251675e32389185053584
extract baseline 17ad787dd359ad620cd01063a2a2f4386e52c7b4
extract grammar ed3d7a6a09396cd8fd7f1f3476f243953c0197fd
extract bound ed3d7a6a09396cd8fd7f1f3476f243953c0197fd
# Hold parsing fixed when isolating the incremental role comparison.
for file in prefrontal_cortex associative_echo; do
    git show "d72e82aaf5a6e62655c0b361e101c3f8fe7373ef:$src/core/$file.py" > "$folder/engines/grammar/$src/core/$file.py"
done

# Restore the literal 480-row archive from its pinned pre-quote engine.
# Its old acceptance criterion failed. The replayer verifies all three hashes.
export PYTHONHASHSEED=0
rc=0
"$python_bin" "$folder/engines/original/$scripts/benchmark_unconscious_intent_echo.py" \
    --native --transfer --rows "$folder/old.rows.json" > "$folder/old.json" || rc=$?
test "$rc" -eq 1
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in baseline bound; do
        set --
        if [ "$seed" = 0 ] && [ "$arm" = baseline ]; then
            set -- --restore-from-rows "$folder/old.rows.json"
        fi
        "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" "$@" \
            --engine-root "$folder/engines/$arm/$src" --rows "$folder/saved/$arm.$seed.rows.json" \
            > "$folder/saved/$arm.$seed.json"
    done
done

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in baseline grammar bound; do
        engine=$folder/engines/$arm/$src
        "$python_bin" "$scripts/benchmark_cue_roles.py" returns --engine-root "$engine" \
            --rows "$folder/returns/$arm.$seed.json"
        for split in context fresh; do
            echo "Earlier $split, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_cue_roles.py" recheck --engine-root "$engine" \
                --split "$split" --rows "$folder/$split/$arm.$seed.json"
        done
    done
done


# Preserve the first failure of every arm, including the 340 observed paths.
mkdir "$folder/interrupted"
git show "c7468bd02fa356d12d19cb720fe072c6d889748b:$scripts/benchmark_cue_roles.py" > "$folder/interrupted/collector.py"
export PYTHONHASHSEED=0
for arm in baseline grammar bound shortcut; do
    variant=$arm
    if [ "$arm" = shortcut ]; then variant=bound; fi
    rc=0
    PYTHONPATH="$scripts" "$python_bin" "$folder/interrupted/collector.py" --arm "$arm" \
        --engine-root "$folder/engines/$variant/$src" --rows "$folder/interrupted/$arm.0.json" \
        2> "$folder/interrupted/$arm.log" || rc=$?
    test "$rc" -eq 1
    grep -q '^ValueError: Source deposit failed$' "$folder/interrupted/$arm.log"
done

for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in baseline grammar bound shortcut; do
        variant=$arm
        if [ "$arm" = shortcut ]; then variant=bound; fi
        echo "Role paths, $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_cue_roles.py" --arm "$arm" \
            --engine-root "$folder/engines/$variant/$src" --rows "$folder/roles/$arm.$seed.json"
    done
done

# The complete-coverage check fails, even when the run reproduces exactly.
rc=0
"$python_bin" "$scripts/score_cue_roles.py" "$folder" > "$folder/roles.json" || rc=$?
test "$rc" -eq 1
cmp "$folder/roles.json" docs/benchmarks/unconscious-cue-roles.metrics.json
echo "Reproduced role histories and earlier comparisons."
if [ "$extent" != primary ]; then
    for step in role_admission same_word role_repair episode_direction compact_episode speech_roles role_boundaries; do
        sh "$scripts/reproduce_$step.sh" "$folder"
    done
    sh "$scripts/reproduce_role_boundaries.sh" --forms "$folder"
    sh "$scripts/reproduce_role_boundaries.sh" --repeat "$folder"
fi
if [ "$extent" = --all ]; then
    sh "$scripts/reproduce_role_workers.sh" "$folder"
    sh "$scripts/reproduce_dialogue_roles.sh" "$folder"
fi
