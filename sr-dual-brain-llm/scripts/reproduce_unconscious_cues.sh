#!/bin/sh
# Run from the repository root with its Python dependencies active.
# No study qualified for promotion. Success here means exact reproduction.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=$(mktemp -d "${TMPDIR:-/tmp}/sr-cue-study.XXXXXXXX")
echo "Study output in $folder"
mkdir "$folder/engines" "$folder/saved" "$folder/fresh" "$folder/intake" "$folder/order" "$folder/common" "$folder/context"
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO

extract_engine() {
    mkdir "$folder/engines/$1"
    git archive --format=tar --output="$folder/$1.tar" "$2" "$src"
    tar -xf "$folder/$1.tar" -C "$folder/engines/$1"
    rm "$folder/$1.tar"
}

check_exit() {
    expected=$1
    shift
    status=0
    "$@" || status=$?
    if [ "$status" -ne "$expected" ]; then
        echo "Expected exit $expected but saw $status from $*" >&2
        exit 1
    fi
}

extract_engine baseline 83388af93aa8f53add5251675e32389185053584
extract_engine quotes 58853d7e39fff0ce0ad282ce5b5c070219e54a3f
extract_engine dynamics 32276e71e44fb96466ea94d2eea5f2a7d23fc042
extract_engine both 138fa6ef1f08bf2dc0b363e855b7b17de47b0c1a
extract_engine speaker 0ee8783729d08c29a78b513d5b0b9ffa4a95c59b
extract_engine context 3421e4a6771bee5d7c849ad4ea097bbcc0c6f1bd

# Recover the exact old input files from the pinned parent. Replay verifies
# all three digests before touching the four new experiments.
saved=$folder/saved
export PYTHONHASHSEED=0
check_exit 1 "$python_bin" "$folder/engines/baseline/$scripts/benchmark_unconscious_intent_echo.py" \
    --native --transfer --rows "$folder/old.rows.json" > "$folder/old.json"
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in baseline quotes dynamics both speaker context; do
        echo "Hash seed $seed, $arm"
        engine=$folder/engines/$arm/$src
        stem=$arm.$seed.json
        set --
        if [ "$seed" = 0 ] && [ "$arm" = baseline ]; then
            set -- --restore-from-rows "$folder/old.rows.json"
        fi
        "$python_bin" "$scripts/replay_unconscious_quoted.py" "$saved/archived" "$@" \
            --engine-root "$engine" --rows "$saved/$arm.$seed.rows.json" > "$saved/$stem"
        case "$arm" in
            baseline|quotes|dynamics|both)
                check_exit 2 "$python_bin" "$scripts/benchmark_unconscious_cue_dynamics.py" \
                    --engine-root "$engine" --rows "$folder/fresh/$stem"
                "$python_bin" "$scripts/probe_cue_intake.py" \
                    --engine-root "$engine" --rows "$folder/intake/$stem"
                ;;
        esac
        if [ "$arm" = both ]; then stem=joint.$seed.json; fi
        case "$arm" in
            baseline|both|speaker)
                check_exit 2 "$python_bin" "$scripts/benchmark_unconscious_cue_order.py" \
                    --engine-root "$engine" --rows "$folder/order/$stem"
                "$python_bin" "$scripts/benchmark_unconscious_cue_order.py" --common-deposits \
                    --engine-root "$engine" --rows "$folder/common/$stem"
                ;;
        esac
        case "$arm" in
            baseline|both|speaker|context)
                "$python_bin" "$scripts/benchmark_unconscious_cue_order.py" --context \
                    --engine-root "$engine" --rows "$folder/context/$stem"
                ;;
        esac
    done
done
reports=docs/benchmarks/unconscious-cue
check_exit 1 "$python_bin" "$scripts/score_cue_dynamics.py" "$folder/fresh" \
    --saved "$saved" --intake "$folder/intake" > "$folder/dynamics.json"
cmp "$folder/dynamics.json" "$reports-dynamics-2026-12-30.metrics.json"
for split in order common context; do
    case "$split" in
        order)   set --; name=order-2026-12-30 ;;
        common)  set -- --common-deposits; name=order-2026-12-30.common ;;
        context) set -- --context; name=context-2026-12-30 ;;
    esac
    check_exit 1 "$python_bin" "$scripts/score_cue_order.py" "$folder/$split" \
        --saved "$saved" "$@" > "$folder/$split.json"
    cmp "$folder/$split.json" "$reports-$name.metrics.json"
done
echo "All four retained reports match byte for byte"
