#!/bin/sh
# Use a complete run of reproduce_role_boundaries.sh --forms. This longer check
# runs the actual local session workers. It has no provider dependencies.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed proposal form study directory}
cmp "$folder/forms.json" docs/benchmarks/unconscious-cue-roles-forms.metrics.json
mkdir "$folder/workers"
export PYTHONDONTWRITEBYTECODE=1
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for panel in worker direct extra speech boundaries; do
        case "$panel" in
            worker) engines="baseline clause owner repair direction compact speech boundaries forms";;
            direct) engines="repair direction compact speech boundaries forms";;
            extra) engines="direction compact speech boundaries forms";;
            speech) engines="compact speech boundaries forms";;
            boundaries) engines="speech boundaries forms";;
        esac
        for arm in $engines; do
            echo "Local sessions, $panel, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_role_workers.py" "$panel" --engine-root "$folder/engines/$arm/$src" \
                --jobs "${ROLE_JOBS:-1}" --rows "$folder/workers/$panel$arm$seed.json"
        done
    done
done
"$python_bin" "$scripts/score_role_workers.py" "$folder/workers" > "$folder/workers.json"
cmp "$folder/workers.json" docs/benchmarks/unconscious-cue-roles-workers.metrics.json
echo "Reproduced local worker observations."
