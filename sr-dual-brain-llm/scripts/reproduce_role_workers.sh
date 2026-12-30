#!/bin/sh
# Use a complete run of reproduce_compact_episode.sh. This longer check
# runs the actual local session workers. It has no provider dependencies.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed compact episode study directory}
cmp "$folder/compact.json" docs/benchmarks/unconscious-cue-roles-compact.metrics.json
mkdir "$folder/workers"
export PYTHONDONTWRITEBYTECODE=1
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for panel in worker direct extra; do
        case "$panel" in
            worker) engines="baseline clause owner repair direction compact";;
            direct) engines="repair direction compact";;
            extra) engines="direction compact";;
        esac
        for arm in $engines; do
            echo "Local sessions, $panel, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_role_workers.py" "$panel" --engine-root "$folder/engines/$arm/$src" \
                --rows "$folder/workers/$panel$arm$seed.json"
        done
    done
done
"$python_bin" "$scripts/score_role_workers.py" "$folder/workers" > "$folder/workers.json"
cmp "$folder/workers.json" docs/benchmarks/unconscious-cue-roles-workers.metrics.json
echo "Reproduced local worker observations."
