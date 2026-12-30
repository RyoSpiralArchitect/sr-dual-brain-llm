#!/bin/sh
# Use the output directory from the worker study.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed worker study directory}
cmp "$folder/workers.json" docs/benchmarks/unconscious-cue-roles-workers.metrics.json
sh "$scripts/reproduce_role_boundaries.sh" --voice "$folder"
mkdir "$folder/dialogues"
export PYTHONDONTWRITEBYTECODE=1
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for panel in worker direct extra speech boundaries dialogue voices; do
        case "$panel" in
            dialogue|voices) engines="baseline repeat voice";;
            *) engines=voice;;
        esac
        for arm in $engines; do
            echo "Local sessions, $panel, $arm, seed $seed"
            "$python_bin" "$scripts/benchmark_role_workers.py" "$panel" --engine-root "$folder/engines/$arm/$src" \
                --jobs "${ROLE_JOBS:-1}" --rows "$folder/dialogues/$panel$arm$seed.json"
        done
    done
done
"$python_bin" "$scripts/score_dialogue_roles.py" "$folder" > "$folder/dialogue.json"
cmp "$folder/dialogue.json" docs/benchmarks/unconscious-cue-roles-dialogue.metrics.json
echo "Reproduced the crossed conversation roles and all protected paths."
