#!/bin/sh
# Use a complete output directory from reproduce_cue_competition.sh exactly once.
set -eu
umask 077
python_bin=${PYTHON:-python3}
src=sr-dual-brain-llm
scripts=$src/scripts
folder=${1:?Pass the completed competition study directory}
cmp "$folder/metrics.json" docs/benchmarks/unconscious-cue-competition.metrics.json
export PYTHONDONTWRITEBYTECODE=1
unset DUALBRAIN_PG_DSN DUALBRAIN_TEST_PG_DSN DUALBRAIN_UNCONSCIOUS_INTENT_ECHO DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO
mkdir "$folder/engines/retention"
git archive --format=tar --output="$folder/retention.tar" 0837ffd49613d6e58046f311018f986b919b01de "$src"
tar -xf "$folder/retention.tar" -C "$folder/engines/retention"
rm "$folder/retention.tar"

engine=$folder/engines/retention/$src
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    "$python_bin" "$scripts/replay_unconscious_quoted.py" "$folder/saved/archived" \
        --engine-root "$engine" --rows "$folder/saved/retention.$seed.rows.json" > "$folder/saved/retention.$seed.json"
    for split in context fresh; do
        "$python_bin" "$scripts/benchmark_cue_retention.py" recheck --engine-root "$engine" \
            --split "$split" --rows "$folder/$split/retention.$seed.json"
    done
done

mkdir "$folder/returns"
for seed in 0 818; do
    export PYTHONHASHSEED=$seed
    for arm in context combined retention; do
        echo "Return paths $arm, seed $seed"
        "$python_bin" "$scripts/benchmark_cue_retention.py" \
            --engine-root "$folder/engines/$arm/$src" --rows "$folder/returns/$arm.$seed.json"
    done
done
"$python_bin" "$scripts/score_cue_retention.py" "$folder" > "$folder/retention.json"
cmp "$folder/retention.json" docs/benchmarks/unconscious-cue-retention.metrics.json
echo "Reproduced all protected observations and both return checks."
