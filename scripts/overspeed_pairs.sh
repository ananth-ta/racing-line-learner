#!/usr/bin/env bash
# Reproduce the controlled overspeed test: from the 500k-step checkpoint of an unsupervised run, train two branches to
# 1.25M steps, identical (config, environment seed) except overspeed_coef 0 vs 0.5, then evaluate both on all six tracks.
#
#   bash scripts/overspeed_pairs.sh                                  # the 9 pairs in the report
#   SOURCES="cota_v2c_s0 cota_v2c_s1" bash scripts/overspeed_pairs.sh
#
# Output: runs/ovs/<source>_os0.0 and _os0.5, each with model.zip, config.json, train.log and the evaluation files
# eval_protocol.json (cota, sepang_wide, sepang), eval_heldout2.json (monza, budapest), eval_silverstone.json.
# Analyse with analysis/overspeed_pairs.py (COTA) and analysis/overspeed_heldout.py (held-out tracks).
#
# Sources: the report's pairs come from cota_v2c_s0-s2 (made by scripts/final_arms.sh, ARMS=base) and from
# cota_v2b_s0-s5, unsupervised runs trained on the older code at commit d406b14 with the same command
# (racing_line_learner.train --track cota --preset v2 --n_envs 8 --n_steps 512 --batch_size 256 --timesteps 1250000
# --seed N --run_name cota_v2b_sN). Each source needs its checkpoints/ppo_cota_<source>_500000_steps.zip.
# The two branches of a pair train side by side (cores 0-5 and 6-11 by default), at nice 10. Re-running resumes.
# PY: Python of the f1tenth env (default ~/miniforge3/envs/f1tenth/bin/python; on Colab /content/miniforge/envs/...).
set -o pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
SOURCES=${SOURCES:-"cota_v2b_s0 cota_v2b_s1 cota_v2b_s2 cota_v2b_s3 cota_v2b_s4 cota_v2b_s5 cota_v2c_s0 cota_v2c_s1 cota_v2c_s2"}
PY=${PY:-$HOME/miniforge3/envs/f1tenth/bin/python}
CORES_A=${CORES_A:-0-5}
CORES_B=${CORES_B:-6-11}
OVERSPEED=0.5
FROM_STEPS=500000
LOG=runs/overspeed_pairs.log
mkdir -p runs/ovs
say() { echo "[$(date +%m-%d\ %H:%M)] $*" | tee -a $LOG; }

evaluate() {   # run dir: all six tracks, the same three files as the final arms
    local dir=$1 m=$1/model.zip
    [ -f "$dir/eval_protocol.json" ] || PYTHONPATH=src $PY -m racing_line_learner.eval --model "$m" --preset v2 \
        --tracks cota sepang_wide sepang --json "$dir/eval_protocol.json" > "$dir/eval_protocol.txt" 2> "$dir/eval_protocol.err" \
        || say "eval FAILED $dir"
    [ -f "$dir/eval_heldout2.json" ] || PYTHONPATH=src $PY -m racing_line_learner.eval --model "$m" --preset v2 \
        --tracks monza budapest --json "$dir/eval_heldout2.json" > "$dir/eval_heldout2.txt" 2> "$dir/eval_heldout2.err" \
        || say "eval FAILED (monza, budapest) $dir"
    [ -f "$dir/eval_silverstone.json" ] || PYTHONPATH=src $PY -m racing_line_learner.eval --model "$m" --preset v2 \
        --tracks silverstone --json "$dir/eval_silverstone.json" > "$dir/eval_silverstone.txt" 2> "$dir/eval_silverstone.err" \
        || say "eval FAILED (silverstone) $dir"
    say "eval done $dir: $(grep -m1 '^cota *flying' "$dir/eval_protocol.txt")"
}

branch() {   # source run, overspeed value, cores
    local src=runs/$1 os=$2 cores=$3 dir seed
    dir=runs/ovs/$1_os$2
    mkdir -p "$dir"
    seed=$(( $($PY -c "import json;print(json.load(open('$src/run.json'))['seed'])") + 5000 ))
    if [ ! -f "$dir/model.zip" ]; then
        $PY - "$src/run.json" "$os" "$dir/config.json" <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1]))["env_config"]
cfg["overspeed_coef"] = float(sys.argv[2])
json.dump(cfg, open(sys.argv[3], "w"), indent=2)
EOF
        say "train $dir (from $1 at $FROM_STEPS, overspeed $os, env seed $seed)"
        taskset -c "$cores" nice -n 10 env PYTHONPATH=src $PY -m racing_line_learner.in_loop.control \
            --checkpoint "$src/checkpoints/ppo_cota_$1_${FROM_STEPS}_steps.zip" --config "$dir/config.json" \
            --track cota --until 1250000 --n_envs 8 --seed "$seed" --out "$dir/model.zip" > "$dir/train.log" 2>&1 \
            || { say "train FAILED $dir"; return 1; }
    fi
    evaluate "$dir"
}

for s in $SOURCES; do
    [ -f "runs/$s/checkpoints/ppo_cota_${s}_${FROM_STEPS}_steps.zip" ] || { say "no 500k checkpoint for $s, skipped"; continue; }
    branch "$s" 0.0 "$CORES_A" & a=$!
    branch "$s" $OVERSPEED "$CORES_B" & b=$!
    wait $a; wait $b
done
say "overspeed pairs finished"
