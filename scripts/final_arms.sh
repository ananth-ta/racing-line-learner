#!/usr/bin/env bash
# Reproduce the final in-loop comparison: three arms x seeds on COTA, then the evaluation protocol on all six tracks.
#
#   bash scripts/final_arms.sh                       # all three arms, seeds 0-15 (about 2 days on one machine)
#   SEEDS="0 1" ARMS="base rules" bash scripts/final_arms.sh
#
# Arms and run names (the names the analysis scripts expect):
#   base   no supervisor   runs/cota_v2c_s<seed>
#   rules  rule-based      runs/cota_rules_arm_cj_s<seed>
#   llm    LLM supervisor  runs/cota_llm_nemotron-e4b_latest_fin_s<seed>
# All: preset v2, 8 envs, n_steps 512, batch 256, 1.25M steps; supervisors act every 250k steps with the
# control-branch judge (JUDGE=control) and prompt v3. Training is deterministic: the same code and seed give the same
# checkpoints, so all three arms of a seed share their first 250k steps.
#
# Code: the final runs used commit 852f2a0 (461fb92 only adds the three held-out tracks). The no-supervisor and
# rule-based runs were started on 718aa1b, which differs from 852f2a0 only in a comment and in the LLM's lever text,
# which neither arm reads, so they reproduce on 852f2a0 or later.
#
# Each run is evaluated with the protocol (racing_line_learner.eval: 5 jittered two-lap flying runs, out-lap, standing
# start, 16 robustness starts): eval_protocol.json (cota, sepang_wide, sepang), eval_heldout2.json (monza, budapest)
# and eval_silverstone.json. Then analyse with analysis/ (see README "Reproducing the final results").
#
# Settings (environment variables):
#   SEEDS        seeds to run (default 0-15)
#   ARMS         arms per seed, in order (default "llm base rules")
#   LLM_URL      Ollama server with the model (default http://localhost:11434)
#   LLM_MODEL    model name on that server (default nemotron-e4b:latest; it is the Ollama library's
#                nemotron-3.5-bolt:e4b: `ollama pull nemotron-3.5-bolt:e4b && ollama cp nemotron-3.5-bolt:e4b nemotron-e4b:latest`)
#   CONDA_DIR    Miniforge location with the f1tenth env (default ~/miniforge3, else /content/miniforge as made
#                by scripts/colab_setup.sh); training goes through scripts/colab_run.sh, which activates it
#   CORES        CPU cores for the whole queue (default: all); runs at nice 10
#   EVAL_JOBS    held-out evaluations in parallel at the end (default 8)
# Re-running resumes: finished runs (DONE marker) and existing evaluation files are skipped.
set -o pipefail
cd "$(dirname "$0")/.."
if [ -z "${CONDA_DIR:-}" ]; then
    if [ -d "$HOME/miniforge3" ]; then CONDA_DIR=$HOME/miniforge3; else CONDA_DIR=/content/miniforge; fi
fi
export CONDA_DIR RLL_OUTPUT_DIR="$PWD" OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15"}
ARMS=${ARMS:-"llm base rules"}
URL=${LLM_URL:-http://localhost:11434}
MODEL=${LLM_MODEL:-nemotron-e4b:latest}
TAG=${MODEL//:/_}
PY=$CONDA_DIR/envs/f1tenth/bin/python
EVAL_JOBS=${EVAL_JOBS:-8}
LOG=runs/final_arms.log
mkdir -p runs
say() { echo "[$(date +%m-%d\ %H:%M)] $*" | tee -a $LOG; }

last_ckpt() { ls "$1"/checkpoints/*_steps.zip 2> /dev/null | sort -V | tail -1; }

evaluate() {   # run name: COTA and the two Sepang variants
    local dir=runs/$1 ckpt
    [ -f "$dir/eval_protocol.json" ] && return 0
    ckpt=$(last_ckpt "$dir"); [ -n "$ckpt" ] || { say "no checkpoint for $1"; return 1; }
    say "eval $1"
    PYTHONPATH=src $PY -m racing_line_learner.eval --model "$ckpt" --preset v2 --tracks cota sepang_wide sepang \
        --json "$dir/eval_protocol.json" > "$dir/eval_protocol.txt" 2> "$dir/eval_protocol.err" \
        && say "eval done $1: $(grep -m1 '^cota *flying' "$dir/eval_protocol.txt")" || say "eval FAILED $1"
}

baseline() {   # seed
    local name=cota_v2c_s$1
    if [ ! -f "runs/$name/DONE" ]; then
        say "train $name"
        bash scripts/colab_run.sh -m racing_line_learner.train --run_name "$name" --track cota --preset v2 \
            --n_envs 8 --n_steps 512 --batch_size 256 --timesteps 1250000 --seed "$1" >> "runs/$name.log" 2>&1 \
            && touch "runs/$name/DONE" || { say "train FAILED $name"; return 1; }
    fi
    evaluate "$name"
}

supervised() {   # llm|rules seed
    local name suffix
    if [ "$1" = llm ]; then suffix=_fin; name=cota_llm_${TAG}${suffix}_s$2; else suffix=_cj; name=cota_rules_arm${suffix}_s$2; fi
    if [ ! -f "runs/$name/DONE" ]; then
        if [ "$1" = llm ] && ! curl -s -m 5 "$URL/api/tags" | grep -q "\"$MODEL\""; then
            say "train FAILED $name: $URL is not answering or does not have $MODEL"; return 1
        fi
        say "train $name"
        JUDGE=control RUN_SUFFIX=$suffix LLM_URL=$URL LLM_MODEL=$MODEL LLM_PROMPT=v3 \
            bash scripts/colab_arm.sh "$1" "$2" >> $LOG 2>&1 || { say "train FAILED $name"; return 1; }
    fi
    evaluate "$name"
}

heldout_one() {   # run dir: the three added held-out tracks, separate files
    local dir=$1 ckpt
    ckpt=$(last_ckpt "$dir")
    [ -f "$dir/eval_heldout2.json" ] || PYTHONPATH=src OMP_NUM_THREADS=1 $PY -m racing_line_learner.eval --model "$ckpt" \
        --preset v2 --tracks monza budapest --json "$dir/eval_heldout2.json" > "$dir/eval_heldout2.txt" 2> "$dir/eval_heldout2.err" \
        || say "eval FAILED (monza, budapest) $dir"
    [ -f "$dir/eval_silverstone.json" ] || PYTHONPATH=src OMP_NUM_THREADS=1 $PY -m racing_line_learner.eval --model "$ckpt" \
        --preset v2 --tracks silverstone --json "$dir/eval_silverstone.json" > "$dir/eval_silverstone.txt" \
        2> "$dir/eval_silverstone.err" || say "eval FAILED (silverstone) $dir"
    say "held-out eval done $dir"
}

main() {
    [ -n "$CORES" ] && taskset -cp "$CORES" $BASHPID > /dev/null
    renice -n 10 -p $BASHPID > /dev/null
    say "final arms start (code $(git rev-parse --short HEAD)): seeds $SEEDS, arms $ARMS"
    for s in $SEEDS; do
        for a in $ARMS; do
            case $a in base) baseline "$s" ;; llm|rules) supervised "$a" "$s" ;; *) say "unknown arm $a" ;; esac
        done
    done
    local jobs=runs/final_arms_heldout_jobs.txt s p
    : > $jobs
    for s in $SEEDS; do
        for p in cota_v2c_s cota_rules_arm_cj_s cota_llm_${TAG}_fin_s; do
            [ -f "runs/$p$s/eval_protocol.json" ] && echo "runs/$p$s" >> $jobs
        done
    done
    say "held-out evals: $(wc -l < $jobs) runs, $EVAL_JOBS at a time"
    export -f heldout_one say last_ckpt; export PY LOG
    xargs -P "$EVAL_JOBS" -L 1 bash -c 'heldout_one "$0"' < $jobs
    say "final arms finished"
}

main
