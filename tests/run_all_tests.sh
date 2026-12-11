#!/usr/bin/env bash
# The test suite used before delivery: every pipeline on stand-in data, offline, on CPU.
# Takes about 1 hour on 2 CPU cores and ~8 GB RAM.
#   bash tests/run_all_tests.sh /tmp/bst-test
set -euo pipefail
T=${1:-/tmp/bst-test}
cd "$(dirname "$0")/.."
export BST_PROFILE=local BST_WORK=$T/work BST_DATA=$T/data BST_CKPT=$T/ckpt HF_HOME=$T/hf HF_HUB_OFFLINE=1
export FAKE_ROBERTA_LAYERS=2 BST_TEST_CPU_FINETUNE=1
mkdir -p "$BST_WORK"

python tests/test_modules.py
python tests/test_exec_script.py
python tests/test_fetch.py
python tests/make_fake_hf_cache.py                                  # offline tokenizers + random CLAP weights
python tests/make_synthetic_data.py --out "$BST_DATA" --ckpt-dir "$BST_CKPT"

python -m bstrep setup --repos --deps
python -m bstrep check --target hatr cpjku nyu-gpu interp cpjku-stage2
python -m bstrep smoke --target hatr
python -m bstrep smoke --target nyu-gpu
python -m bstrep smoke --target cpjku --stages 1,2,3 --batch 3 --accumulate 6 --num-workers 0
# non-smoke paths (tiny data, so they are quick)
python -m bstrep run baseline
python -m bstrep run kucukoglu --parts members,single,convnext,ensemble
python -m bstrep run cpjku --stages 1 --seeds 865021 --llm both --epochs 1 --batch 3 --accumulate 6 --num-workers 0
python -m bstrep collect
echo "ALL TESTS PASSED"
