#!/usr/bin/env bash
# Build the Kaggle data input on this Mac and upload it as a private Kaggle dataset "bst-data"
# (replaces notebook K0). Run from the bst-replication folder:
#   bash tools/upload_data_to_kaggle.sh [staging folder, default ~/bst-kaggle]
#
# Downloads (MD5-checked): BSD10k-v1.2 audio+features+metadata, BSD35k-CS features+metadata,
# CP-JKU's cached LLM outputs, and the LAION-CLAP, ConvNeXt and M2D checkpoints. Then checks the
# layout and uploads ~13 GB with the Kaggle CLI (credentials from ~/.kaggle/kaggle.json).
# Needs ~30 GB free disk while it runs. The staging folder is outside Documents on purpose:
# iCloud would otherwise try to sync 11 GB of audio.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-bst/bin/python
[ -x "$PY" ] || { echo "Run environment/setup_mac.sh first"; exit 1; }
STAGE=${1:-$HOME/bst-kaggle}
mkdir -p "$STAGE/upload"
FREE_GB=$(df -g "$STAGE" | awk 'NR==2{print $4}')
if [ "$FREE_GB" -lt 30 ]; then echo "Only ${FREE_GB} GB free at $STAGE; need ~30 GB"; exit 1; fi

export BST_DATA="$STAGE/upload/bst-data" BST_CKPT="$STAGE/upload/bst-data/checkpoints"
export BST_SCRATCH="$STAGE/scratch" BST_WORK="$STAGE/work"

echo "== 1/3 download (resumable: rerun this script if it stops)"
"$PY" -m bstrep setup --data BSD10k-v1.2:metadata,features,audio --data BSD35k-CS:metadata,features \
      --llm-cache --checkpoints lclap,convnext,m2d

echo "== 2/3 check the layout the Kaggle notebooks expect"
"$PY" - <<'PY'
import sys
from bstrep import checks, profile
p = profile.detect()
r = checks.Report()
checks.check_dataset(r, p, "BSD10k-v1.2", ["metadata", "features", "audio"])
checks.check_dataset(r, p, "BSD35k-CS", ["metadata", "features"])
checks.check_llm_cache(r, p, ("BSD10k",))
checks.check_ckpts(r, p, ["lclap", "convnext", "m2d"])
sys.exit(1 if r.failed else 0)
PY
rm -rf "$STAGE/scratch" "$STAGE/work"
du -sh "$BST_DATA"

echo "== 3/3 upload to Kaggle"
"$PY" -m pip install --quiet kaggle
KAGGLE="$(dirname "$PY")/kaggle"
USER_NAME=${KAGGLE_USERNAME:-$("$PY" -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null || true)}
[ -n "$USER_NAME" ] || { echo "Set your Kaggle username: KAGGLE_USERNAME=<name> bash tools/upload_data_to_kaggle.sh"; exit 1; }
cat > "$STAGE/upload/dataset-metadata.json" <<JSON
{"title": "bst-data", "id": "$USER_NAME/bst-data", "licenses": [{"name": "CC-BY-4.0"}]}
JSON
"$KAGGLE" datasets create -p "$STAGE/upload" --dir-mode zip
echo
echo "Uploaded (Kaggle may take a while to process ~13 GB). In K1 and K2:"
echo "  Add Input > Datasets > Your Datasets > bst-data   (instead of K0's output)"
echo "You can delete $STAGE afterwards."
