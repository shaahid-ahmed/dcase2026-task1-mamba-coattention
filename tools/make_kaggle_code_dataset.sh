#!/usr/bin/env bash
# Upload this code folder to Kaggle as a private dataset named "bst-replication" (needs the Kaggle CLI
# and ~/.kaggle/kaggle.json). Run it again after changing the code: it pushes a new version.
#   bash tools/make_kaggle_code_dataset.sh [your-kaggle-username]
set -euo pipefail
cd "$(dirname "$0")/.."
USER_NAME=${1:-$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])")}
STAGE=$(mktemp -d)/bst-replication
mkdir -p "$STAGE"
# code only: no repos, data, results, checkpoints or environments
python3 - "$STAGE" <<'PY'
import shutil, sys
shutil.copytree(".", sys.argv[1], dirs_exist_ok=True, ignore=shutil.ignore_patterns("external", "results", "data", "checkpoints", "scratch", ".venv*", "__pycache__", ".git"))
PY
cat > "$STAGE/../dataset-metadata.json" <<JSON
{"title": "bst-replication", "id": "$USER_NAME/bst-replication", "licenses": [{"name": "other"}]}
JSON
cd "$STAGE/.."
if kaggle datasets status "$USER_NAME/bst-replication" >/dev/null 2>&1; then
  kaggle datasets version -p . -m "update $(date +%F)" --dir-mode zip
else
  kaggle datasets create -p . --dir-mode zip
fi
echo "Uploaded. In each Kaggle notebook: Add Input > Datasets > Your Datasets > bst-replication"
