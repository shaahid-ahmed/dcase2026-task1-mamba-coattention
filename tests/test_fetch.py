"""python tests/test_fetch.py  - downloads (resume, checksum), unzip + flatten, LLM-cache layout, linking.

Serves Zenodo-shaped zips from a local HTTP server, so no internet is needed."""
import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

tmp = Path(tempfile.mkdtemp())
srv_root = tmp / "srv"
rec = srv_root / "records" / "19868804" / "files"
rec.mkdir(parents=True)
# metadata.zip WITH an extra top folder (must be flattened), features.zip without one
with zipfile.ZipFile(rec / "metadata.zip", "w") as z:
    z.writestr("BSD10k-v1.2/metadata/BSD10k_metadata.csv", "sound_id,class\n1,m-sp\n")
with zipfile.ZipFile(rec / "features.zip", "w") as z:
    z.writestr("features/clap_audio_embeddings/1.npy", b"x")
with zipfile.ZipFile(srv_root / "llm.zip", "w") as z:
    from bstrep import pins
    for rel in pins.LLM_CACHE_FILES.values():
        z.writestr("processed_metadata/" + rel, '{"dataset_index": 0, "raw_response": "[]"}\n')


class Quiet(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(srv_root), **k)

    def log_message(self, *a):
        pass

    def translate_path(self, path):
        return super().translate_path(path.split("?")[0])


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"
os.environ.update(BST_PROFILE="local", BST_WORK=str(tmp / "work"), BST_DATA=str(tmp / "data"),
                  BST_ZENODO_BASE=base, BST_LLM_CACHE_URL=base + "/llm.zip", NO_PROXY="127.0.0.1",
                  no_proxy="127.0.0.1")
for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(k, None)

from bstrep import fetch, profile  # noqa: E402

pins.ZENODO["BSD10k-v1.2"] = ("19868804", {
    "metadata.zip": hashlib.md5((rec / "metadata.zip").read_bytes()).hexdigest(),
    "features.zip": hashlib.md5((rec / "features.zip").read_bytes()).hexdigest(),
    "audio.zip": "0"})
p = profile.detect()
fetch.get_dataset(p, "BSD10k-v1.2", ("metadata", "features"))
root = p.bsd("BSD10k-v1.2")
assert (root / "metadata" / "BSD10k_metadata.csv").exists(), list(root.rglob("*"))
assert (root / "features" / "clap_audio_embeddings" / "1.npy").exists()
assert not list((p.scratch / "zips" / "BSD10k-v1.2").glob("*.zip")), "zips are deleted after extraction"
fetch.get_dataset(p, "BSD10k-v1.2", ("metadata", "features"))          # second call: no-op

# wrong checksum -> clear error, file removed
pins.ZENODO["BSD10k-v1.2"][1]["metadata.zip"] = "deadbeef"
import shutil  # noqa: E402
shutil.rmtree(root / "metadata")
try:
    fetch.get_dataset(p, "BSD10k-v1.2", ("metadata",))
    raise AssertionError("checksum mismatch must stop")
except SystemExit as e:
    assert "checksum" in str(e)

# resume: a partial download is completed (server ignores Range -> restart cleanly)
part = tmp / "dl" / "features.zip.part"
part.parent.mkdir()
part.write_bytes(b"garbage")
fetch.download(base + "/records/19868804/files/features.zip", tmp / "dl" / "features.zip",
               hashlib.md5((rec / "features.zip").read_bytes()).hexdigest())

# Zenodo API path: file list + checksums read from /api/records/<id>
api = srv_root / "api" / "records"
api.mkdir(parents=True)
(api / "19868804").write_text(json.dumps({"id": 19868804, "files": [
    {"key": "metadata.zip", "checksum": "md5:" + hashlib.md5((rec / "metadata.zip").read_bytes()).hexdigest(),
     "links": {"self": base + "/records/19868804/files/metadata.zip"}}]}))
os.environ["BST_DATA"] = str(tmp / "data_api")
p2 = profile.detect()
fetch.get_dataset(p2, "BSD10k-v1.2", ("metadata",))
assert (p2.bsd("BSD10k-v1.2") / "metadata" / "BSD10k_metadata.csv").exists()

fetch.get_llm_cache(p)
for rel in pins.LLM_CACHE_FILES.values():
    assert (p.data / "processed_metadata" / rel).exists(), rel
print("fetch tests passed")
srv.shutdown()
