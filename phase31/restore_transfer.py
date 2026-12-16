"""Restore the original AMI transfer with its pinned receipt hashes."""
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

from common import load, require, sha256

HERE = Path(__file__).resolve().parent
PIN_COMMIT = "e5fe8e8a7b2b449ab9bfeb507691d40be5787854"
AMI_BASE = "https://groups.inf.ed.ac.uk/ami"


def restore_ami(archive, target):
    pins = load(HERE / "transfer-ami-pins.json")
    expected = {name for name in pins if name.startswith("data/raw/ami/")}
    if target.exists():
        require(all(sha256(target / name) == digest for name, digest in pins.items()),
                "Existing AMI directory differs from the frozen dataset")
        print("Existing AMI data and receipts verified.")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="restore-ami-", dir=target.parent) as temporary:
        stage = Path(temporary) / "verified"
        stage.mkdir()
        with tarfile.open(archive, "r:") as tar:
            seen = set()
            for member in tar:
                if member.isdir() and member.name == "data/raw/ami":
                    continue
                require(member.isfile() and not member.issparse() and member.name in expected - seen,
                        "Unexpected or duplicate file in AMI TAR")
                output = stage / member.name
                output.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, output.open("xb") as destination:
                    shutil.copyfileobj(source, destination, 1024**2)
                require(sha256(output) == pins[member.name], "AMI audio or annotation hash differs")
                name = output.name
                if name.endswith(".zip"):
                    url = f"{AMI_BASE}/AMICorpusAnnotations/{name}"
                else:
                    meeting = name.split(".")[0]
                    url = f"{AMI_BASE}/AMICorpusMirror/amicorpus/{meeting}/audio/{name}"
                receipt = (json.dumps({"url": url, "size": output.stat().st_size,
                                       "sha256": pins[member.name]}, indent=2) + "\n").replace("\n", "\r\n")
                relative = f".notex-migration/ami/{name}.json"
                encoded = receipt.encode()
                require(hashlib.sha256(encoded).hexdigest() == pins[relative], "AMI receipt hash differs")
                receipt_path = stage / relative
                receipt_path.parent.mkdir(parents=True, exist_ok=True)
                receipt_path.write_bytes(encoded)
                seen.add(member.name)
        require(seen == expected, "AMI TAR is missing a required file")
        stage.rename(target)
    print(f"AMI data and receipts match the pins from {PIN_COMMIT[:12]}.")
