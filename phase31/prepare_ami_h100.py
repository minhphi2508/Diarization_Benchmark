"""Restore or fetch only the original nine pinned AMI sources. No GPU dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import load, require, sha256, sequential
from datasets import freeze, frozen
from restore_transfer import restore_ami, AMI_BASE

HERE = Path(__file__).resolve().parent
EXPECTED_FREEZE = '19356a0283dbd0ad421fedbe7877536825eaecbbb6ef7bda849397412e289026'


def url_for(name):
    if name.endswith('.zip'):
        return f'{AMI_BASE}/AMICorpusAnnotations/{name}'
    return f'{AMI_BASE}/AMICorpusMirror/amicorpus/{name.split(".")[0]}/audio/{name}'


def ensure_data(target):
    pins = load(HERE / 'transfer-ami-pins.json')

    def verify_or_download(rel):
        digest = pins[rel]
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = url_for(dest.name)
        if not dest.exists():
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                temp = Path(tmp.name)
                try:
                    print(f'Downloading {dest.name}', flush=True)
                    with urllib.request.urlopen(url, timeout=120) as response:
                        shutil.copyfileobj(response, tmp, 1024**2)
                    tmp.close()
                    require(sha256(temp) == digest, f'Upstream hash mismatch: {dest.name}')
                    temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)
        require(sha256(dest) == digest, f'Existing source differs: {dest.name}')
        receipt_rel = f'.notex-migration/ami/{dest.name}.json'
        receipt = target / receipt_rel
        payload = (json.dumps({'url': url, 'size': dest.stat().st_size, 'sha256': digest}, indent=2) + '\n').replace('\n','\r\n').encode()
        require(hashlib.sha256(payload).hexdigest() == pins[receipt_rel], f'Receipt pin mismatch: {dest.name}')
        receipt.parent.mkdir(parents=True, exist_ok=True)
        if not receipt.exists():
            with tempfile.NamedTemporaryFile(dir=receipt.parent, delete=False) as tmp:
                temp = Path(tmp.name)
                try:
                    tmp.write(payload)
                    tmp.close()
                    temp.replace(receipt)
                finally:
                    temp.unlink(missing_ok=True)
        require(sha256(receipt) == pins[receipt_rel], f'Existing receipt differs: {dest.name}')

    sources = [rel for rel in pins if rel.startswith('data/raw/ami/')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify_or_download, sources))


def prepare(target, run, ami_tar=None):
    with sequential(target.parent / f'.{target.name}-prepare-lock'):
        pins = load(HERE / 'transfer-ami-pins.json')
        missing = [rel for rel in pins if rel.startswith('data/raw/ami/') and not (target / rel).is_file()]
        if ami_tar and missing:
            if not target.exists():
                restore_ami(ami_tar, target)
            else:
                for rel, digest in pins.items():
                    path = target / rel
                    require(not path.exists() or sha256(path) == digest, f'Existing AMI asset differs: {path.name}')
                with tempfile.TemporaryDirectory(prefix='restore-ami-', dir=target.parent) as stage:
                    restored = Path(stage) / 'ami'
                    restore_ami(ami_tar, restored)
                    for rel in pins:
                        path = target / rel
                        if not path.exists():
                            path.parent.mkdir(parents=True, exist_ok=True)
                            (restored / rel).replace(path)
        else:
            ensure_data(target)
        run.mkdir(parents=True, exist_ok=True)
        freeze(target, run)
        result = {}
        for split in ('dev', 'test'):
            identity, rows = frozen(target, run, split)
            require(identity == EXPECTED_FREEZE, f'Unexpected AMI freeze identity: {identity}')
            result[split] = rows
            print(f'{split}: {len(rows)} verified recordings; freeze={identity}')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--freeze-dir', type=Path, required=True)
    parser.add_argument('--ami-tar', type=Path)
    args = parser.parse_args()
    target = args.data.resolve()
    run = args.freeze_dir.resolve()
    prepare(target, run, args.ami_tar.resolve() if args.ami_tar else None)


if __name__ == '__main__':
    main()
