"""Prepare AMI, sync isolated uv environments, and run the H100 benchmark."""
import argparse
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from common import Problem, fingerprint, load, require, save, sequential, sha256
from export_results import export
from hardware import preflight
from models import SPECS
from prepare_ami_h100 import EXPECTED_FREEZE, prepare

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PYTHONS = {"community": "3.12.16", "nemotron": "3.12.16", "diarizen": "3.10.20", "suplime": "3.12.16"}
TOKEN = re.compile(r"(?i)(?:hf_[\w]{8,}|gh[pousr]_[\w]{8,}|github_pat_[\w]{8,}|(https?://)[^/@\s]+:[^/@\s]+@)")


class Interrupted(KeyboardInterrupt):
    pass


def interrupt(number, _frame):
    raise Interrupted(number)


def selected_gpu(requested):
    existing = os.environ.get("CUDA_VISIBLE_DEVICES")
    if existing is not None:
        choices = existing.split(",")
        require(all(choices) and choices[0] != "-1", "CUDA_VISIBLE_DEVICES hides all GPUs")
        if requested is None:
            require(len(choices) == 1, "Select one of the allocated devices with --gpu <visible index>")
            return choices[0]
        require(requested.isdecimal() and int(requested) < len(choices),
                "--gpu must be an index within CUDA_VISIBLE_DEVICES")
        return choices[int(requested)]
    return requested or "0"


def git_head():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def public_invocation(command):
    return [TOKEN.sub("[redacted]", str(arg)) for arg in command]


def execute(command, env, log, invocations):
    command = [str(x) for x in command]
    invocations["commands"].append(public_invocation(command))
    save(log.parent.parent / "provenance" / "invocations.json", invocations)
    with log.open("a", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        try:
            for line in process.stdout:
                line = TOKEN.sub("[redacted]", line)
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            return process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
        finally:
            process.stdout.close()


def paths(args):
    data = args.data
    if data is None:
        candidates = (ROOT, ROOT / "ami-restored")
        data = next((path for path in candidates if (path / "data/raw/ami").is_dir()), ROOT / ".notex-phase31/ami")
    tar = args.ami_tar
    if tar is None:
        tar = next((path for path in (Path.cwd() / "NoteX-AMI-Raw.tar", ROOT / "NoteX-AMI-Raw.tar")
                    if path.is_file()), None)
    return data.resolve(), tar.resolve() if tar else None


def configuration(args, gpu):
    locks = {name: sha256(ROOT / "envs" / name / "uv.lock") for name in SPECS}
    sources = [*HERE.glob("*.py"), *HERE.glob("*.json"), *(ROOT / "envs").glob("*/pyproject.toml"),
               ROOT / "run_phase31_h100.sh"]
    code = {path.relative_to(ROOT).as_posix(): sha256(path) for path in sources}
    return {"schema": 1, "gpu": gpu, "code": fingerprint(code), "locks": locks,
            "data_freeze": EXPECTED_FREEZE, "noncommercial_enabled": args.allow_nc_research,
            "launch_python": platform.python_version()}


def benchmark(args, gpu, identity, run, data, tar):
    status = {"state": "running", "candidates": {name: {"status": "pending"} for name in SPECS}}
    stage = "data"
    invocations = {"launcher": public_invocation(["bash", "run_phase31_h100.sh", *sys.argv[1:]]), "commands": []}
    log_dir = run / "logs"
    log_dir.mkdir(exist_ok=True)
    cache = args.cache.resolve()
    env = os.environ.copy()
    for key in tuple(env):
        if (key in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "HF_ENDPOINT", "HF_DEBUG",
                    "SUPLIME_FP16", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "TORCH_FORCE_WEIGHTS_ONLY_LOAD",
                    "UV_PROJECT_ENVIRONMENT", "UV_INDEX", "UV_DEFAULT_INDEX", "UV_EXTRA_INDEX_URL", "UV_INDEX_URL",
                    "UV_OFFLINE", "UV_NO_SYNC", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"}):
            env.pop(key)
    threads = str(gpu["cpu_threads"])
    env.update(UV_CACHE_DIR=str(cache / "uv"), HF_HUB_CACHE=str(cache / "hub"),
               HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="0", HF_HUB_VERBOSITY="error",
               HF_HUB_DISABLE_PROGRESS_BARS="1", PYANNOTE_METRICS_ENABLED="0", DO_NOT_TRACK="1",
               PYTHONNOUSERSITE="1", OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    try:
        prov = run / "provenance"
        prov.mkdir(exist_ok=True)
        save(prov / "run.json", {"identity": identity, "git_head": git_head()})
        save(prov / "invocations.json", invocations)
        for name in SPECS:
            shutil.copyfile(ROOT / "envs" / name / "uv.lock", prov / f"{name}.uv.lock")
        start = perf_counter()
        prepare(data, run, tar)
        status["data_prepare_and_verify_s"] = perf_counter() - start
        stage = "selftest"
        code = execute([sys.executable, "-m", "unittest", "discover", "-s", HERE, "-p", "test_phase31.py"],
                       env, log_dir / "selftest.log", invocations)
        require(code == 0, "CPU benchmark selftest failed")
        stage = "candidates"
        bundle = args.community_bundle.resolve() if args.community_bundle else None
        job = run / "job.json"
        save(job, {"identity": identity, "data": str(data), "bundle": str(bundle) if bundle else None})
        for name, spec in SPECS.items():
            if spec.get("noncommercial") and not args.allow_nc_research:
                status["candidates"][name] = {"status": "skipped", "stage": "license",
                                              "detail": "CC BY-NC 4.0 requires --allow-nc-research"}
                print(f"{name}: skipped (noncommercial authorization required)", flush=True)
                continue
            state = status["candidates"][name] = {"status": "running", "stage": "uv sync"}
            save(run / "status.json", status)
            lock_id = identity["locks"][name][:16]
            venv = cache / "envs" / f"{name}-{lock_id}"
            worker_env = {**env, "UV_PROJECT_ENVIRONMENT": str(venv)}
            sync_env = {k: v for k, v in worker_env.items() if k not in
                        {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"}}
            print(f"{name}: syncing frozen uv environment", flush=True)
            result = execute(["uv", "sync", "--locked", "--managed-python", "--no-dev",
                              "--project", ROOT / "envs" / name, "--python", PYTHONS[name]],
                             sync_env, log_dir / f"{name}.log", invocations)
            if result == 0:
                state["stage"] = "worker"
                failure = run / f"{name}-error.json"
                failure.unlink(missing_ok=True)
                save(run / "status.json", status)
                result = execute([venv / "bin/python", HERE / "worker.py", name, job],
                                 worker_env, log_dir / f"{name}.log", invocations)
                if result and failure.exists():
                    state["error"] = load(failure)
            if result:
                state.update(status="failed", detail=state.get("error", {}).get("detail") or f"Exit status {result}")
            else:
                state.update(status="complete", stage="test")
        failed = any(value["status"] == "failed" for value in status["candidates"].values())
        status["state"] = "failed" if failed else "complete"
        return int(failed)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        status["state"] = "interrupted"
        return 130
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        detail = str(exc) if isinstance(exc, Problem) else type(exc).__name__
        status.update(state="failed", error={"stage": stage, "detail": detail})
        print(f"Phase 3.1 stopped during {stage}: {detail}", file=sys.stderr)
        return 1
    finally:
        save(run / "status.json", status)
        export(run, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="root holding data/raw/ami and .notex-migration/ami")
    parser.add_argument("--ami-tar", type=Path, help="original NoteX-AMI-Raw.tar")
    parser.add_argument("--community-bundle", type=Path, help="local pinned Community-1 assets")
    parser.add_argument("--cache", type=Path, default=ROOT / ".notex-phase31", help="uv and HF model cache")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/phase31")
    parser.add_argument("--gpu", help="allocated visible-device index (or physical index/UUID without an existing mask)")
    parser.add_argument("--allow-nc-research", action="store_true", help="enable both noncommercial models when authorized")
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--resume", action="store_true", help="reuse matching checkpoints (default)")
    run_mode.add_argument("--new-run", action="store_true", help="preserve prior runs and create a fresh run directory")
    args = parser.parse_args()
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = selected_gpu(args.gpu)
        gpu = preflight()
        identity = configuration(args, gpu)
        key = fingerprint(identity)[:20]
        base = args.output.resolve()
        with sequential(base / f".device-{gpu['uuid']}"):
            if args.new_run:
                key += f"-{uuid4().hex[:8]}"
            elif base.is_dir():
                matches = [p for p in base.glob(f"{key}-*") if p.is_dir()]
                if matches:
                    key = max(matches, key=lambda p: p.stat().st_mtime).name
            run = base / key
            data, tar = paths(args)
            with sequential(run):
                for sig in (signal.SIGINT, signal.SIGTERM):
                    signal.signal(sig, interrupt)
                print(f"Phase 3.1 run: {run}", flush=True)
                return benchmark(args, gpu, identity, run, data, tar)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Phase 3.1 preflight/export: {TOKEN.sub('[redacted]', str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
