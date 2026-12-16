"""Run one candidate in its own locked Python environment."""
import argparse
import importlib.metadata as metadata
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from common import Problem, anchored, canonical, fingerprint, load, require, save
from hardware import Sampler
from metrics import merge_turns, score, summarize
from models import Adapter, SPECS, assets

SMOKE_SECONDS = 30


def read_checked(path):
    payload = load(path)
    require(payload["hash"] == fingerprint(payload["value"]), f"Corrupt record {path.name}")
    return payload["value"]


def write_checked(path, value):
    save(path, {"hash": fingerprint(value), "value": value})


def open_candidate(folder, context):
    identity = fingerprint(context)
    provenance = folder / "context.json"
    if folder.exists() and (not provenance.exists() or load(provenance) != context):
        archive = folder.parent / "archived" / f"{folder.name}-{uuid4().hex[:12]}"
        archive.parent.mkdir(exist_ok=True)
        folder.rename(archive)
    if not provenance.exists():
        save(provenance, context)
    return identity


def canonical_turns(raw, duration):
    turns = []
    for start, end, label in raw:
        start, end = float(start), float(end)
        require(math.isfinite(start) and math.isfinite(end) and start <= end and
                label and not any(c.isspace() for c in label), "Invalid backend output turn")
        start, end = max(0., start), min(end, duration)
        if start < end:
            turns.append((start, end, label))
    return merge_turns(turns)


def measure(adapter, sampler, audio, duration, limit=None):
    torch = adapter.torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with sampler:
        start = time.perf_counter()
        with torch.inference_mode():
            raw, extra = adapter.predict(audio, limit)
        turns = canonical_turns(raw, duration)
        exclusive = canonical_turns(extra, duration) if extra is not None else None
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return {"regular": turns, "exclusive": exclusive,
            "backend_regular": [(float(start), float(end), label) for start, end, label in raw],
            "resources": {**sampler.report(), "warm_wall_s": elapsed, "rtf": elapsed / duration,
                          "cuda_allocated_peak_bytes": torch.cuda.max_memory_allocated(),
                          "cuda_reserved_peak_bytes": torch.cuda.max_memory_reserved()}}


def quality(row, turns):
    primary = score(row["reference"], turns, row["uem"])
    diagnostic = score(row["reference"], turns, row["uem"], skip_overlap=True)
    return {"primary": {**primary, **summarize([primary])},
            "no_reference_overlap": {**diagnostic, **summarize([diagnostic])},
            "overlap_detection": overlap_detection(row["reference"], turns, row["uem"]),
            "absolute_speaker_count_error": abs(primary["ref_count"] - primary["hyp_count"])}


def overlap_detection(reference, prediction, uem):
    events = defaultdict(lambda: [0, 0, 0])
    for side, turns in enumerate((merge_turns(reference), merge_turns(prediction),
                                  [(start, end, "uem") for start, end in uem])):
        for start, end, _ in turns:
            events[start][side] += 1
            events[end][side] -= 1
    ref_seconds = hyp_seconds = matched = 0.
    ref = hyp = inside = 0
    points = sorted(events)
    for start, end in zip(points, points[1:]):
        r, h, u = events[start]
        ref, hyp, inside = ref + r, hyp + h, inside + u
        if inside:
            elapsed = end - start
            ref_seconds += elapsed if ref >= 2 else 0.
            hyp_seconds += elapsed if hyp >= 2 else 0.
            matched += elapsed if ref >= 2 and hyp >= 2 else 0.
    return overlap_summary(ref_seconds, hyp_seconds, matched)


def overlap_summary(ref, hyp, matched):
    return {"reference_s": ref, "predicted_s": hyp, "matched_s": matched,
            "precision_pct": 100 * matched / hyp if hyp else None,
            "recall_pct": 100 * matched / ref if ref else None,
            "f1_pct": 200 * matched / (ref + hyp) if ref + hyp else None}


def checkpoint(folder, row, identity, compute):
    path = folder / f"{row['id']}.json"
    if path.exists():
        value = read_checked(path)
        require(value["identity"] == identity and value["meeting"] == row["id"], "Checkpoint identity mismatch")
        print(f"{folder.name} {row['id']} resumed", flush=True)
        return value
    result = compute(row)
    value = {"identity": identity, "split": row["split"], "meeting": row["id"],
             "audio_s": row["duration"], "ami_clipped_words": row["ami_clipped_words"], **result}
    write_checked(path, value)
    print(f"{folder.name} {row['id']} computed", flush=True)
    return value


def run_primary(folder, identity, rows, recipe, boot, infer, sweep):
    dev_rows = [row for row in rows if row["split"] == "dev"]
    test_rows = [row for row in rows if row["split"] == "test"]
    lock_path = folder / "final-lock.json"
    sweep_path = folder / "efficiency.json"
    locked = read_checked(lock_path) if lock_path.exists() else None

    def split_results(split, subset, checkpoint_id):
        return [checkpoint(folder / split, row, checkpoint_id, infer) for row in subset]

    if not locked or not all((folder / "test" / f"{row['id']}.json").exists() for row in test_rows):
        boot()
    dev = split_results("dev", dev_rows, identity)
    if not sweep_path.exists():
        require(locked is None, "Missing dev efficiency record for a frozen candidate")
        write_checked(sweep_path, sweep(dev_rows[0]))
    expected = {"identity": identity, "recipe": recipe(), "dev": fingerprint(dev),
                "efficiency": fingerprint(read_checked(sweep_path))}
    if locked:
        require(locked == expected, "Existing final lock differs from development")
    else:
        write_checked(lock_path, expected)
    split_results("test", test_rows, fingerprint(expected))


def efficiency(folder, identity, row, adapter, sampler, audio, gpu):
    spec = adapter.spec
    if not spec["alternatives"]:
        return {"status": "unsupported", "reason": "Official offline cache is sequential per recording"}
    torch = adapter.torch
    results = []
    for batch in [spec["batch"], *spec["alternatives"]]:
        path = folder / "sweep" / f"batch-{batch}.json"
        if path.exists():
            result = read_checked(path)
            require(result["identity"] == identity, "Batch sweep checkpoint identity mismatch")
        else:
            try:
                adapter.set_batch(batch)
                torch.cuda.empty_cache()
                with torch.inference_mode():
                    adapter.predict(audio, SMOKE_SECONDS)
                measurement = measure(adapter, sampler, audio, row["duration"])
                result = {"status": "measured", "batch": batch, "identity": identity, **measurement,
                          "quality": quality(row, measurement["regular"])}
            except torch.cuda.OutOfMemoryError:
                result = {"status": "oom", "batch": batch, "identity": identity}
            except RuntimeError as exc:
                if batch == spec["batch"]:
                    raise
                result = {"status": "failed", "batch": batch, "identity": identity,
                          "error_type": type(exc).__name__}
            finally:
                torch.cuda.empty_cache()
            write_checked(path, result)
        results.append(result)
    adapter.set_batch(spec["batch"])
    return choose_batch(row, results, gpu["memory_total_bytes"])


def choose_batch(row, results, memory):
    anchor = results[0]
    eligible = []
    if anchor["status"] == "measured":
        baseline = anchor["quality"]["primary"]
        for item in results:
            if item["status"] != "measured":
                continue
            current = item["quality"]["primary"]
            delta = score(anchor["regular"], item["regular"], row["uem"])
            difference = delta["miss_s"] + delta["false_alarm_s"] + 2 * delta["confusion_s"]
            stats = item["resources"]
            peak = stats["sampled_device_peak_bytes"] or stats["cuda_reserved_peak_bytes"]
            item["comparison"] = {
                "der_delta_pp": current["der_pct"] - baseline["der_pct"],
                "jer_delta_pp": current["jer_pct"] - baseline["jer_pct"],
                "mapped_speaker_time_difference_s": difference,
                "mapped_speaker_time_difference_pct": 100 * difference / baseline["reference_speaker_s"],
                "headroom_bytes": memory - peak,
            }
            diff = item["comparison"]
            if (max(diff["der_delta_pp"], diff["jer_delta_pp"], diff["mapped_speaker_time_difference_pct"]) <= 0.1
                    and diff["headroom_bytes"] >= max(2 * 1024**3, .1 * memory)):
                eligible.append(item)
    winner = min(eligible, key=lambda entry: entry["resources"]["rtf"], default=None)
    return {"status": "measured", "meeting": row["id"], "anchor_batch": anchor["batch"],
            "selection": winner["batch"] if winner else None,
            "selection_rule": "minimum warm RTF; <=0.1 pp DER/JER degradation and <=0.1% mapped turn difference; >=10% and 2 GiB headroom",
            "results": [{k: v for k, v in item.items() if k not in {"regular", "exclusive", "backend_regular"}}
                        for item in results]}


def run(args):
    import resource

    job = load(args.job)
    name = args.candidate
    folder = args.job.parent / name
    require(not SPECS[name].get("noncommercial") or job["identity"]["noncommercial_enabled"],
            "Noncommercial research authorization is required for this candidate")
    gpu = job["identity"]["gpu"]
    prepare_start = time.perf_counter()
    model, embedding, hashes = assets(name, Path(job["bundle"]) if job["bundle"] else None)
    asset_s = time.perf_counter() - prepare_start
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    from huggingface_hub import constants
    constants.HF_HUB_OFFLINE = True
    setup_start = time.perf_counter()
    import torch

    torch.set_num_threads(gpu["cpu_threads"])
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and
            torch.cuda.get_device_capability() == (9, 0) and "sm_90" in torch.cuda.get_arch_list(),
            "PyTorch environment requires a single CUDA H100 with native sm_90 kernels")
    require(torch.cuda.get_device_properties(0).total_memory >= .97 * gpu["memory_total_bytes"],
            "PyTorch cannot access the full H100 memory; check MIG or vGPU allocation")
    probe = torch.ones((32, 32), device="cuda")
    require((probe @ probe)[0, 0].item() == 32., "CUDA kernel preflight failed")
    del probe
    context = {"job": job["identity"], "candidate": name, "spec": SPECS[name],
               "asset_hashes": hashes, "python": platform.python_version(), "torch_cuda": torch.version.cuda,
               "torch_version": torch.__version__, "tf32": False, "seed": 42,
               "packages": sorted([dist.metadata["Name"].lower(), dist.version]
                                  for dist in metadata.distributions() if dist.metadata["Name"])}
    identity = open_candidate(folder, context)
    sampler = Sampler(gpu)
    rows = load(args.job.parent / "frozen-private.json")["rows"]
    data = Path(job["data"])
    adapter = None

    def recipe():
        return load(folder / "recipe.json")

    def boot():
        nonlocal adapter
        start = time.perf_counter()
        adapter = Adapter(name, model, embedding, torch)
        torch.cuda.synchronize()
        load_s = time.perf_counter() - start
        resolved = json.loads(canonical(adapter.recipe))
        if (folder / "recipe.json").exists():
            require(recipe() == resolved, "Resolved recipe changed")
        else:
            save(folder / "recipe.json", resolved)
        dev = next(row for row in rows if row["split"] == "dev")
        duration = min(SMOKE_SECONDS, dev["duration"])
        first = measure(adapter, sampler, anchored(data, dev["audio"]["path"]), duration, duration)
        first_request = first["resources"]
        first_request["wall_s"] = first_request.pop("warm_wall_s")
        startup = {"model_load_s": load_s, "first_30s_request": first_request,
                   "asset_acquisition_and_hash_s": asset_s, "environment_setup_s": start - setup_start,
                   "cold_model_load_plus_first_request_s": load_s + first_request["wall_s"],
                   "smoke_predicted_speakers": len({turn[2] for turn in first["regular"]})}
        save(folder / "sessions" / f"{uuid4().hex}.json", startup)

    def infer(row):
        result = measure(adapter, sampler, anchored(data, row["audio"]["path"]), row["duration"])
        result["resources"]["process_lifetime_rss_highwater_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        start = time.perf_counter()
        result["quality"] = quality(row, result["regular"])
        result["resources"]["scoring_s"] = time.perf_counter() - start
        return result

    def sweep(row):
        return efficiency(folder, identity, row, adapter, sampler, anchored(data, row["audio"]["path"]), gpu)

    run_primary(folder, identity, rows, recipe, boot, infer, sweep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=SPECS)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        # No exception payloads from third-party libraries, URLs, or credentials.
        message = str(exc) if isinstance(exc, Problem) or str(exc).startswith("Hub download failed for ") else ""
        print(f"Worker {args.candidate} failed ({type(exc).__name__}). {message}", file=sys.stderr)
        if args.job.parent.is_dir():
            import traceback
            frames = [f"{Path(frame.filename).name}:{frame.lineno} ({frame.name})"
                      for frame in traceback.extract_tb(exc.__traceback__)]
            save(args.job.parent / f"{args.candidate}-error.json",
                 {"type": type(exc).__name__, "detail": message, "frames": frames})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
