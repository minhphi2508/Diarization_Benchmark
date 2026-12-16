"""Create an allowlisted analysis bundle and local tables from committed checkpoints."""
import csv
import io
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from common import canonical, load, require
from metrics import summarize
from models import SPECS
from worker import overlap_summary, read_checked

HISTORICAL = {"device": "GeForce GTX 1660", "der_pct": 18.095012702963746,
              "jer_pct": 23.14285434846204, "source": "Phase 3 Community-1 final test"}
CANDIDATES = tuple(SPECS)
RESOURCES = ("warm_wall_s", "rtf", "cuda_allocated_peak_bytes", "cuda_reserved_peak_bytes",
             "sampled_device_peak_bytes", "sampled_device_util_mean_pct", "sampled_device_util_peak_pct",
             "sampled_rss_peak_bytes", "process_lifetime_rss_highwater_bytes", "scoring_s")
QUALITY = ("der_pct", "jer_pct", "miss_s", "false_alarm_s", "confusion_s", "reference_speaker_s",
           "reference_overlap_s", "scored_s", "ref_count", "hyp_count")
OVERLAP = ("reference_s", "predicted_s", "matched_s", "precision_pct", "recall_pct", "f1_pct")


def csv_bytes(fields, rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def rttm(meeting, turns):
    return "".join(f"SPEAKER {meeting} 1 {start:.8f} {end-start:.8f} <NA> <NA> {label} <NA> <NA>\n"
                   for start, end, label in turns).encode()


def aggregate(records):
    masses = [record["quality"] for record in records]
    counts = [value["absolute_speaker_count_error"] for value in masses]
    audio = sum(record["audio_s"] for record in records)
    elapsed = sum(record["resources"]["warm_wall_s"] for record in records)
    result = {"primary": summarize([value["primary"] for value in masses]),
              "no_reference_overlap": summarize([value["no_reference_overlap"] for value in masses]),
              "meetings": len(records), "audio_s": audio, "timed_s": elapsed, "rtf": elapsed / audio,
              "hyp_count": sum(value["primary"]["hyp_count"] for value in masses),
              "speaker_count_mae": sum(counts) / len(counts),
              "speaker_count_exact_pct": 100 * counts.count(0) / len(counts)}
    result["overlap_detection"] = overlap_summary(*(sum(value["overlap_detection"][key] for value in masses)
                                                      for key in OVERLAP[:3]))
    for key in RESOURCES[2:]:
        result[key] = max((r["resources"][key] for r in records if r["resources"].get(key) is not None), default=None)
    return result


def add_prediction(files, name, record):
    meeting = record["meeting"]
    base = f"predictions/{name}/{record['split']}/{meeting}"
    for kind in ("regular", "exclusive"):
        turns = record[kind]
        if turns is not None:
            output = {"meeting": meeting, "segments": turns}
            if kind == "regular" and "backend_regular" in record:
                output["backend_segments"] = record["backend_regular"]
            files[f"{base}.{kind}.json"] = canonical(output)
            files[f"{base}.{kind}.rttm"] = rttm(meeting, turns)


def build_files(run, status):
    files, meetings, comparisons = {}, [], []
    frozen = run / "frozen-private.json"
    rows = load(frozen)["rows"] if frozen.exists() else []
    for row in rows:
        meeting = row["id"]
        files[f"references/{meeting}.json"] = canonical({
            "meeting": meeting, "split": row["split"], "segments": row["reference"], "uem": row["uem"],
            "annotation_source": row["sources"][0], "audio_sha256": row["audio"]["sha256"],
        })
    summary = {"state": status["state"], "protocol": "Phase 3 AMI SDM lexical reference; full WAV UEM; zero collar",
               "test_interpretation": "Supplementary comparison on previously observed Phase 3 test",
               "historical": HISTORICAL, "stages": status["candidates"], "results": {}}
    errors = []
    for name, stage in status["candidates"].items():
        folder = run / name
        entry = {}
        if stage["status"] in {"failed", "skipped", "pending", "running"}:
            errors.append({"candidate": name, **stage})
        for filename in ("context.json", "recipe.json", "final-lock.json", "efficiency.json"):
            path = folder / filename
            if path.is_file():
                files[f"provenance/{name}/{filename}"] = path.read_bytes()
        for path in sorted((folder / "sessions").glob("*.json")):
            files[f"provenance/{name}/sessions/{path.name}"] = path.read_bytes()
        for split in ("dev", "test"):
            records = []
            expected = [row["id"] for row in rows if row["split"] == split]
            for meeting in expected:
                path = folder / split / f"{meeting}.json"
                if not path.exists():
                    continue
                try:
                    record = read_checked(path)
                except (ValueError, KeyError, OSError):
                    errors.append({"candidate": name, "status": "failed", "stage": split,
                                   "detail": f"Unreadable checkpoint for {meeting}"})
                    continue
                records.append(record)
                add_prediction(files, name, record)
                q = record["quality"]
                meetings.append({"candidate": name, "split": split, "meeting": meeting,
                                 "audio_s": record["audio_s"], **q["primary"], **record["resources"],
                                 "absolute_speaker_count_error": q["absolute_speaker_count_error"],
                                 **{f"overlap_{k}": q["overlap_detection"][k] for k in OVERLAP},
                                 **{f"no_overlap_{k}": q["no_reference_overlap"][k] for k in QUALITY}})
            complete = bool(expected) and len(records) == len(expected) and (
                split == "dev" or stage["status"] == "complete")
            entry[split] = {"complete": complete, "expected_meetings": len(expected), "available_meetings": len(records)}
            if complete:
                stats = aggregate(records)
                entry[split].update(stats)
                comparisons.append({"candidate": name, "split": split, **stats["primary"], **stats,
                                    "no_overlap_der_pct": stats["no_reference_overlap"]["der_pct"],
                                    "no_overlap_jer_pct": stats["no_reference_overlap"]["jer_pct"],
                                    **{f"overlap_{k}": stats["overlap_detection"][k] for k in OVERLAP}})
        summary["results"][name] = entry
    report = ["# NoteX Phase 3.1", "", f"Run state **{status['state']}**.", "",
              "AMI SDM, manual 1.6.2 lexical reference, zero collar, full WAV UEM.", "",
              "The Phase 3 test split is reused for supplementary comparison.",
              "Historical Phase 3 GTX 1660 Community-1 scored 18.10% DER and 23.14% JER.",
              "H100 timings are specific to the measured host.", "",
              "| Candidate | Status | Dev DER / JER | Test DER / JER | Test warm RTF |",
              "| --- | --- | --- | --- | --- |"]
    for name, stage in status["candidates"].items():
        entry = summary["results"][name]

        def score_text(split):
            metric = entry[split].get("primary")
            return f"{metric['der_pct']:.2f}% / {metric['jer_pct']:.2f}%" if metric else "—"

        speed = entry["test"].get("rtf")
        report.append(f"| {name} | {stage['status']} | {score_text('dev')} | {score_text('test')} | "
                      + (f"{speed:.4f} |" if speed is not None else "— |"))
    if status.get("error"):
        errors.append({"candidate": "", "status": "failed", **status["error"]})
    files["summary.md"] = ("\n".join(report) + "\n").encode()
    files["summary.json"] = canonical(summary)
    files["status.json"] = canonical(status)
    files["comparison.csv"] = csv_bytes(
        ("candidate", "split", "meetings", *QUALITY, "audio_s", "timed_s", *RESOURCES[1:],
         "speaker_count_mae", "speaker_count_exact_pct", "no_overlap_der_pct", "no_overlap_jer_pct",
         *(f"overlap_{k}" for k in OVERLAP)), comparisons)
    files["per-meeting.csv"] = csv_bytes(
        ("candidate", "split", "meeting", "audio_s", *QUALITY, *RESOURCES, "absolute_speaker_count_error",
         *(f"overlap_{k}" for k in OVERLAP),
         *(f"no_overlap_{k}" for k in QUALITY)), meetings)
    files["errors.csv"] = csv_bytes(("candidate", "status", "stage", "detail"), errors)
    for path in (run / "provenance").glob("*"):
        if path.is_file() and path.name in {"invocations.json", "run.json", *(f"{m}.uv.lock" for m in CANDIDATES)}:
            files[f"provenance/{path.name}"] = path.read_bytes()
    return files


def export(run: Path, status):
    files = build_files(run, status)
    base = run / "analysis"
    base.mkdir(exist_ok=True)
    for name, data in files.items():
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    archive = run / "NoteX-Phase31-Handoff.zip"
    with NamedTemporaryFile(dir=run, suffix=".zip", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=6) as bundle:
            for name, data in sorted(files.items()):
                bundle.writestr(name, data)
        with ZipFile(temporary) as bundle:
            require(bundle.testzip() is None and set(bundle.namelist()) == set(files), "Invalid analysis ZIP")
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Analysis bundle: {archive} ({archive.stat().st_size:,} bytes)")
