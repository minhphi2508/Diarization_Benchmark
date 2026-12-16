"""Read Migration v1.2 inputs and consented VN segment annotations."""
import math
import re
import wave
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from common import anchored, fingerprint, load, require, save, sha256
from metrics import merge_turns, score, support

ANNOTATION = "ami_public_manual_1.6.2.zip"
AMI_BASE = "https://groups.inf.ed.ac.uk/ami"
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
MAX_WAV_SECONDS = 4 * 3600


def wav_info(path):
    require(path.suffix.lower() == ".wav", "Expected .wav audio")
    with wave.open(str(path), "rb") as audio:
        rate, frames = audio.getframerate(), audio.getnframes()
        require(audio.getnchannels() == 1 and audio.getsampwidth() == 2
                and 8000 <= rate <= 48000 and 0 < frames <= rate * MAX_WAV_SECONDS,
                "Audio must be mono PCM16 WAV, 8–48 kHz, at most four hours")
        audio.setpos(frames - 1)
        require(len(audio.readframes(1)) == 2, "Truncated WAV")
    return rate, frames


def source(root, relative, memo):
    path = anchored(root, relative)
    if path not in memo:
        memo[path] = sha256(path)
    return {"path": relative, "sha256": memo[path]}


def verify_source(root, entry, memo):
    require(source(root, entry["path"], memo) == entry, "A frozen input has changed")
    return anchored(root, entry["path"])


def ami_file(root, filename, memo):
    entry = source(root, f"data/raw/ami/{filename}", memo)
    receipt = anchored(root, f".notex-migration/ami/{filename}.json")
    url = (f"{AMI_BASE}/AMICorpusAnnotations/{filename}" if filename == ANNOTATION else
           f"{AMI_BASE}/AMICorpusMirror/amicorpus/{filename.split('.')[0]}/audio/{filename}")
    require(load(receipt) == {"url": url, "sha256": entry["sha256"],
                              "size": anchored(root, entry["path"]).stat().st_size},
            "An AMI source does not match its Migration v1.2 receipt")
    return entry


def ami_words(archive, meeting, duration):
    pattern = re.compile(rf"(?:.*/)?words/{meeting}\.([A-D])\.words\.xml")
    members = {}
    for item in archive.infolist():
        match = pattern.fullmatch(item.filename)
        if match:
            speaker = match[1]
            require(speaker not in members and item.file_size <= 16_000_000,
                    "Duplicate or oversized AMI word layer")
            members[speaker] = item
    require(set(members) == set("ABCD"), "Missing AMI word layers for a required meeting")
    turns = []
    clipped = 0
    for speaker, member in sorted(members.items()):
        raw = archive.read(member)
        require(not re.search(br"<!\s*(DOCTYPE|ENTITY)", raw, re.I), "Unexpected AMI XML declaration")
        for element in ET.fromstring(raw).iter():
            if (element.tag.split("}")[-1] != "w" or element.get("punc", "").lower() in ("true", "1")
                    or not any(character.isalnum() for character in (element.text or ""))):
                continue
            start, end = element.get("starttime"), element.get("endtime")
            require((start is None) == (end is None), "Incomplete AMI word timing")
            if start is None:
                continue
            start, end = float(start), float(end)
            require(math.isfinite(start) and math.isfinite(end) and end >= start
                    and start >= -0.25 and end <= duration + 0.25, "Invalid AMI timing")
            if start < 0 or end > duration:
                clipped += 1
            start, end = max(0., start), min(duration, end)
            if start < end:
                turns.append((start, end, speaker))
    return merge_turns(turns), clipped


def require_id(value):
    require(isinstance(value, str) and SAFE_ID.fullmatch(value), "Expected a pseudonymous identifier")
    return value


def checked_span(start, end, duration):
    require(type(start) in (float, int) and type(end) in (float, int)
            and 0 <= start < min(duration, end) and end <= duration + 1e-6, "Annotation timing outside WAV")
    return float(start), min(float(end), duration)


def recording(identifier, dataset, split, audio, sources, duration, turns, uem, clipped=0):
    require(bool(uem), "Missing scoring regions")
    require(score(turns, [], uem)["reference_speaker_s"] > 0, "No reference speech inside scoring regions")
    return dict(id=identifier, dataset=dataset, split=split, audio=audio, sources=sources,
                duration=duration, reference=turns, uem=uem, ami_clipped_words=clipped)


def get_ami(root, memo):
    annotation = ami_file(root, ANNOTATION, memo)
    with ZipFile(anchored(root, annotation["path"])) as archive:
        for split, group in (("dev", "ES2003"), ("test", "ES2004")):
            for suffix in "abcd":
                identifier = group + suffix
                audio = ami_file(root, f"{identifier}.Array1-01.wav", memo)
                rate, frames = wav_info(anchored(root, audio["path"]))
                require(rate == 16000, "AMI SDM source must be 16 kHz")
                duration = frames / rate
                turns, clipped = ami_words(archive, identifier, duration)
                yield recording(identifier, "AMI-SDM", split, audio, [annotation],
                                duration, turns, [(0., duration)], clipped)


def get_vn(root, relative, memo):
    manifest = source(root, relative, memo)
    data = load(anchored(root, relative))
    require(data.get("consent_verified") is True and data.get("human_verified") is True,
            "VN needs a reviewed consent and human annotation attestation")
    groups = {}
    for item in data["recordings"]:
        identifier, group, split = require_id(item["id"]), require_id(item["speaker_group"]), item["split"]
        require(split in ("dev", "test"), "Invalid VN split")
        require(groups.setdefault(group.casefold(), split) == split, "VN group crosses splits")
        require(item.get("fully_annotated_regions") is True, "VN scoring regions must be fully annotated")
        audio = source(root, item["audio"], memo)
        rate, frames = wav_info(anchored(root, audio["path"]))
        duration = frames / rate
        annotation = source(root, item["segments"], memo)
        segments = load(anchored(root, annotation["path"]))
        require(segments.get("meeting_id", identifier) == identifier, "VN annotation identifier mismatch")
        # Store file-local labels only, even when the source contains a real name.
        labels = {}
        turns = []
        for segment in segments["segments"]:
            label = segment["speaker"]
            require(isinstance(label, str) and bool(label.strip()), "Missing VN segment speaker")
            label = labels.setdefault(label, f"S{len(labels) + 1:02}")
            turns.append((*checked_span(segment["start"], segment["end"], duration), label))
        uem = support([checked_span(x["start"], x["end"], duration) for x in item["regions"]])
        yield recording(identifier, "VN-MeetingBench", split, audio, [manifest, annotation],
                        duration, merge_turns(turns), uem)


def freeze(root, run, vn=None):
    path = run / "frozen-private.json"
    if path.exists():
        data = load(path)
        require(data["vn_manifest"] == vn, "This run is already frozen with different dataset options")
        for split in ("dev", "test"):
            frozen(root, run, split)
        print("Existing dataset freeze verified.")
        return
    memo = {}
    rows = list(get_ami(root, memo))
    if vn:
        vietnamese = list(get_vn(root, vn, memo))
        require({row["split"] for row in vietnamese} == {"dev", "test"},
                "VN requires an annotated dev set and an annotated test set")
        rows.extend(vietnamese)
    require(len({(row["dataset"], row["id"].casefold()) for row in rows}) == len(rows),
            "Duplicate recording identifier")
    require(len({row["audio"]["sha256"] for row in rows}) == len(rows),
            "Byte-identical WAVs detected in the frozen recordings")
    body = {"schema": 1, "vn_manifest": vn, "rows": rows}
    save(path, {"identity": fingerprint(body), **body})
    print(f"Frozen {len(rows)} recordings, including {len(rows) - 8} VN recordings.")


def frozen(root, run, split):
    data = load(run / "frozen-private.json")
    identity = data.pop("identity")
    require(data["schema"] == 1 and fingerprint(data) == identity, "Dataset freeze changed")
    rows = [row for row in data["rows"] if row["split"] == split]
    require(bool(rows), "Empty split")
    memo = {}
    for row in rows:
        verify_source(root, row["audio"], memo)
        for entry in row["sources"]:
            verify_source(root, entry, memo)
    return identity, rows
