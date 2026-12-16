"""Pinned assets and official inference adapters."""
import os
import sys
import wave
from io import BytesIO
from pathlib import Path

from common import load, require, sha256

HERE = Path(__file__).resolve().parent
COMMUNITY = load(HERE / "notex-model.json")
SPECS = {
    "community": {
        "repo": COMMUNITY["repository"], "revision": COMMUNITY["revision"],
        "files": list(COMMUNITY["files"]), "license": "CC BY 4.0 (gated)",
        "ami_exposure": "Exact training meeting overlap has not been established.",
        "batch": 4, "alternatives": [8, 16, 32], "precision": "float32",
    },
    "nemotron": {
        "repo": "nvidia/Nemotron-3-Diarization", "revision": "52a432672732425e4c19765b9fec9b5810e6f4ba",
        "files": ["config.json", "processor_config.json", "model.safetensors"],
        "license": "NVIDIA OpenMDW 1.1",
        "ami_exposure": "The model card lists AMI train and development for training, and AMI test for evaluation. Exact overlap with the NoteX meetings is unverified.",
        "batch": None, "alternatives": [], "precision": "float32",
    },
    "diarizen": {
        "repo": "BUT-FIT/diarizen-wavlm-large-s80-md-v2", "revision": "027b3e221b9d81dce2be794084f1dbd3ba2da403",
        "files": ["config.toml", "pytorch_model.bin", "plda/plda.npz", "plda/xvec_transform.npz"],
        "license": "CC BY-NC 4.0", "noncommercial": True,
        "ami_exposure": "AMI is documented in training. Exact meeting-level exposure is unverified.",
        "batch": 32, "alternatives": [8, 16], "precision": "float32",
        "upstream_commit": "844f5555b0a98acd0931511fc641a8c5b8ba92c7",
        "embedding": {"repo": "pyannote/wespeaker-voxceleb-resnet34-LM",
                      "revision": "837717ddb9ff5507820346191109dc79c958d614",
                      "files": ["pytorch_model.bin"]},
    },
    "suplime": {
        "repo": "rewayai/suplime", "revision": "d2e7f59b31c41db32aa29a02d2a3bfdf33403f63",
        "files": ["config.yaml", "embedding/pytorch_model.bin", "segmentation/pytorch_model.bin"],
        "license": "CC BY-NC 4.0 (gated)", "noncommercial": True,
        "ami_exposure": "AMI is listed by the model card, including evaluation RTTMs for ES2004a-d.",
        "batch": 32, "alternatives": [8, 16], "precision": "float16 WavLM autocast, float32 elsewhere",
    },
}


def snapshot(spec, gated=False):
    from huggingface_hub import get_token, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = dict(repo_id=spec["repo"], revision=spec["revision"], allow_patterns=spec["files"],
                   token=(get_token() or False) if gated else False)
    try:
        folder = Path(snapshot_download(**options, local_files_only=True))
        if not all((folder / f).is_file() for f in spec["files"]):
            raise FileNotFoundError
    except (FileNotFoundError, LocalEntryNotFoundError):
        try:
            folder = Path(snapshot_download(**options))
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            detail = "Check Hub access, accepted model terms, HF credentials and network."
            raise RuntimeError(f"Hub download failed for {spec['repo']} ({type(exc).__name__}, HTTP {code}). {detail}") from None
    return folder


def assets(name, bundle):
    spec = SPECS[name]
    model = bundle if name == "community" and bundle else snapshot(spec, name in {"community", "suplime"})
    hashes = {f: sha256(model / f) for f in spec["files"]}
    if name == "community":
        require(hashes == COMMUNITY["files"], "Community-1 assets differ from the Phase 3 inventory")
    if name == "diarizen":
        aux = spec["embedding"]
        embedding = snapshot(aux) / aux["files"][0]
        return model, embedding, {"model": hashes, "embedding": sha256(embedding)}
    return model, None, {"model": hashes}


def read_pcm(path, limit=None):
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        require((rate, wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2), "Expected mono PCM16 at 16 kHz")
        frames = wav.getnframes() if limit is None else min(wav.getnframes(), round(rate * limit))
        pcm = bytearray(wav.readframes(frames))
    require(len(pcm) == frames * 2 and sys.byteorder == "little", "Invalid PCM16 samples")
    return pcm


def ann_to_turns(annotation):
    return [(turn.start, turn.end, str(label)) for turn, _, label in annotation.itertracks(yield_label=True)]


class Adapter:
    def __init__(self, name, model_path, embedding_path, torch, *, device="cuda:0"):
        self.name = name
        self.torch = torch
        self.device = torch.device(device)
        self.spec = SPECS[name]
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.recipe = {"recordings_per_call": 1, "internal_batch": self.spec["batch"],
                       "precision": self.spec["precision"], "oracle_speaker_count": False}
        if name == "nemotron":
            from transformers import AutoModelForAudioFrameClassification, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
            self.model = AutoModelForAudioFrameClassification.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=False, dtype=torch.float32
            ).eval().to(self.device)
            cfg = self.model.config
            self.recipe.update(mode="official Transformers offline forward with sequential internal speaker cache",
                               buffers={key: getattr(cfg, key) for key in ("chunk_length", "chunk_left_context",
                                        "chunk_right_context", "fifo_length", "speaker_cache_update_period")},
                               cache=cfg.streaming_config.to_dict(), attention=cfg._attn_implementation,
                               postprocessing=self.processor.to_dict())
        elif name == "diarizen":
            import toml
            from diarizen.pipelines.inference import DiariZenPipeline

            self.model = DiariZenPipeline(diarizen_hub=model_path, embedding_model=str(embedding_path))
            self.recipe["defaults"] = toml.load(model_path / "config.toml")
        else:
            from pyannote.audio import Pipeline
            import yaml

            if name == "suplime":
                import suplime  # Registers the official checkpoint classes.
                os.environ["SUPLIME_FP16"] = "1"
            self.model = Pipeline.from_pretrained(model_path, token=False)
            require(self.model is not None, "Pinned local pipeline could not be loaded")
            self.model.to(self.device)
            self.recipe["defaults"] = yaml.safe_load((model_path / "config.yaml").read_text(encoding="utf-8"))
        if self.spec["batch"] is not None:
            self.set_batch(self.spec["batch"])

    def set_batch(self, batch):
        require(batch in [self.spec["batch"], *self.spec["alternatives"]], "Unsupported batch")
        self.model._segmentation.batch_size = batch
        self.model.embedding_batch_size = batch
        require(self.model._segmentation.batch_size == self.model.embedding_batch_size == batch,
                "Internal batch setting was not applied")

    def predict(self, audio, limit=None):
        if self.name == "diarizen":
            if limit is None:
                source = str(audio)
            else:
                source = BytesIO()
                with wave.open(source, "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(read_pcm(audio, limit))
                source.seek(0)
            return ann_to_turns(self.model(source)), None

        pcm = read_pcm(audio, limit)
        samples = self.torch.frombuffer(pcm, dtype=self.torch.int16).float() / 32768.
        if self.name == "nemotron":
            inputs = self.processor(samples.numpy(), sampling_rate=16000).to(self.device, dtype=self.torch.float32)
            logits = self.model(**inputs).logits
            output = self.processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
            return [(s["Start"], s["End"], str(s["Speaker"])) for s in output], None

        output = self.model({"waveform": samples.unsqueeze(0), "sample_rate": 16000})
        exclusive = getattr(output, "exclusive_speaker_diarization", None)
        return (ann_to_turns(output.speaker_diarization),
                None if exclusive is None else ann_to_turns(exclusive))
