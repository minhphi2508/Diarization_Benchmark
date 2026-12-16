# NoteX Phase 3.1 on NVIDIA H100

On the H100 host, use Linux x86_64 and a working NVIDIA driver that reports CUDA 12.8 support. Use an allocated full H100 with access to the public package and model registries. Make Git and Bash available. The launcher reuses `uv` from PATH or bootstraps uv 0.13.13 into a user-local directory using curl. It uses managed Python and separate frozen uv environments.

```bash
git clone --branch phase31-h100 https://github.com/minhphi2508/Diarization_Benchmark.git
cd Diarization_Benchmark && bash run_phase31_h100.sh
```

Accept access on the [Community-1 model card](https://huggingface.co/pyannote/speaker-diarization-community-1) first. Use the host's Hugging Face credential store, provide `HF_TOKEN` through your environment, or pass `--community-bundle /path/to/pinned/community-1`. Keep credentials out of shell arguments and shared logs. The launcher does not prompt in an unattended job. An allocated GPU exposed as `CUDA_VISIBLE_DEVICES` is respected. For an allocation exposing multiple GPUs, select one with `--gpu 0` (visible index).

The default run attempts Community-1 and Nemotron. Use `--allow-nc-research` only if authorized to use DiariZen and SUPlime under CC BY-NC 4.0. SUPlime also requires accepting [its gated terms](https://huggingface.co/rewayai/suplime). Verify that your intended use is covered by the model terms, including [NVIDIA OpenMDW 1.1](https://huggingface.co/nvidia/Nemotron-3-Diarization).

## AMI and resume

Use `--data /path/to/dataset-root` for an existing Migration directory with `data/raw/ami/` and `.notex-migration/ami/`. The launcher also recognizes this layout at the repository root or at `ami-restored/`. The original `NoteX-AMI-Raw.tar` at the repository root or supplied using `--ami-tar` can populate a new data root. With neither, the launcher downloads the nine official AMI files, checks each pinned SHA-256, reconstructs the exact receipts and checks the full Phase 3 dataset freeze. Use `--cache` to locate model/package caches on fast persistent storage and `--output` for a persistent run directory.

Repeat the same command after interruption. The run directory is keyed by measured device, code, lockfiles and run settings. Per-meeting checkpoints also incorporate the exact assets and installed packages. A conflicting candidate context is moved into the run's `archived/` directory. Use `--new-run` to collect fresh timings and preserve previous runs. Rerunning without `--new-run` resumes the most recent compatible run.

Upload `outputs/phase31/<run-id>/NoteX-Phase31-Handoff.zip` to ChatGPT for analysis. The runner produces the ZIP automatically and checks its CRC. It also writes an expanded report, local logs and checkpoints in the run directory. A partial handoff is produced after a handled termination. A hard kill can leave an incomplete meeting, with the previous atomic checkpoints retained. The ZIP includes allowlisted metrics, provenance, derived AMI speaker intervals, predictions and errors. The benchmark does not upload files automatically. AMI data and annotations are attributed to the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) under CC BY 4.0.

## Measurement protocol

- The frozen AMI SDM Array1-01 16 kHz mono recordings, manual 1.6.2 timed lexical references, entire WAV scoring region and zero-second collar match Phase 3. Dev uses ES2003a–d and test uses ES2004a–d. The test split was already observed by NoteX, so these are supplementary results. Do not use this run as evidence of unseen generalization.
- One full recording per request and one GPU worker. Community-1 uses regular, overlap-capable outputs and internal batches of 4/4. Nemotron uses the official Transformers offline forward, which maintains its cache over sequential internal chunks. DiariZen uses the pinned official code and forked pyannote. SUPlime uses the official Base package and published WavLM autocast.
- Full dev and one designated dev-only internal batching experiment are frozen before test for each candidate. Batch trials use separate warm-up and identical PCM, dtype and scoring. The result records eligible settings, RTF, memory and mapped turn differences. Primary test uses the original batch recipe.
- DER/JER are weighted as in Phase 3, with overlap scored in the primary metrics and a separate diagnostic recalculated over non-overlap reference regions. The report includes error components, speaker counts and duration-weighted overlap detection precision, recall and F1. RTF and latency include synchronized WAV decode, inference and output processing. Model load, initial 30-second request, scoring and data preparation are reported separately. Peak allocated and reserved CUDA memory come from PyTorch. NVML utilization, device memory peaks and process RSS are sampled during each measurement. NVML numbers are device-wide and can include other workloads.
- The Phase 3 Community-1 GTX 1660 test result was 18.10% DER and 23.14% JER. H100 timing is specific to the host and workload.
- Nemotron and DiariZen document AMI exposure. SUPlime lists AMI and publishes evaluation RTTMs including these test meetings. Exact training membership for the eight meetings has not been established. See the [Nemotron model card](https://huggingface.co/nvidia/Nemotron-3-Diarization), [DiariZen model card](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2), and [SUPlime Base card](https://huggingface.co/rewayai/suplime).

Run CPU checks with `python -m unittest discover -s phase31 -p test_phase31.py`. They use synthetic turns and mock inference. Real H100 inference and the gated model downloads require an authorized H100 environment.
