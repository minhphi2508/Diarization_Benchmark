"""Single-device H100 preflight and sampled resource measurements."""
import ctypes
import os
import platform
import subprocess
import threading
from uuid import UUID

from common import require


def preflight():
    require(platform.system() == "Linux" and platform.machine() == "x86_64",
            "Phase 3.1 requires Linux x86_64")
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        raise ValueError("NVIDIA libcuda.so.1 is unavailable") from None
    count, device, version = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    raw_uuid = (ctypes.c_ubyte * 16)()
    require(cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value == 1,
            "Expose exactly one allocated H100 with CUDA_VISIBLE_DEVICES or --gpu")
    require(cuda.cuDeviceGet(ctypes.byref(device), 0) == 0 and
            cuda.cuDeviceGetUuid(ctypes.byref(raw_uuid), device) == 0 and
            cuda.cuDriverGetVersion(ctypes.byref(version)) == 0,
            "Could not query the CUDA device")
    gpu_uuid = f"GPU-{UUID(bytes=bytes(raw_uuid))}"
    result = subprocess.run(
        ["nvidia-smi", "-i", gpu_uuid, "--query-gpu=name,driver_version,memory.total",
         "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=15)
    require(result.returncode == 0, "Unable to identify a full H100 in nvidia-smi; MIG slices are unsupported")
    name, driver, memory = [part.strip() for part in result.stdout.strip().split(",")]
    require("H100" in name and version.value >= 12080, "Requires NVIDIA H100 and driver support for CUDA 12.8")
    return {"gpu": name, "uuid": gpu_uuid, "driver": driver, "memory_total_bytes": int(memory) * 1024**2,
            "driver_cuda_api": version.value, "kernel": platform.release(),
            "cpu_threads": min(4, len(os.sched_getaffinity(0)))}


def rss_bytes():
    with open("/proc/self/statm", encoding="ascii") as src:
        return int(src.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


class Sampler:
    def __init__(self, gpu):
        import pynvml

        self.nvml = pynvml
        self.gpu = None
        try:
            pynvml.nvmlInit()
            self.gpu = pynvml.nvmlDeviceGetHandleByUUID(gpu["uuid"])
        except pynvml.NVMLError:
            pass

    def __enter__(self):
        self.rss, self.mem, self.util = [], [], []
        self.stop = threading.Event()
        self.sample()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        self.rss.append(rss_bytes())
        if self.gpu is None:
            return
        try:
            self.mem.append(self.nvml.nvmlDeviceGetMemoryInfo(self.gpu).used)
            self.util.append(self.nvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu)
        except self.nvml.NVMLError:
            pass

    def poll(self):
        while not self.stop.wait(0.25):
            self.sample()

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()

    def report(self):
        return {"sampled_rss_peak_bytes": max(self.rss, default=None),
                "sampled_device_peak_bytes": max(self.mem, default=None),
                "sampled_device_util_mean_pct": sum(self.util) / len(self.util) if self.util else None,
                "sampled_device_util_peak_pct": max(self.util, default=None),
                "device_util_samples": len(self.util), "poll_interval_seconds": 0.25}
