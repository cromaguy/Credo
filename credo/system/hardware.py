"""Unified Hardware Telemetry & Adaptive Model Recommendation Engine for Credo.

Provides cross-platform hardware detection (CPU, RAM, GPU/VRAM) and resolves
optimal model tiers, devices, and compute types across local AI pipelines
(faster-whisper, Ollama, Hugging Face Transformers, Computer Vision forensics).
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

logger = logging.getLogger("credo.system.hardware")


def get_system_memory() -> Dict[str, float]:
    """Returns system memory metrics (total, available, used in GB, and usage percentage)."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {
            "total_gb": round(vm.total / (1024**3), 2),
            "available_gb": round(vm.available / (1024**3), 2),
            "used_gb": round((vm.total - vm.available) / (1024**3), 2),
            "percent": float(vm.percent),
        }
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total = stat.ullTotalPhys / (1024**3)
                avail = stat.ullAvailPhys / (1024**3)
                return {
                    "total_gb": round(total, 2),
                    "available_gb": round(avail, 2),
                    "used_gb": round(total - avail, 2),
                    "percent": float(stat.dwMemoryLoad),
                }
        except Exception as e:
            logger.debug(f"Windows memory detection via ctypes failed: {e}")

    if os.path.exists("/proc/meminfo"):
        try:
            meminfo: Dict[str, float] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        key = parts[0].strip()
                        val = parts[1].strip().split()[0]
                        meminfo[key] = float(val)  # in kB
            total = meminfo.get("MemTotal", 0) / (1024**2)
            avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0)) / (1024**2)
            if total > 0:
                return {
                    "total_gb": round(total, 2),
                    "available_gb": round(avail, 2),
                    "used_gb": round(total - avail, 2),
                    "percent": round((total - avail) / total * 100, 1),
                }
        except Exception:
            pass

    return {"total_gb": 8.0, "available_gb": 4.0, "used_gb": 4.0, "percent": 50.0}


def get_cpu_info() -> Dict[str, Any]:
    """Returns CPU logical core count, physical cores, and processor architecture."""
    logical = os.cpu_count() or 4
    physical = logical
    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or logical
    except Exception:
        pass

    return {
        "cores": physical,
        "threads": logical,
        "arch": platform.machine(),
        "processor": platform.processor() or "Unknown CPU",
    }


def get_gpu_info() -> Dict[str, Any]:
    """Detects GPUs across NVIDIA CUDA, Apple Silicon Metal (MPS), and DirectML."""
    ct2_devices = 0
    try:
        import ctranslate2

        ct2_devices = ctranslate2.get_cuda_device_count()
    except Exception:
        pass

    torch_cuda = False
    gpus: List[Dict[str, Any]] = []

    try:
        import torch

        if torch.cuda.is_available():
            torch_cuda = True
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                total_gb = props.total_memory / (1024**3)
                free_gb = total_gb
                try:
                    free_mem, _ = torch.cuda.mem_get_info(i)
                    free_gb = free_mem / (1024**3)
                except Exception:
                    pass
                gpus.append({
                    "index": i,
                    "name": props.name,
                    "total_vram_gb": round(total_gb, 2),
                    "free_vram_gb": round(free_gb, 2),
                    "backend": "cuda",
                })
    except Exception:
        pass

    if not gpus and shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            )
            for idx, line in enumerate(out.strip().splitlines()):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    name = parts[0]
                    total_mb = float(parts[1])
                    free_mb = float(parts[2])
                    gpus.append({
                        "index": idx,
                        "name": name,
                        "total_vram_gb": round(total_mb / 1024, 2),
                        "free_vram_gb": round(free_mb / 1024, 2),
                        "backend": "nvidia-smi",
                    })
        except Exception:
            pass

    is_mps = False
    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            is_mps = True
    except Exception:
        pass

    has_gpu = len(gpus) > 0 or is_mps
    gpu_type = "cuda" if gpus else ("mps" if is_mps else "none")

    return {
        "has_gpu": has_gpu,
        "type": gpu_type,
        "devices": gpus,
        "ctranslate2_cuda_count": ct2_devices,
        "torch_cuda_available": torch_cuda,
        "mps_available": is_mps,
    }


def get_hardware_profile() -> Dict[str, Any]:
    """Computes a high-level hardware tier and diagnostic profile for the local host."""
    mem = get_system_memory()
    cpu = get_cpu_info()
    gpu = get_gpu_info()

    total_ram = mem["total_gb"]
    has_cuda = gpu["type"] == "cuda" and len(gpu["devices"]) > 0
    max_vram = max([d["total_vram_gb"] for d in gpu["devices"]], default=0.0)

    if has_cuda and max_vram >= 12.0 or total_ram >= 32.0:
        tier = "ultra"
    elif has_cuda and max_vram >= 6.0 or total_ram >= 16.0:
        tier = "high"
    elif has_cuda and max_vram >= 2.5 or total_ram >= 8.0:
        tier = "mid"
    else:
        tier = "low"

    if gpu["devices"]:
        gpu_label = f"NVIDIA {gpu['devices'][0]['name']} ({max_vram:.0f}GB VRAM)"
    elif gpu["mps_available"]:
        gpu_label = "Apple Silicon GPU"
    else:
        gpu_label = "CPU Only"

    summary = f"{cpu['threads']} Threads · {total_ram:.1f}GB RAM · {gpu_label}"

    return {
        "tier": tier,
        "summary": summary,
        "memory": mem,
        "cpu": cpu,
        "gpu": gpu,
    }


def resolve_optimal_whisper_config(
    duration_s: float = 30.0,
    requested_device: str = "auto",
    requested_model: str = "auto",
    requested_compute_type: str = "auto",
) -> Dict[str, Any]:
    """Determines the optimal device, model size, and compute type for Whisper ASR.

    Solves edge cases:
    - Automatically falls back to CPU if CUDA is requested but CTranslate2 lacks CUDA support.
    - Calibrates compute type: float16 on CUDA, int8 on CPU (preventing float16 crash on CPU).
    - Checks available RAM and CPU cores to prevent memory paging freezes on low-spec systems.
    - Scales down heavy models for long durations on CPU to prevent timeout aborts.
    """
    mem = get_system_memory()
    cpu = get_cpu_info()
    gpu = get_gpu_info()

    req_dev = (requested_device or "auto").lower().strip()
    if req_dev in ("", "auto", "default"):
        if gpu["ctranslate2_cuda_count"] > 0:
            free_vram = gpu["devices"][0]["free_vram_gb"] if gpu["devices"] else 4.0
            device = "cuda" if free_vram >= 2.0 else "cpu"
        else:
            device = "cpu"
    elif req_dev == "cuda":
        if gpu["ctranslate2_cuda_count"] > 0:
            device = "cuda"
        else:
            logger.warning(
                "CUDA was requested for Whisper ASR, but CTranslate2 has 0 CUDA devices available. Falling back to CPU."
            )
            device = "cpu"
    else:
        device = "cpu"

    req_model = (requested_model or "auto").lower().strip()
    if req_model in ("", "auto", "default"):
        if device == "cuda":
            vram_gb = gpu["devices"][0]["total_vram_gb"] if gpu["devices"] else 6.0
            if vram_gb >= 5.5:
                model_size = "turbo"
            elif vram_gb >= 2.5:
                model_size = "small"
            else:
                model_size = "base"
        else:
            cores = cpu["threads"]
            avail_ram = mem["available_gb"]
            total_ram = mem["total_gb"]

            if total_ram < 4.0 or avail_ram < 1.0 or cores <= 2:
                model_size = "base" if duration_s <= 90.0 else "tiny"
            elif duration_s > 180.0:
                model_size = "base"
            elif cores >= 8 and avail_ram >= 4.0 and duration_s <= 60.0:
                model_size = "small"
            else:
                model_size = "base"
    else:
        model_size = req_model
        if device == "cpu" and model_size in ("large", "large-v1", "large-v2", "large-v3"):
            logger.warning(
                f"Model size '{model_size}' is too heavy for CPU execution. Calibrating to 'turbo'."
            )
            model_size = "turbo"

    req_compute = (requested_compute_type or "auto").lower().strip()
    if req_compute in ("", "auto", "default"):
        if device == "cuda":
            compute_type = "float16"
        else:
            compute_type = "int8"
    else:
        compute_type = req_compute
        if device == "cpu" and "float16" in compute_type:
            logger.warning(
                f"Compute type '{compute_type}' is unsupported on CPU. Calibrating to 'int8'."
            )
            compute_type = "int8"

    return {
        "device": device,
        "model_size": model_size,
        "compute_type": compute_type,
        "hardware_tier": get_hardware_profile()["tier"],
        "reason": f"Optimized for {device.upper()} ({compute_type}) based on system resources.",
    }


def recommend_llm_for_hardware(installed_models: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Recommends an optimal model size / parameter target for local LLM inference."""
    profile = get_hardware_profile()
    tier = profile["tier"]
    gpu = profile["gpu"]
    has_gpu = gpu["has_gpu"]
    max_vram = max([d["total_vram_gb"] for d in gpu["devices"]], default=0.0)

    if has_gpu and max_vram >= 12.0:
        recommended_family = "8B-14B"
        recommended_names = ["llama3.1:8b", "qwen2.5:7b", "mistral:7b", "qwen2.5:14b"]
        note = "Your system has ample VRAM for full-size 8B–14B instruction models."
    elif has_gpu and max_vram >= 6.0 or profile["memory"]["total_gb"] >= 16.0:
        recommended_family = "3B-7B"
        recommended_names = ["qwen2.5:3b", "phi3.5:latest", "llama3.2:3b", "gemma2:2b"]
        note = "Fast, responsive local reasoning within optimal memory bandwidth."
    else:
        recommended_family = "1B-3B"
        recommended_names = ["qwen2.5:1.5b", "smollm:1.7b", "openbmb/MiniCPM4-0.5B"]
        note = "Lightweight on-device models to preserve system responsiveness."

    best_installed = None
    if installed_models:
        for name in installed_models:
            if "credo-forensic" in name.lower():
                best_installed = name
                break
        if not best_installed:
            if tier in ("high", "ultra"):
                best_installed = max(installed_models.items(), key=lambda x: x[1])[0]
            else:
                cpu_candidates = {k: v for k, v in installed_models.items() if 0 < v <= 8.0}
                if cpu_candidates:
                    best_installed = max(cpu_candidates.items(), key=lambda x: x[1])[0]
                else:
                    best_installed = min(installed_models.items(), key=lambda x: x[1])[0]

    return {
        "tier": tier,
        "recommended_family": recommended_family,
        "recommended_models": recommended_names,
        "best_installed": best_installed,
        "note": note,
    }
