"""Kaggle GPU preflight: inspect GPU, CUDA and VRAM before QLoRA training.

Run in a Kaggle notebook cell:   !python scripts/kaggle_gpu_preflight.py
Flags:
    --require-gpu     exit 1 if no CUDA GPU is usable (use as a training gate)
    --min-vram-gb N   VRAM warning threshold (default 14; a T4 has ~15 GB usable)
    --json            print machine-readable JSON only

Uses only the standard library at import time; torch and training libraries are
probed optionally, so the script also runs (and reports "no GPU") on a local
CPU-only machine. It never downloads models or starts training.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys

GIB = 1024**3
TRAIN_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "bitsandbytes",
    "datasets",
)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _nvidia_smi() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False}
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.used,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError) as exc:
        return {"available": False, "error": str(exc)}
    gpus = []
    for line in out.splitlines():
        name, total, used, driver = [p.strip() for p in line.split(",")]
        gpus.append({"name": name, "total_mib": int(total),
                     "used_mib": int(used), "driver": driver})
    return {"available": True, "gpus": gpus}


def _torch_info() -> dict:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return {"installed": False}
    info = {
        "installed": True,
        "version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "devices": [],
    }
    if info["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            info["devices"].append({
                "index": i,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_vram_gb": round(total / GIB, 2),
                "free_vram_gb": round(free / GIB, 2),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            })
    return info


def collect(min_vram_gb: float = 14.0) -> dict:
    disk_path = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    disk = shutil.disk_usage(disk_path)
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "on_kaggle": os.path.isdir("/kaggle"),
        "disk": {"path": disk_path, "free_gb": round(disk.free / GIB, 1)},
        "nvidia_smi": _nvidia_smi(),
        "torch": _torch_info(),
        "packages": {p: _package_version(p) for p in TRAIN_PACKAGES},
        "warnings": [],
    }

    torch_info, devices = report["torch"], report["torch"].get("devices", [])
    if not torch_info["installed"]:
        report["warnings"].append("torch is not installed")
    elif not torch_info["cuda_available"]:
        report["warnings"].append(
            "CUDA not available: on Kaggle set Accelerator = GPU T4 x2 (or P100)"
        )
    for dev in devices:
        if dev["total_vram_gb"] < min_vram_gb:
            report["warnings"].append(
                f"GPU {dev['index']} has {dev['total_vram_gb']} GB VRAM "
                f"(< {min_vram_gb} GB); reduce batch size / max_seq_length"
            )
        if not dev["bf16_supported"]:
            report["warnings"].append(
                f"GPU {dev['index']} ({dev['name']}) lacks bf16: "
                "use fp16 / bnb_4bit_compute_dtype=float16"
            )
    for pkg in ("transformers", "peft", "trl", "bitsandbytes"):
        if report["packages"][pkg] is None:
            report["warnings"].append(f"{pkg} not installed (see requirements-train.txt)")

    report["gpu_ready"] = bool(devices)
    return report


def _print_human(report: dict) -> None:
    print("=== Kaggle GPU preflight ===")
    print(f"Python        : {report['python']}")
    print(f"Platform      : {report['platform']}")
    print(f"On Kaggle     : {report['on_kaggle']}")
    print(f"Free disk     : {report['disk']['free_gb']} GB ({report['disk']['path']})")
    smi = report["nvidia_smi"]
    if smi["available"]:
        for g in smi["gpus"]:
            print(f"nvidia-smi    : {g['name']} | {g['total_mib']} MiB total, "
                  f"{g['used_mib']} MiB used | driver {g['driver']}")
    else:
        print("nvidia-smi    : not available")
    t = report["torch"]
    if t["installed"]:
        print(f"torch         : {t['version']} (CUDA build {t['cuda_build']}, "
              f"available={t['cuda_available']})")
        for d in t["devices"]:
            print(f"GPU {d['index']}         : {d['name']} | CC {d['compute_capability']} | "
                  f"{d['total_vram_gb']} GB total, {d['free_vram_gb']} GB free | "
                  f"bf16={d['bf16_supported']}")
    else:
        print("torch         : not installed")
    print("Packages      : " + ", ".join(
        f"{k}={v or '-'}" for k, v in report["packages"].items()))
    for w in report["warnings"]:
        print(f"WARNING: {w}")
    print(f"GPU READY     : {report['gpu_ready']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--min-vram-gb", type=float, default=14.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = collect(args.min_vram_gb)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human(report)
    return 1 if args.require_gpu and not report["gpu_ready"] else 0


if __name__ == "__main__":
    sys.exit(main())
