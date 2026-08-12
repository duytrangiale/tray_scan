"""Environment verification for TRAYSCAN.

Run this at the start of every phase, and any time something breaks. It
checks the specific hardware constraints this project is built around
(GTX 1050 Ti / sm_61, 4 GB VRAM) rather than just "did pip succeed".

Usage: python scripts/check_env.py
Exit code is 0 if every check passes, 1 otherwise.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_CUDA_CAPABILITY = (6, 1)
MIN_FREE_DISK_GB = 60.0

failures: list[str] = []


def check(label: str, passed: bool, detail: str = "") -> None:
    marker = "OK  " if passed else "FAIL"
    print(f"[{marker}] {label}" + (f" - {detail}" if detail else ""))
    if not passed:
        failures.append(label)


def venv_guard(module) -> bool:
    """True if `module` was imported from inside this project's .venv.

    This machine also has a ROS 2 Humble install on PYTHONPATH. If that
    leaks into this venv, a same-named package there can silently shadow
    the pinned version here. See .venv/bin/activate for the fix; this is
    the regression test for it.
    """
    venv_root = str(REPO_ROOT / ".venv")
    return str(getattr(module, "__file__", "")).startswith(venv_root)


def section(title: str) -> None:
    print(f"\n--- {title} ---")


def main() -> int:
    section("Interpreter")
    print("Python:", sys.version.split()[0])
    print("Executable:", sys.executable)
    check(
        "Running inside project .venv",
        sys.executable.startswith(str(REPO_ROOT / ".venv")),
        sys.executable,
    )

    section("PyTorch / CUDA (GTX 1050 Ti, sm_61, pinned to 2.4.1+cu121)")
    try:
        import torch

        print("torch:", torch.__version__, "| built for CUDA:", torch.version.cuda)
        check("torch imported from .venv", venv_guard(torch))
        check("torch is pinned to 2.4.1", torch.__version__.startswith("2.4.1"))

        cuda_available = torch.cuda.is_available()
        check("CUDA available", cuda_available)
        if cuda_available:
            name = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            print("device:", name, "| capability:", cap)
            check(
                f"compute capability is {EXPECTED_CUDA_CAPABILITY}",
                cap == EXPECTED_CUDA_CAPABILITY,
                f"got {cap}",
            )
            x = torch.randn(1000, 1000, device="cuda")
            result = (x @ x).sum().item()
            check("real CUDA matmul succeeds", result == result, f"sum={result:.1f}")
    except Exception as exc:  # noqa: BLE001 - report and keep checking
        check("PyTorch / CUDA block", False, repr(exc))

    section("Open3D")
    try:
        import numpy as np
        import open3d as o3d

        print("open3d:", o3d.__version__)
        check("open3d imported from .venv", venv_guard(o3d))

        rng = np.random.default_rng(0)
        pts = rng.uniform(-1.0, 1.0, size=(10_000, 3)).astype(np.float32)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        down = pcd.voxel_down_sample(voxel_size=0.1)
        check(
            "voxel_down_sample runs and reduces point count",
            0 < len(down.points) < len(pcd.points),
            f"{len(pcd.points)} -> {len(down.points)}",
        )
    except Exception as exc:  # noqa: BLE001
        check("Open3D block", False, repr(exc))

    section("OpenCV")
    try:
        import cv2

        print("opencv:", cv2.__version__)
        check("opencv imported from .venv", venv_guard(cv2))
    except Exception as exc:  # noqa: BLE001
        check("OpenCV block", False, repr(exc))

    section("ONNX Runtime")
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        print("onnxruntime:", ort.__version__, "| providers:", providers)
        check("onnxruntime imported from .venv", venv_guard(ort))
        check("CPUExecutionProvider available", "CPUExecutionProvider" in providers)
        if "CUDAExecutionProvider" not in providers:
            print(
                "    note: no CUDAExecutionProvider - this is the plain 'onnxruntime' "
                "CPU wheel from section 5. The 1050 Ti benchmark in Phase 7 needs "
                "'onnxruntime-gpu' installed separately; that's expected, not a bug."
            )
    except Exception as exc:  # noqa: BLE001
        check("ONNX Runtime block", False, repr(exc))

    section("OpenVINO")
    try:
        import openvino as ov

        core = ov.Core()
        devices = core.available_devices
        print("openvino:", ov.__version__, "| devices:", devices)
        check("openvino imported from .venv", venv_guard(ov))
        check("at least one OpenVINO device visible", len(devices) > 0, str(devices))
    except Exception as exc:  # noqa: BLE001
        check("OpenVINO block", False, repr(exc))

    section("PDAL (optional - see ADR/notes if missing)")
    try:
        import pdal

        print("pdal:", pdal.__version__)
        check("pdal imported from .venv", venv_guard(pdal))
    except ImportError:
        print(
            "    PDAL not installed - deferred, see docs/decisions/ADR-002-pdal-deferred.md. "
            "Ubuntu 22.04's apt PDAL (2.3.0) is too old for current PyPI python-pdal "
            "bindings, and the matching 2.3.x binding release fails to build against "
            "NumPy 2.x. Not required for Phase 1 (laspy covers chunked LAZ reading)."
        )

    section("Disk space")
    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    free_gb = shutil.disk_usage(data_dir).free / 1e9
    print(f"free space at {data_dir}: {free_gb:.1f} GB")
    check(f"free disk space exceeds {MIN_FREE_DISK_GB:.0f} GB", free_gb > MIN_FREE_DISK_GB)

    section("Summary")
    if failures:
        print(f"{len(failures)} check(s) failed:")
        for f in failures:
            print(" -", f)
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
