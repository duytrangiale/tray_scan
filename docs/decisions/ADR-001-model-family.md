# ADR-001: Detection Model Family and Ultralytics Version

**Status:** Accepted, with a stated trigger to revisit in Phase 4 (L4.2)
**Date:** 2026-08-12

## Context

`torch` is pinned to `2.4.1+cu121` for the whole project, because the local
GPU (GTX 1050 Ti, compute capability sm_61 / Pascal) is not supported by
PyTorch wheels from 2.8 onward. Ultralytics ships new model architectures
frequently, and a newer architecture can require tensor ops or APIs that
only exist in a newer torch release than the one we are pinned to. The
working assumption going in (documented in the project guide, section 5)
was that YOLO26 — the newest Ultralytics detection family, released
January 2026 — would likely need a newer torch than 2.4.1, and that YOLO11
should be the default to avoid discovering that mid-training.

That assumption needed to be checked rather than taken on faith, so it was
tested directly rather than inferred from release notes.

## What was tested

Environment: `ultralytics==8.4.118`, `torch==2.4.1+cu121`, GTX 1050 Ti.

1. `yolo checks` — reports all declared dependency constraints satisfied,
   including `torch>=1.8.0`. Ultralytics did **not** attempt to pull a
   newer torch during `pip install ultralytics`.
2. Built `yolo11n.yaml` and `yolo26n.yaml` (architecture only, no
   pretrained weights) and ran a forward pass on CPU. Both succeeded.
3. Moved both models to CUDA, switched to train mode, ran a forward pass
   with a batch of 2 at 640x640, and called `.backward()` on the summed
   output tensors to exercise autograd through the full graph on the
   actual GPU.

Results:

| Model | Forward (CPU) | Forward+backward (CUDA) | Peak VRAM (batch=2, 640px) |
|---|---|---|---|
| YOLO11n | OK, 2,624,080 params | OK | 510.7 MB |
| YOLO26n | OK, 2,572,280 params | OK | 631.6 MB |

YOLO26's train-mode output is a nested dict (`one2many` / `one2one`
branches), consistent with its NMS-free dual-label-assignment design
described in the guide (section 11, L4.2) — this had to be flattened
recursively to collect tensors for the backward-pass test, which is itself
confirmation that the architecture is structurally different from YOLO11,
not just newer.

## Decision

Use **Ultralytics 8.4.118** (current at time of writing) with **YOLO11**
as the default model family for Phase 4 training, per the original plan
in the guide — it is the more thoroughly documented and widely-used option
and there is no reason to spend Phase 4's limited time on a newer,
less-proven architecture.

However: the guide's specific caution — that YOLO26 requires a newer torch
and would need training on Colab — is **outdated as stated**. On the
current Ultralytics release, YOLO26's architecture builds, runs forward,
and runs backward cleanly under torch 2.4.1+cu121 on this GPU, with VRAM
use comfortably inside the 4 GB budget. This is worth recording plainly
rather than silently deferring to the guide, per the project's working
agreement (CLAUDE.md: "If something in the guide is wrong or outdated,
say so plainly").

## Consequences

- No Colab detour is needed to *train* YOLO26 for this project, on current
  evidence. YOLO11 stays the Phase 4 default anyway, for the reasons above.
- This test only exercised the raw model graph (forward + a synthetic
  backward on summed outputs). It did **not** exercise the actual
  detection loss / task-aligned label assignment, AMP autocast, EMA, or
  ONNX/OpenVINO export — any of which could still hit a torch-version gap
  that a bare forward/backward pass would not catch. Phase 4 (L4.2) is
  where real training experiments happen; if YOLO26 is tried there and
  something in the full training or export path breaks under torch 2.4.1,
  that supersedes this ADR's finding and should be logged as a new entry
  or an amendment here, not silently worked around.
- Installing `ultralytics` pulled in `opencv-python` (GUI build) alongside
  the `opencv-python-headless` installed earlier, because Ultralytics'
  declared dependency (`opencv-python>=4.7.0`) is a different PyPI
  distribution name than `opencv-python-headless` and pip does not treat
  them as satisfying each other. Both are now installed; this is a known
  Ultralytics packaging quirk, not a version conflict, and is harmless on
  this machine (WSLg provides the GUI libraries `opencv-python` expects).
