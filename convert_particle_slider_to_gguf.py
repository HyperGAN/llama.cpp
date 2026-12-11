#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert a ParticleGAN particle slider artifact (.safetensors) to a GGUF sidecar.

The artifact format is ``text-vibe-routed-v2`` (HyperGAN particle-sliders):
one shared [128, 4] particle bank plus four routed branches (q/k/v/o), each

    h     = down_b(x)                       # Linear(in, 8), no bias
    q     = router_b(h)                     # MLP 8->16->16->16->4, LeakyReLU(0.2)
    w     = softmax(q @ particles^T / sqrt(4))
    z     = w @ particles                   # [.., 4]
    delta = up_b(net_b(cat(h, z)))          # net: MLP 12->48->48->48->8
    out   = proj_out + strength * delta

The GGUF sidecar keeps the artifact's tensor names verbatim and records the
format, the target layer (parsed from the artifact's targets) and, for a
calibrated artifact (one whose text_vibe record has alpha_detail), the searched
serving alpha. The runtime then serves dose = strength * alpha_searched, so
strength 1.0 is the searched best. A legacy artifact keeps its top-level alpha
as a raw native default and the converter warns that it is uncalibrated:

    general.type                      = "particle_slider"
    particle_slider.format            = "text-vibe-routed-v2"
    particle_slider.target_layer      = 39
    particle_slider.alpha_searched    = 1.25   (calibrated artifacts only)
    particle_slider.default_strength  = 1.25
    particle_slider.targets           = "layers.39.self_attn.q_proj,..."
    particle_slider.source_model      = "qwen-4-35b-a3b"

Usage:
    python3 convert_particle_slider_to_gguf.py [--outfile kvothe.gguf] particle.safetensors
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:
    sys.path.append(str(Path(__file__).parent / "gguf-py"))
    import gguf

from safetensors import safe_open

from particle_slider_calibration import write_calibration

logger = logging.getLogger("convert_particle_slider_to_gguf")

EXPECTED_BRANCHES = 4  # q, k, v, o


def parse_target_layer(targets: list[str]) -> int:
    # "layers.39.self_attn.q_proj" -> 39
    first = str(targets[0])
    parts = first.split(".")
    if len(parts) < 2 or parts[0] != "layers":
        raise ValueError(f"cannot parse target layer from {first!r}")
    return int(parts[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact", type=Path, help="path to particle.safetensors")
    parser.add_argument("--outfile", type=Path, default=None,
                        help="output GGUF path (default: <artifact stem>.gguf next to the artifact)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    outfile = args.outfile or args.artifact.with_suffix(".gguf")

    with safe_open(str(args.artifact), framework="np") as f:
        metadata = f.metadata() or {}
        tensors = {name: f.get_tensor(name) for name in f.keys()}

    text_vibe_raw = metadata.get("text_vibe")
    if not text_vibe_raw:
        raise ValueError("artifact has no 'text_vibe' metadata; not a routed particle slider?")
    text_vibe = json.loads(text_vibe_raw)

    fmt = text_vibe.get("format", "")
    if fmt != "text-vibe-routed-v2":
        raise ValueError(f"unsupported slider format {fmt!r} (expected 'text-vibe-routed-v2')")

    targets = text_vibe.get("targets") or []
    if len(targets) != EXPECTED_BRANCHES:
        raise ValueError(f"expected {EXPECTED_BRANCHES} branch targets, got {targets}")
    layer = parse_target_layer(targets)
    alpha = float(text_vibe.get("alpha", 1.0))
    identity = text_vibe.get("identity") or {}
    source_model = str(identity.get("model", ""))

    # validate the tensor set the runtime loader expects
    required = ["particles"]
    for b in range(EXPECTED_BRANCHES):
        required.append(f"branches.{b}.down.weight")
        required.append(f"branches.{b}.up.weight")
        for idx in (0, 2, 4, 6):
            required.append(f"branches.{b}.routed.router.{idx}.weight")
            required.append(f"branches.{b}.routed.router.{idx}.bias")
            required.append(f"branches.{b}.routed.net.{idx}.weight")
            required.append(f"branches.{b}.routed.net.{idx}.bias")
    missing = [name for name in required if name not in tensors]
    if missing:
        raise ValueError(f"artifact is missing tensors: {missing}")
    if tensors["particles"].shape != (128, 4):
        raise ValueError(f"particles must be [128, 4], got {tensors['particles'].shape}")

    writer = gguf.GGUFWriter(str(outfile), "particle_slider")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string("general.type", "particle_slider")
    writer.add_name(f"particle slider layer {layer} ({source_model or 'unknown model'})")
    writer.add_string("particle_slider.format", fmt)
    writer.add_uint32("particle_slider.target_layer", layer)
    # Legacy exports serve their top-level alpha as a raw default, as before.
    writer.add_float32("particle_slider.default_strength",
                       write_calibration(writer, text_vibe, args.artifact, legacy_default=alpha))
    writer.add_string("particle_slider.targets", ",".join(str(t) for t in targets))
    if source_model:
        writer.add_string("particle_slider.source_model", source_model)
    if text_vibe.get("particlegan"):
        writer.add_string("particle_slider.particlegan", str(text_vibe["particlegan"]))
    writer.add_string("particle_slider.source_metadata", text_vibe_raw)

    n_bytes = 0
    for name in required:
        arr = np.ascontiguousarray(tensors[name].astype(np.float32, copy=False))
        writer.add_tensor(name, arr)
        n_bytes += arr.nbytes

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    logger.info("wrote %s: %d tensors, %.2f MiB, layer %d, native strength %.3f",
                outfile, len(required), n_bytes / 1024 / 1024, layer, alpha)


if __name__ == "__main__":
    main()
