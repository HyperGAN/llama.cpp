#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert an anima-2b-v2 particle slider artifact (.safetensors) to a GGUF sidecar.

The artifact format is ``text-vibe-anima-2b-v2`` (HyperGAN particle-sliders core,
``particle_sliders.anima_v2.Cycle28Branch``): one shared [256, 4] particle bank
plus N routed branches (100 for Qwen4-35B-A3B: q/k/v/o on the 10 full-attention
layers, in_proj_qkv/out_proj on the 30 linear-attention layers). Per branch, in
fp32, with host projection input x:

    h     = down_b(x)                       # Linear(in, 16), no bias
    q     = router_b(h)                     # MLP 16->16->16->16->4, LeakyReLU(0.2)
    w     = softmax(q @ particles^T / sqrt(4))
    z     = w @ particles                   # [.., 4]
    delta = up_b(net_b(cat(h, z))) * (alpha / rank)   # net: MLP 20->96->96->96->16
    out   = proj_out + strength * delta     # alpha = 8, rank = 16 -> gain 0.5

The GGUF sidecar keeps the artifact's tensor names verbatim and records the
format, the ordered target list (branch i binds targets[i]), the geometry and
the fit's searched serving alpha (particle_sliders.calibration). With it the
runtime serves dose = strength * alpha_searched, so strength 1.0 (and no flag)
is the searched best. ``particle_slider.alpha`` below is the adapter's internal
gain, a different quantity:

    general.type                      = "particle_slider"
    particle_slider.format            = "text-vibe-anima-2b-v2"
    particle_slider.alpha_searched    = 3.03125   (calibrated artifacts only)
    particle_slider.default_strength  = 3.03125   (= alpha_searched; legacy: --default-strength)
    particle_slider.branch_count      = 100
    particle_slider.targets           = ["layers.0.linear_attn.in_proj_qkv", ...]
    particle_slider.rank              = 16
    particle_slider.alpha             = 8.0
    particle_slider.particle_dim      = 4
    particle_slider.source_model      = "qwen-4-35b-a3b"

Usage:
    python3 convert_particle_slider_anima2b_to_gguf.py [--outfile kvothe2.gguf] slider.safetensors

Convert the published slider.safetensors, which carries the calibration. A RAW
trained.safetensors converts as an uncalibrated legacy sidecar, with a warning.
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

logger = logging.getLogger("convert_particle_slider_anima2b")

MLP_STEPS = (0, 2, 4, 6)


def branch_tensor_names(b: int) -> list[str]:
    names = [f"branches.{b}.down.weight", f"branches.{b}.up.weight"]
    for idx in MLP_STEPS:
        names.append(f"branches.{b}.routed.router.{idx}.weight")
        names.append(f"branches.{b}.routed.router.{idx}.bias")
        names.append(f"branches.{b}.routed.net.{idx}.weight")
        names.append(f"branches.{b}.routed.net.{idx}.bias")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact", type=Path, help="path to slider.safetensors (or a legacy trained.safetensors)")
    parser.add_argument("--outfile", type=Path, default=None,
                        help="output GGUF path (default: <artifact stem>.gguf next to the artifact)")
    parser.add_argument("--default-strength", type=float, default=None,
                        help="raw default strength for an UNCALIBRATED legacy artifact (default 1.0); "
                             "calibrated artifacts serve their searched alpha and refuse this flag")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    outfile = args.outfile or args.artifact.with_suffix(".gguf")

    with safe_open(str(args.artifact), framework="np") as f:
        metadata = f.metadata() or {}
        tensors = {name: f.get_tensor(name) for name in f.keys()}

    text_vibe_raw = metadata.get("text_vibe")
    if not text_vibe_raw:
        raise ValueError("artifact has no 'text_vibe' metadata; not a particle slider?")
    text_vibe = json.loads(text_vibe_raw)

    fmt = text_vibe.get("format", "")
    if fmt != "text-vibe-anima-2b-v2":
        raise ValueError(f"unsupported slider format {fmt!r} (expected 'text-vibe-anima-2b-v2')")

    geometry = text_vibe.get("geometry") or {}
    rank = int(geometry.get("rank", 16))
    alpha = float(geometry.get("alpha", 8))
    particle_dim = int(geometry.get("particle_dim", 4))
    n_particles = int(geometry.get("particles", 256))
    router_width = int(geometry.get("router_width", 16))
    branch_width = int(geometry.get("branch_width", 96))

    targets = [str(t) for t in (text_vibe.get("targets") or [])]
    if not targets:
        raise ValueError("artifact records no targets")
    n_branches = len(targets)

    identity = text_vibe.get("identity") or {}
    source_model = str(identity.get("model", ""))

    # ---- validate the tensor set and shapes the runtime loader expects ----
    if tensors["particles"].shape != (n_particles, particle_dim):
        raise ValueError(f"particles must be [{n_particles}, {particle_dim}], "
                         f"got {tensors['particles'].shape}")

    router_w_shapes = [(router_width, rank), (router_width, router_width),
                       (router_width, router_width), (particle_dim, router_width)]
    net_w_shapes = [(branch_width, rank + particle_dim), (branch_width, branch_width),
                    (branch_width, branch_width), (rank, branch_width)]

    required = ["particles"]
    for b in range(n_branches):
        required.extend(branch_tensor_names(b))
    missing = [name for name in required if name not in tensors]
    if missing:
        raise ValueError(f"artifact is missing tensors: {missing[:8]}... ({len(missing)} total)")

    for b in range(n_branches):
        down = tensors[f"branches.{b}.down.weight"]
        up = tensors[f"branches.{b}.up.weight"]
        if down.shape[0] != rank or up.shape[1] != rank:
            raise ValueError(f"branch {b}: down/up rank mismatch: {down.shape} / {up.shape}")
        for j, idx in enumerate(MLP_STEPS):
            rw = tensors[f"branches.{b}.routed.router.{idx}.weight"]
            rb = tensors[f"branches.{b}.routed.router.{idx}.bias"]
            nw = tensors[f"branches.{b}.routed.net.{idx}.weight"]
            nb = tensors[f"branches.{b}.routed.net.{idx}.bias"]
            if rw.shape != router_w_shapes[j] or rb.shape != (router_w_shapes[j][0],):
                raise ValueError(f"branch {b} router step {idx}: {rw.shape} / {rb.shape}")
            if nw.shape != net_w_shapes[j] or nb.shape != (net_w_shapes[j][0],):
                raise ValueError(f"branch {b} net step {idx}: {nw.shape} / {nb.shape}")

    if args.default_strength is not None and "alpha_detail" in text_vibe:
        raise ValueError("--default-strength applies to uncalibrated artifacts only; "
                         "a calibrated slider serves its searched alpha at strength 1.0")

    writer = gguf.GGUFWriter(str(outfile), "particle_slider")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string("general.type", "particle_slider")
    writer.add_name(f"particle slider anima-2b ({source_model or 'unknown model'})")
    writer.add_string("particle_slider.format", fmt)
    legacy_default = 1.0 if args.default_strength is None else float(args.default_strength)
    default_strength = write_calibration(writer, text_vibe, args.artifact, legacy_default=legacy_default)
    writer.add_float32("particle_slider.default_strength", default_strength)
    writer.add_uint32("particle_slider.branch_count", n_branches)
    writer.add_array("particle_slider.targets", targets)
    writer.add_uint32("particle_slider.rank", rank)
    writer.add_float32("particle_slider.alpha", alpha)
    writer.add_uint32("particle_slider.particle_dim", particle_dim)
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

    logger.info("wrote %s: %d tensors, %.2f MiB, %d branches, rank %d, alpha %.1f, default strength %.3f",
                outfile, len(required), n_bytes / 1024 / 1024, n_branches, rank, alpha,
                default_strength)


if __name__ == "__main__":
    main()
