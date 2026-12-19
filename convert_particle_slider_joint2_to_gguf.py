#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert a joint2 particle slider artifact (.safetensors) to a GGUF sidecar.

The artifact format is ``text-vibe-joint2-r16-v1`` (HyperGAN particle-sliders
core, formulation ``particle-joint2-r16-v1``): one shared [256, 4] particle
bank, one shared mixing net (``net.net.*``, width 384), and N routed branches
(96 for Inkling-2-Mini-Base: q/k/v/o on all 24 layers). Per branch, in fp32,
with host projection input x:

    h     = down_b(x)                       # Linear(in, 16), no bias
    q     = router_b(h)                     # MLP 16->16->16->16->4, LeakyReLU(0.2)
    w     = softmax(q @ particles^T / sqrt(4))
    z     = w @ particles                   # [.., 4]
    delta = up_b(net(cat(h, z))) * (alpha / rank)   # shared net 20->384->384->384->16
    out   = proj_out + strength * delta     # geometry alpha = 8, rank = 16 -> gain 0.5

The runtime loader (llama_particle_slider::load) speaks the anima-2b-v2
sidecar layout, whose branch struct carries a per-branch net. This converter
therefore emits that layout: the shared net tensors are written into every
branch's ``routed.net.*`` slots (identical copies, so the per-branch math is
exactly the shared-net math), the artifact's per-branch ``router.*`` tensors
land in ``routed.router.*``, and the artifact's ``layers.N.self_attn.X_proj``
targets (which carry a ``.linear`` suffix in this format) are recorded in the
stripped form the loader parses. The sidecar's loader-facing format string is
``text-vibe-anima-2b-v2``; the artifact's true format is preserved in
``particle_slider.source_format`` and in the full ``source_metadata``.

The serving default strength is the artifact's fitted alpha (top-level
``alpha`` of the text_vibe metadata, from the alpha-calibration sweep),
unless --default-strength overrides it:

    general.type                      = "particle_slider"
    particle_slider.format            = "text-vibe-anima-2b-v2"
    particle_slider.source_format     = "text-vibe-joint2-r16-v1"
    particle_slider.default_strength  = 1.109375
    particle_slider.branch_count      = 96
    particle_slider.targets           = ["layers.0.self_attn.q_proj", ...]
    particle_slider.rank              = 16
    particle_slider.alpha             = 8.0
    particle_slider.particle_dim      = 4
    particle_slider.source_model      = "inkling-2-mini-base"

Usage:
    python3 convert_particle_slider_joint2_to_gguf.py [--outfile out.gguf] trained.safetensors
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

logger = logging.getLogger("convert_particle_slider_joint2")

MLP_STEPS = (0, 2, 4, 6)
PROJ_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj")


def normalize_target(t: str) -> str:
    # joint2 targets look like "layers.3.self_attn.q_proj.linear"; the loader
    # parses "layers.3.self_attn.q_proj"
    if t.endswith(".linear"):
        t = t[: -len(".linear")]
    parts = t.split(".")
    if len(parts) != 4 or parts[0] != "layers" or parts[2] != "self_attn" or parts[3] not in PROJ_SUFFIXES:
        raise ValueError(f"cannot normalize target {t!r}")
    int(parts[1])  # layer index must be numeric
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact", type=Path, help="path to trained.safetensors")
    parser.add_argument("--outfile", type=Path, default=None,
                        help="output GGUF path (default: <artifact stem>.gguf next to the artifact)")
    parser.add_argument("--default-strength", type=float, default=None,
                        help="serving default strength recorded in the sidecar "
                             "(default: the artifact's fitted alpha)")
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
    if fmt != "text-vibe-joint2-r16-v1":
        raise ValueError(f"unsupported slider format {fmt!r} (expected 'text-vibe-joint2-r16-v1')")

    geometry = text_vibe.get("geometry") or {}
    rank = int(geometry.get("rank", 16))
    geo_alpha = float(geometry.get("alpha", 8))
    particle_dim = int(geometry.get("particle_dim", 4))
    n_particles = int(geometry.get("particles", 256))
    router_width = int(geometry.get("router_width", 16))
    net_width = int(geometry.get("net_width", 384))

    fitted_alpha = float(text_vibe.get("alpha", 1.0))
    default_strength = float(args.default_strength) if args.default_strength is not None else fitted_alpha

    targets_raw = [str(t) for t in (text_vibe.get("targets") or [])]
    if not targets_raw:
        raise ValueError("artifact records no targets")
    targets = [normalize_target(t) for t in targets_raw]
    n_branches = len(targets)

    identity = text_vibe.get("identity") or {}
    source_model = str(identity.get("model", ""))

    # ---- validate the tensor set and shapes the runtime loader expects ----
    if tensors["particles"].shape != (n_particles, particle_dim):
        raise ValueError(f"particles must be [{n_particles}, {particle_dim}], "
                         f"got {tensors['particles'].shape}")

    router_w_shapes = [(router_width, rank), (router_width, router_width),
                       (router_width, router_width), (particle_dim, router_width)]
    net_w_shapes = [(net_width, rank + particle_dim), (net_width, net_width),
                    (net_width, net_width), (rank, net_width)]

    required_src = ["particles"]
    for idx in MLP_STEPS:
        required_src.append(f"net.net.{idx}.weight")
        required_src.append(f"net.net.{idx}.bias")
    for b in range(n_branches):
        required_src.append(f"branches.{b}.down.weight")
        required_src.append(f"branches.{b}.up.weight")
        for idx in MLP_STEPS:
            required_src.append(f"branches.{b}.router.{idx}.weight")
            required_src.append(f"branches.{b}.router.{idx}.bias")
    missing = [name for name in required_src if name not in tensors]
    if missing:
        raise ValueError(f"artifact is missing tensors: {missing[:8]}... ({len(missing)} total)")

    for j, idx in enumerate(MLP_STEPS):
        nw = tensors[f"net.net.{idx}.weight"]
        nb = tensors[f"net.net.{idx}.bias"]
        if nw.shape != net_w_shapes[j] or nb.shape != (net_w_shapes[j][0],):
            raise ValueError(f"shared net step {idx}: {nw.shape} / {nb.shape}")

    for b in range(n_branches):
        down = tensors[f"branches.{b}.down.weight"]
        up = tensors[f"branches.{b}.up.weight"]
        if down.shape[0] != rank or up.shape[1] != rank:
            raise ValueError(f"branch {b}: down/up rank mismatch: {down.shape} / {up.shape}")
        for j, idx in enumerate(MLP_STEPS):
            rw = tensors[f"branches.{b}.router.{idx}.weight"]
            rb = tensors[f"branches.{b}.router.{idx}.bias"]
            if rw.shape != router_w_shapes[j] or rb.shape != (router_w_shapes[j][0],):
                raise ValueError(f"branch {b} router step {idx}: {rw.shape} / {rb.shape}")

    writer = gguf.GGUFWriter(str(outfile), "particle_slider")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string("general.type", "particle_slider")
    writer.add_name(f"particle slider joint2 ({source_model or 'unknown model'})")
    writer.add_string("particle_slider.format", "text-vibe-anima-2b-v2")
    writer.add_string("particle_slider.source_format", fmt)
    writer.add_float32("particle_slider.default_strength", default_strength)
    writer.add_uint32("particle_slider.branch_count", n_branches)
    writer.add_array("particle_slider.targets", targets)
    writer.add_uint32("particle_slider.rank", rank)
    writer.add_float32("particle_slider.alpha", geo_alpha)
    writer.add_uint32("particle_slider.particle_dim", particle_dim)
    if source_model:
        writer.add_string("particle_slider.source_model", source_model)
    if text_vibe.get("particlegan"):
        writer.add_string("particle_slider.particlegan", str(text_vibe["particlegan"]))
    writer.add_string("particle_slider.source_metadata", text_vibe_raw)

    # tensor emission: (sidecar name, artifact name); the shared net is copied
    # into every branch's routed.net slots
    emit = [("particles", "particles")]
    for b in range(n_branches):
        emit.append((f"branches.{b}.down.weight", f"branches.{b}.down.weight"))
        emit.append((f"branches.{b}.up.weight", f"branches.{b}.up.weight"))
        for idx in MLP_STEPS:
            emit.append((f"branches.{b}.routed.router.{idx}.weight", f"branches.{b}.router.{idx}.weight"))
            emit.append((f"branches.{b}.routed.router.{idx}.bias", f"branches.{b}.router.{idx}.bias"))
            emit.append((f"branches.{b}.routed.net.{idx}.weight", f"net.net.{idx}.weight"))
            emit.append((f"branches.{b}.routed.net.{idx}.bias", f"net.net.{idx}.bias"))

    n_bytes = 0
    for out_name, src_name in emit:
        arr = np.ascontiguousarray(tensors[src_name].astype(np.float32, copy=False))
        writer.add_tensor(out_name, arr)
        n_bytes += arr.nbytes

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    logger.info("wrote %s: %d tensors, %.2f MiB, %d branches, rank %d, geometry alpha %.1f, "
                "default strength %.6f",
                outfile, len(emit), n_bytes / 1024 / 1024, n_branches, rank, geo_alpha,
                default_strength)


if __name__ == "__main__":
    main()
