# ParticleGAN particle slider in llama.cpp (HyperGAN fork)

This branch adds runtime support for HyperGAN **ParticleGAN particle
sliders** to llama.cpp, based on upstream commit `59b7165` (the master build
that serves Qwen4-35B-A3B on HyperGAN's Framework box). It was developed
against the `kvothe` slider for Qwen4-35B-A3B and the stock
`Qwen4-35B-A3B-UD-Q4_K_M` GGUF.

A particle slider is a small trained adapter — a routed ParticleGAN
projection — that adds a delta to the outputs of one transformer layer's
attention projections, computed from the projections' *inputs*. The backbone
stays frozen; the slider is loaded from a GGUF sidecar next to the model.

## The math

The forward math replicates the production core
(`HyperGAN/particle-sliders`, `particle_sliders/routed_mixer.py` +
`reference.py::RoutedMLP`) exactly. Per branch `b` (q/k/v/o), with host
projection input `x` (not the projection output), in fp32:

```
h     = down_b(x)                            # Linear(in, 8), no bias
q     = router_b(h)                          # MLP 8->16->16->16->4, LeakyReLU(0.2)
w     = softmax(q @ particles^T / sqrt(4))   # particles: shared bank [128, 4]
z     = w @ particles                        # [.., 4]
delta = up_b(net_b(cat(h, z)))               # net: MLP 12->48->48->48->8, LeakyReLU(0.2)
out   = proj_out + strength * delta
```

Both MLPs are the core's `mlp()` shape: Linear -> LeakyReLU(0.2) three times,
then a final Linear. The `particles` bank is shared by all four branches.

For Qwen4 (`qwen4exp`), the slider targets **layer 39** — the last
full-attention layer. The q branch covers the full `[q|gate]` projection
output (8192 wide), exactly as the reference `q_proj` does; the o branch
input is the gated attention output, as in the reference.

Strength semantics are the core's hook semantics: strength multiplies the
delta; **strength 0 skips the delta entirely** (it is not built into the
graph), so output is bit-exact base. No `--particle-slider` flag at all =
stock llama.cpp, unchanged graph, unchanged behavior.

## Converting a slider artifact

Artifacts ship as `particle.safetensors` (format `text-vibe-routed-v2`).
Convert to the GGUF sidecar with the script at the repo root:

```
python3 convert_particle_slider_to_gguf.py \
    --outfile kvothe.gguf \
    /path/to/kvothe--ac85b84a/particle.safetensors
```

Tensor names are kept verbatim (`branches.0.down.weight`, `particles`, ...);
the sidecar records `particle_slider.format`, `particle_slider.target_layer`
and `particle_slider.default_strength` (the artifact's native alpha) as
metadata. The loader validates the format, the branch shapes, and that the
branch input/output dims match the target layer's q/k/v/o projections of the
loaded model.

## Serving

```
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M.gguf \
    --particle-slider kvothe.gguf \
    --particle-slider-strength 1.25
```

- `--particle-slider <file>`: GGUF sidecar to load with the model.
- `--particle-slider-strength <f>`: server-wide strength (common default
  1.25, kvothe's native strength). `0` = base-exact.

The flags are common args, so `llama-cli` and the other common-based tools
accept them too. The slider tensors are allocated on the target layer's
device buffer type, so the delta math runs where the attention runs.

### Not in this build

- **Per-request strength.** The strength is a context parameter baked into
  the graph as a scalar. Per-request strengths (as in the TokenSpeed fork)
  would need a per-row strength graph input resolved from slot sampling
  params at graph-build time.
- **Thinking-strength split.** TokenSpeed carries the two-strength design
  (response vs thinking segment, tracked from the token stream). Here it
  would need the same per-row strength input plus think-state tracking in
  the server; the graph helper itself is strength-agnostic.
- **Other layers / architectures.** The loader is generic, but the graph
  hook exists only in the `qwen4exp` builder, at the layer recorded in the
  sidecar. Sliders trained for other layers of Qwen4 work by changing the
  sidecar's target layer; other architectures need their own hook.

## Implementation map

| Piece | Location |
| --- | --- |
| Public params | `include/llama.h` (`llama_model_params.particle_slider_path`, `llama_context_params.particle_slider_strength`) |
| Slider struct | `src/llama-model.h` (`llama_particle_slider`, member of `llama_model`) |
| Sidecar loader | `src/llama-adapter.cpp` (`llama_particle_slider::load`, mirrors the LoRA loader's GGUF/buffer idiom) |
| Load hook | `src/llama.cpp` (after `load_tensors`, when a path is set) |
| Context plumbing | `src/llama-cparams.h`, `src/llama-context.cpp` |
| Graph hook | `src/models/qwen4exp.cpp` (`build_particle_slider_delta` + four call sites in `build_layer_attn`) |
| CLI/server surface | `common/arg.cpp`, `common/common.{h,cpp}` |
| Converter | `convert_particle_slider_to_gguf.py` |

## Measured results

Build verified 2026-12-04 against the seat's exact configuration (Vulkan,
Release, master `59b7165`): `llama-server` and `llama-cli` build clean and
expose `--particle-slider` / `--particle-slider-strength`. The kvothe
artifact converts to a 73-tensor, 0.76 MiB sidecar; the loader validates
the format, the branch shapes, and the projection dims against the loaded
model.

GPU verification ran 2026-12-04 on the test box (Framework, gfx1151) as
soon as a quiet window opened: patched server on a side port
(127.0.0.1:8311, 32K context, seat-identical flags otherwise, MTP draft
on), stock Qwen4 UD-Q4_K_M, kvothe sidecar. The production seat was not
touched.

- **Base-exactness - PASS.** Same prompt, temperature 0, fixed seed,
  256 tokens: patched with no flag is byte-identical to the unpatched
  seat binary, and patched @ strength 0 is byte-identical to the
  unpatched binary (256/256 tokens both).
- **Divergence - PASS.** @ 1.25 the output parts from base at
  character 68 and follows its own trajectory for the full 512-token
  probe.
- **Coherence - dose-dependent, read carefully.** @ 0.5 the full
  512-token greedy probe is clean, structured prose end to end.
  @ 1.25 (the artifact's native strength) the first ~150 tokens are
  coherent, then the generation degrades into repetition: a verbatim
  bullet-block loop in the greedy raw completion, and a token-attractor
  collapse in sampled (t=0.8) chat reasoning. Short generations
  (~230 tokens, the span the TokenSpeed matrix probed) sit inside the
  coherent head. Treat 1.25 as hot for long generations on this base;
  the integration itself is dose-clean (0 = bit-exact, 0.5 = stable,
  1.25 = unstable), which is the slider's dose-response, not a wiring
  error.
- **Speed - no measurable cost.** Decode on the 512-token probe, same
  config: stock 60.2 tok/s, @ 0.5 66.0 tok/s, @ 1.25 65.4 tok/s
  (batch 1; the differences are MTP draft-acceptance noise). The delta
  is four small fp32 branches on one layer.
- **Vision - PASS.** The server loads with `--mmproj` alongside the
  slider @ 1.25; a solid-red PNG probe answers "Red", matching the
  stock seat's answer to the same probe.

## Dose search (2026-12-04)

The Phase B results left the stability edge somewhere in (0.5, 1.0).
A bisection on the same rig (side port, 32K context, MTP on, one server
instance per strength) ran two probes per dose:

- **Raw probe:** 512-token greedy (temperature 0, seed 42)
  steam-locomotive completion. PASS = no repeated 60-char shingle in
  the back half and a coherent tail.
- **Chat thinking probe:** sheep-riddle chat completion (t=0.8,
  seed 42, 1500 max tokens). PASS = reasoning segment closes, the
  final answer is reached and correct, no loop shingle in reasoning
  or content.

| strength | raw probe | chat thinking | first divergence (raw / chat) |
|---|---|---|---|
| 0.5 | clean (Phase B) | pass | - |
| 0.625 | PASS | PASS | char 68 / 72 |
| 0.6875 | PASS | PASS | char 68 / 104 |
| 0.75 | FAIL - verbatim sentence loop in the tail | pass | char 68 / 89 |
| 1.0 | FAIL - verbatim bullet-block loop | pass on the short probe | char 68 / - |
| 1.25 | FAIL - loop | FAIL - sampled reasoning collapse (Phase B) | char 68 / - |

Decode speed at the searched doses: 60.7-70.8 tok/s, no dose cost.

**Verdict:** the edge is bracketed to **(0.6875, 0.75)**. The
recommended working dose is **0.6875** - the highest strength that
passes both probes. Every dose steers from the same point (raw
divergence at char 68, the same point as 1.0 and 1.25); what changes
with dose is only whether the trajectory stays stable. Note the chat
probe is short (~250-380 tokens); the 512-token raw probe is the
binding constraint, and 1.0 passing the short chat probe does not
make it safe for long generations.
