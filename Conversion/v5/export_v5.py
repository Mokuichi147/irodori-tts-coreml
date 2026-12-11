"""Export the official Irodori-TTS v5 Small MF checkpoint to Core ML, one component at a time.

Usage:
  python Conversion/v5/export_v5.py --checkpoint /path/to/model.safetensors \
    --source-root /path/to/Irodori-TTS --output artifacts/v5/coreml \
    [--components text_encoder,caption_encoder,...]

Components and their interfaces (batch 1, right padding is never used by the runtime):

- ``text_encoder``: input_ids (1, T) int32, mask (1, T) -> text_state (1, T, 512).
  The text backbone with the 14 scope-tag tokens, its projector and norm.
- ``caption_encoder``: input_ids (1, C) int32, mask (1, C) -> caption_state (1, C, 512).
  The caption backbone with the Style projector and norm ("Style: " + caption). Voice
  captions are not exported: the MF model was distilled without them.
- ``speaker_encoder``: ref_latent (1, F, 32), mask (1, F) -> speaker_state (1, 1 + F/4, 768),
  speaker_mask (1, 1 + F/4). F must be a multiple of the patch size 4 (the runtime pads).
- ``duration``: text_state, text_mask, speaker_state, has_speaker (1,), caption_state,
  caption_mask, and the tag layout of the text built by the runtime: silent (1, T),
  scope_matrix (1, T, T), pool_matrix (1, T, T), unit_start (1, T) -> log_frames (1,).
- ``context_kv_text`` / ``context_kv_caption`` / ``context_kv_speaker``: one state ->
  {kind}_k_{layer}, {kind}_v_{layer} (1, S, 20, 64) for the 12 diffusion blocks.
- ``dit_step``: x_t (1, F, 32), t (1,), delta_t (1,), text_mask, speaker_mask, caption_mask
  and the 72 projected keys/values -> v_pred (1, F, 32): one MeanFlow step.

The voice caption and the preceding audio (continuation) conditions are left out; with an
empty mask they do not change the attention, so the DiT step equals the official one for
requests without them.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path

COMPONENTS = (
    "text_encoder",
    "caption_encoder",
    "speaker_encoder",
    "duration",
    "context_kv_text",
    "context_kv_caption",
    "context_kv_speaker",
    "dit_step",
)

LAYERS, HEADS, HEAD_DIM = 12, 20, 64
MASK_BIAS = -30000.0


def _load(checkpoint: Path, source_root: Path):
    import torch

    sys.path.insert(0, str(source_root))
    import irodori_tts.encoders as encoders
    import irodori_tts.layers as layers

    # Core ML has no complex tensors. The encoders' complex RoPE is replaced by the
    # equivalent real rotation, checked against the original below.
    def real_freqs(dim: int, end: int, theta: float = 10000.0):
        base = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        angles = torch.outer(torch.arange(end, dtype=torch.float32), base)
        return torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)

    def real_rope(x, freqs):
        pair = x.float().reshape(*x.shape[:3], -1, 2)
        cosine = freqs[None, : x.shape[1], None, :, 0]
        sine = freqs[None, : x.shape[1], None, :, 1]
        rotated = torch.stack(
            (pair[..., 0] * cosine - pair[..., 1] * sine,
             pair[..., 0] * sine + pair[..., 1] * cosine),
            dim=-1,
        )
        return rotated.reshape_as(x).to(x.dtype)

    with torch.no_grad():
        example = torch.randn(1, 13, 12, 64)
        error = (real_rope(example, real_freqs(64, 13))
                 - layers.apply_rotary_emb(example, layers.precompute_freqs_cis(64, 13))).abs().max()
        if error > 1e-5:
            raise RuntimeError(f"RoPE rewrite changed output: {error}")
    encoders.precompute_freqs_cis = real_freqs
    encoders.apply_rotary_emb = real_rope

    from irodori_tts.checkpoint import build_model, load_checkpoint

    model = build_model(load_checkpoint(str(checkpoint))).float().eval()
    if model.cfg.flow_parameterization != "meanflow" or model.cfg.num_layers != LAYERS:
        raise ValueError("Expected the official v5 Small MF checkpoint")
    return model


def _modules(model):
    """The traced wrappers, built on the loaded model."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from irodori_tts.layers import half_rotary

    class ModernBert(nn.Module):
        """ModernBERT's forward for one unpadded or right-padded row, without the
        transformers mask helpers (Core ML cannot lower them). Sliding-window layers attend
        within ``config.sliding_window`` positions, as ``sliding_window_bidirectional_overlay``."""

        def __init__(self, wrapper):
            super().__init__()
            self.hf = wrapper.backbone
            config = self.hf.config
            self.window = float(config.sliding_window)
            self.heads = config.num_attention_heads
            self.head_dim = config.hidden_size // config.num_attention_heads
            self.types = list(config.layer_types)
            rotary = self.hf.rotary_emb
            self.inv_freq = {t: getattr(rotary, f"{t}_inv_freq").float() for t in set(self.types)}

        def forward(self, input_ids, mask):
            mask = mask.float()
            hf = self.hf
            h = hf.embeddings.norm(hf.embeddings.tok_embeddings(input_ids))
            positions = torch.cumsum(torch.ones_like(mask), 1) - 1.0
            rope = {}
            for kind, inv in self.inv_freq.items():
                freqs = positions[..., None] * inv
                angles = torch.cat((freqs, freqs), -1)
                rope[kind] = (torch.cos(angles)[:, None], torch.sin(angles)[:, None])
            padding = ((1.0 - mask) * MASK_BIAS)[:, None, None, :]
            distance = (positions[:, :, None] - positions[:, None, :]).abs()
            band = (distance > self.window).float()[:, None] * MASK_BIAS
            bias = {"full_attention": padding, "sliding_attention": padding + band}
            half = self.head_dim // 2

            def rotate(x, cos, sin):
                rotated = torch.cat((-x[..., half:], x[..., :half]), -1)
                return x * cos + rotated * sin

            for layer, kind in zip(hf.layers, self.types):
                x = layer.attn_norm(h)
                qkv = layer.attn.Wqkv(x).reshape(1, -1, 3, self.heads, self.head_dim)
                q = qkv[:, :, 0].transpose(1, 2)
                k = qkv[:, :, 1].transpose(1, 2)
                v = qkv[:, :, 2].transpose(1, 2)
                cos, sin = rope[kind]
                q, k = rotate(q, cos, sin), rotate(k, cos, sin)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[kind])
                y = y.transpose(1, 2).reshape(1, -1, self.heads * self.head_dim)
                h = h + layer.attn.Wo(y)
                h = h + layer.mlp(layer.mlp_norm(h))
            h = hf.final_norm(h)
            return h * mask[:, :, None]

    class TokenEncoder(nn.Module):
        def __init__(self, backbone, projector, norm):
            super().__init__()
            self.backbone, self.projector, self.norm = ModernBert(backbone), projector, norm
            self.reference = backbone

        def forward(self, input_ids, mask):
            valid = mask > 0.5
            state = self.projector(self.backbone, input_ids.long(), valid)
            return self.norm(state * mask[:, :, None])

    class SpeakerEncoder(nn.Module):
        def __init__(self, encoder, norm, patch):
            super().__init__()
            self.encoder, self.norm, self.patch = encoder, norm, patch

        def forward(self, ref_latent, mask):
            latent = ref_latent * mask[:, :, None]
            patches = latent.reshape(1, -1, 32 * self.patch)
            patch_mask = mask.reshape(1, -1, self.patch).amax(-1)
            x = self.encoder.in_proj(patches) / 6.0
            keep = patch_mask[:, :, None]
            x = x * keep
            # RoPE over patch indices, computed from the positions so that no table is
            # sliced by a traced length.
            positions = torch.cumsum(torch.ones_like(patch_mask), 1) - 1.0
            base = 1.0 / (10000.0 ** (torch.arange(0, self.encoder.head_dim, 2,
                                                   dtype=torch.float32) / self.encoder.head_dim))
            angles = positions[0, :, None] * base[None, :]
            cosine, sine = torch.cos(angles)[None, :, None, :], torch.sin(angles)[None, :, None, :]

            heads, half = self.encoder.blocks[0].attention.heads, self.encoder.head_dim // 2

            def rope(z):
                pair = z.reshape(1, -1, heads, half, 2)
                a, b = pair[..., 0], pair[..., 1]
                return torch.stack((a * cosine - b * sine, a * sine + b * cosine), -1).reshape_as(z)

            bias = ((1.0 - patch_mask) * MASK_BIAS)[:, None, None, :]
            for block in self.encoder.blocks:
                a = block.attention
                h = block.attention_norm(x)
                q = a.q_norm(a.wq(h).reshape(1, -1, a.heads, a.head_dim))
                k = a.k_norm(a.wk(h).reshape(1, -1, a.heads, a.head_dim))
                v = a.wv(h).reshape(1, -1, a.heads, a.head_dim)
                q, k = rope(q), rope(k)
                y = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=bias)
                y = y.transpose(1, 2).reshape(1, -1, a.dim) * torch.sigmoid(a.gate(h))
                x = x + a.wo(y)
                x = x + block.mlp(block.mlp_norm(x))
                x = x * keep
            state = self.norm(x * keep)
            denom = patch_mask.sum(1, keepdim=True).clamp_min(1.0)
            mean = (state * keep).sum(1, keepdim=True) / denom[:, :, None]
            has_any = patch_mask.amax(1, keepdim=True)
            return torch.cat((mean, state), 1), torch.cat((has_any, patch_mask), 1)

    class Duration(nn.Module):
        def __init__(self, predictor):
            super().__init__()
            self.p = predictor

        def forward(self, text_state, text_mask, speaker_state, has_speaker, caption_state,
                    caption_mask, silent, scope_matrix, pool_matrix, unit_start):
            p = self.p
            speaker_vec = torch.where(has_speaker[:, None] > 0.5, speaker_state[:, 0],
                                      p.null_speaker[None, :])
            denom = caption_mask.sum(1, keepdim=True).clamp_min(1.0)
            style_vec = (caption_state * caption_mask[:, :, None]).sum(1) / denom
            voice_vec = torch.zeros_like(style_vec)
            h = p.token_input_proj(text_state * text_mask[:, :, None])
            for block in p.token_blocks:
                h = block(h, speaker_vec, voice_vec, style_vec)
            frames = F.softplus(p.token_out_proj(p.token_out_norm(h)).squeeze(-1))
            alpha = p.scope_rate_out_proj(p.scope_rate_norm(h)).squeeze(-1)
            log_rate = torch.matmul(scope_matrix, alpha[:, :, None]).squeeze(-1)
            frames = frames * torch.exp(log_rate.clamp(-3.0, 3.0))
            frames = frames * (1.0 - silent) * text_mask
            pooled = torch.matmul(pool_matrix, h)
            unit = F.softplus(p.unit_out_proj(p.unit_out_norm(pooled)).squeeze(-1)) * unit_start
            total = frames.sum(1) + unit.sum(1)
            return torch.log1p(total.clamp_min(0.0))

    class ContextKV(nn.Module):
        def __init__(self, blocks, kind):
            super().__init__()
            self.blocks, self.kind = blocks, kind

        def forward(self, state):
            out = []
            for block in self.blocks:
                a = block.attention
                k = a.k_norm(getattr(a, "wk_" + self.kind)(state).reshape(1, -1, HEADS, HEAD_DIM))
                v = getattr(a, "wv_" + self.kind)(state).reshape(1, -1, HEADS, HEAD_DIM)
                out += [k, v]
            return tuple(out)

    class DitStep(nn.Module):
        def __init__(self, core):
            super().__init__()
            self.core = core

        def forward(self, x_t, t, delta_t, text_mask, speaker_mask, caption_mask, *kv):
            core = self.core
            cond = core._timestep_condition(t, delta_t, x_t.dtype)
            x = core.in_proj(x_t)
            ones = torch.ones_like(x_t[:, :, 0])
            positions = torch.cumsum(ones, 1) - 1.0
            allowed = torch.cat((ones, text_mask, speaker_mask, caption_mask), 1)
            bias = ((1.0 - allowed) * MASK_BIAS)[:, None, None, :]
            for index, block in enumerate(core.blocks):
                tk, tv, sk, sv, ck, cv = kv[index * 6:index * 6 + 6]
                a = block.attention
                h, gate = block.attention_adaln(x, cond)
                q = half_rotary(a.q_norm(a.wq(h).reshape(1, -1, HEADS, HEAD_DIM)), positions)
                k = half_rotary(a.k_norm(a.wk(h).reshape(1, -1, HEADS, HEAD_DIM)), positions)
                v = a.wv(h).reshape(1, -1, HEADS, HEAD_DIM)
                keys = torch.cat((k, tk, sk, ck), 1)
                values = torch.cat((v, tv, sv, cv), 1)
                y = F.scaled_dot_product_attention(
                    q.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
                    attn_mask=bias)
                y = y.transpose(1, 2).reshape(1, -1, HEADS * HEAD_DIM) * torch.sigmoid(a.gate(h))
                x = x + gate * a.wo(y)
                h, gate = block.mlp_adaln(x, cond)
                x = x + gate * block.mlp(h)
            return core.out_proj(core.out_norm(x))

    return {
        "text_encoder": lambda: TokenEncoder(model.pretrained_text_backbone, model.text_encoder,
                                             model.text_norm),
        "caption_encoder": lambda: TokenEncoder(model.pretrained_caption_backbone,
                                                model.style_encoder, model.style_norm),
        "speaker_encoder": lambda: SpeakerEncoder(model.speaker_encoder, model.speaker_norm,
                                                  model.cfg.speaker_patch_size),
        "duration": lambda: Duration(model.duration_predictor),
        "context_kv_text": lambda: ContextKV(model.blocks, "text"),
        "context_kv_caption": lambda: ContextKV(model.blocks, "style"),
        "context_kv_speaker": lambda: ContextKV(model.blocks, "speaker"),
        "dit_step": lambda: DitStep(model),
    }


def _examples(name: str, sizes: dict[str, int]):
    """Example inputs (as tuples) of a component for one set of sequence lengths."""
    import torch

    T, C, F_, S = sizes["T"], sizes["C"], sizes["F"], sizes["S"]
    g = torch.Generator().manual_seed(sum(sizes.values()))
    rand = lambda *shape: torch.randn(*shape, generator=g)
    ids = lambda n: torch.randint(5, 100000, (1, n), generator=g, dtype=torch.int32)
    if name == "text_encoder":
        return ids(T), torch.ones(1, T)
    if name == "caption_encoder":
        return ids(C), torch.ones(1, C)
    if name == "speaker_encoder":
        return rand(1, F_, 32), torch.ones(1, F_)
    if name == "duration":
        silent = torch.zeros(1, T)
        scope = torch.zeros(1, T, T)
        pool = torch.zeros(1, T, T)
        start = torch.zeros(1, T)
        if T >= 6:
            # A scope over tokens 2..3 opened at 1, and a bracket unit over 4..5.
            silent[0, 1] = 1
            scope[0, 2:4, 1] = 1
            silent[0, 4:6] = 1
            pool[0, 4, 4:6] = 0.5
            start[0, 4] = 1
        return (rand(1, T, 512), torch.ones(1, T), rand(1, S, 768), torch.ones(1),
                rand(1, C, 512), torch.ones(1, C), silent, scope, pool, start)
    if name.startswith("context_kv_"):
        kind = name.removeprefix("context_kv_")
        n, dim = {"text": (T, 512), "caption": (C, 512), "speaker": (S, 768)}[kind]
        return (rand(1, n, dim),)
    if name == "dit_step":
        kv = []
        for _ in range(LAYERS):
            for n in (T, T, S, S, C, C):
                kv.append(rand(1, n, HEADS, HEAD_DIM))
        return (rand(1, F_, 32), torch.full((1,), 0.75), torch.full((1,), 0.25),
                torch.ones(1, T), torch.ones(1, S), torch.ones(1, C), *kv)
    raise KeyError(name)


def _input_names(name: str) -> list[str]:
    if name in ("text_encoder", "caption_encoder"):
        return ["input_ids", "mask"]
    if name == "speaker_encoder":
        return ["ref_latent", "mask"]
    if name == "duration":
        return ["text_state", "text_mask", "speaker_state", "has_speaker", "caption_state",
                "caption_mask", "silent", "scope_matrix", "pool_matrix", "unit_start"]
    if name.startswith("context_kv_"):
        return [name.removeprefix("context_kv_") + "_state"]
    if name == "dit_step":
        names = ["x_t", "t", "delta_t", "text_mask", "speaker_mask", "caption_mask"]
        for layer in range(LAYERS):
            for kind in ("text", "speaker", "caption"):
                names += [f"{kind}_k_{layer}", f"{kind}_v_{layer}"]
        return names
    raise KeyError(name)


def _output_names(name: str) -> list[str]:
    if name == "text_encoder":
        return ["text_state"]
    if name == "caption_encoder":
        return ["caption_state"]
    if name == "speaker_encoder":
        return ["speaker_state", "speaker_mask"]
    if name == "duration":
        return ["log_frames"]
    if name.startswith("context_kv_"):
        kind = name.removeprefix("context_kv_")
        return [f"{kind}_{part}_{layer}" for layer in range(LAYERS) for part in ("k", "v")]
    if name == "dit_step":
        return ["v_pred"]
    raise KeyError(name)


# Sequence lengths: (minimum, maximum, default) per symbol.
LIMITS = {
    "T": (1, 1024, 16),     # text tokens, BOS included
    "C": (1, 256, 8),       # caption tokens, "Style: " and BOS included
    "F": (4, 3000, 100),    # reference latent frames (120 s), a multiple of 4
    "S": (1, 751, 26),      # speaker tokens: summary + 750 patches
    "L": (1, 1500, 100),    # generated latent frames (60 s)
}


def _trace(name: str, checkpoint: Path, source_root: Path, traced_path: Path) -> None:
    import torch

    model = _load(checkpoint, source_root)
    module = _modules(model)[name]().eval()
    base = {"T": 16, "C": 8, "F": 100, "S": 26}
    if name == "dit_step":
        base["F"] = 100  # here F is the generated length
    example = _examples(name, base)
    with torch.no_grad():
        module(*example)
        if name in ("text_encoder", "caption_encoder"):
            for n in (5, 70, 200):
                ids, m = _examples(name, {"T": n, "C": n, "F": 4, "S": 1})
                ours = module.backbone(ids.long(), m)
                theirs = module.reference(ids.long(), m > 0.5)
                error = (ours - theirs).abs().max().item()
                print(f"{name}: ModernBERT rewrite vs transformers at {n} tokens: {error:.2e}",
                      flush=True)
                if error > 1e-3:
                    raise RuntimeError("ModernBERT rewrite differs from transformers")
        traced = torch.jit.trace(module, example, check_trace=False, strict=False)
        for sizes in ({"T": 7, "C": 5, "F": 40, "S": 11}, {"T": 61, "C": 23, "F": 412, "S": 104}):
            inputs = _examples(name, sizes)
            want, got = module(*inputs), traced(*inputs)
            want = want if isinstance(want, tuple) else (want,)
            got = got if isinstance(got, tuple) else (got,)
            error = max((w - g).abs().max().item() for w, g in zip(want, got))
            if error > 1e-4:
                raise RuntimeError(f"{name}: trace differs at {sizes}: {error}")
            print(f"{name}: trace matches at {sizes} (max error {error:.2e})", flush=True)
    traced.save(str(traced_path))


def _convert(name: str, traced_path: Path, output: Path, precision: str) -> None:
    import coremltools as ct
    import numpy as np
    import torch
    from coremltools.converters.mil.mil.passes.defs.quantization import FP16ComputePrecision

    traced = torch.jit.load(str(traced_path))
    dims = {key: ct.RangeDim(lo, hi, default=default, symbol=key)
            for key, (lo, hi, default) in LIMITS.items()}
    T, C, F_, S, L = (dims[k] for k in "TCFSL")
    if name == "text_encoder":
        shapes = [(1, T), (1, T)]
    elif name == "caption_encoder":
        shapes = [(1, C), (1, C)]
    elif name == "speaker_encoder":
        shapes = [(1, F_, 32), (1, F_)]
    elif name == "duration":
        shapes = [(1, T, 512), (1, T), (1, S, 768), (1,), (1, C, 512), (1, C),
                  (1, T), (1, T, T), (1, T, T), (1, T)]
    elif name.startswith("context_kv_"):
        kind = name.removeprefix("context_kv_")
        shapes = [{"text": (1, T, 512), "caption": (1, C, 512), "speaker": (1, S, 768)}[kind]]
    else:
        shapes = [(1, L, 32), (1,), (1,), (1, T), (1, S), (1, C)]
        for _ in range(LAYERS):
            for n in (T, T, S, S, C, C):
                shapes.append((1, n, HEADS, HEAD_DIM))
    names = _input_names(name)
    inputs = [
        ct.TensorType(name=n, shape=s, dtype=np.int32 if n == "input_ids" else np.float32)
        for n, s in zip(names, shapes)
    ]
    if precision == "mixed-linear":
        compute_precision = FP16ComputePrecision(op_selector=lambda op: op.op_type == "linear")
    elif precision == "float16":
        compute_precision = ct.precision.FLOAT16
    else:
        compute_precision = ct.precision.FLOAT32
    model = ct.convert(
        traced,
        source="pytorch",
        convert_to="mlprogram",
        inputs=inputs,
        outputs=[ct.TensorType(name=n) for n in _output_names(name)],
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=compute_precision,
        compute_units=ct.ComputeUnit.ALL,
        skip_model_load=True,
    )
    model.short_description = f"Irodori-TTS v5 Small MF: {name}"
    model.save(str(output))
    print(f"{name}: saved {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--components", default=",".join(COMPONENTS))
    parser.add_argument("--dit-precision", default="mixed-linear",
                        choices=("float32", "float16", "mixed-linear"))
    parser.add_argument("--worker", choices=("trace", "convert"))
    parser.add_argument("--component")
    parser.add_argument("--traced-path", type=Path)
    parser.add_argument("--precision", default="float32")
    args = parser.parse_args()

    if args.worker == "trace":
        _trace(args.component, args.checkpoint, args.source_root, args.traced_path)
        return
    if args.worker == "convert":
        _convert(args.component, args.traced_path, args.output, args.precision)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    for name in [c.strip() for c in args.components.split(",") if c.strip()]:
        if name not in COMPONENTS:
            parser.error(f"Unknown component {name}")
        target = args.output / f"{name}.mlpackage"
        if target.exists():
            print(f"{name}: exists, skipped", flush=True)
            continue
        precision = args.dit_precision if name == "dit_step" else "float32"
        with tempfile.TemporaryDirectory(prefix="irodori-v5-") as temporary:
            traced = Path(temporary) / f"{name}.pt"
            common = [sys.executable, __file__, "--checkpoint", str(args.checkpoint),
                      "--source-root", str(args.source_root), "--component", name,
                      "--traced-path", str(traced), "--precision", precision]
            subprocess.run([*common, "--output", str(args.output), "--worker", "trace"], check=True)
            subprocess.run([*common, "--output", str(target), "--worker", "convert"], check=True)


if __name__ == "__main__":
    main()
