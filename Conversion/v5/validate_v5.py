"""Compare the converted v5 Core ML components with the official runtime's tensors.

Usage:
  python Conversion/v5/validate_v5.py --coreml artifacts/v5/coreml \
    --reference artifacts/v5/reference/case1.npz --checkpoint /path/to/model.safetensors \
    --source-root /path/to/Irodori-TTS [--compute-units CPU_ONLY,ALL] [--decode]

Each component gets the official inputs of ``reference.py`` and its output is compared
with the official output (SNR in dB and max abs error). The four MeanFlow steps are then
run from the official noise with Core ML alone, and with ``--decode`` the latents are
decoded with the official codec to a WAV next to the reference.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def snr(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    reference = reference.astype(np.float64)
    candidate = candidate.astype(np.float64)
    noise = np.sum((reference - candidate) ** 2)
    signal = np.sum(reference ** 2)
    db = float("inf") if noise == 0 else 10 * np.log10(max(signal, 1e-30) / noise)
    return db, float(np.abs(reference - candidate).max())


def duration_layout(ids: np.ndarray, source_root: Path, checkpoint: Path):
    """silent, scope_matrix, pool_matrix and unit_start of one row of token ids, from the
    official layout builder (the runtime implements the same in C++)."""
    import torch

    sys.path.insert(0, str(source_root))
    from safetensors import safe_open
    from irodori_tts.duration_units import build_duration_token_layout, scope_token_pairs
    import json

    with safe_open(str(checkpoint), framework="pt", device="cpu") as source:
        codes = source.get_tensor("duration_predictor.bracket_codes")
        config = json.loads(source.metadata()["config_json"])
    pairs = scope_token_pairs(config["text_special_tokens"], config["text_vocab_size"])
    ids_t = torch.from_numpy(ids.astype(np.int64))
    mask = torch.ones_like(ids_t, dtype=torch.bool)
    layout = build_duration_token_layout(
        ids_t, mask, bracket_codes=codes,
        scope_open_ids=torch.tensor([o for o, _ in pairs]),
        scope_close_ids=torch.tensor([c for _, c in pairs]),
    )
    n = ids.shape[1]
    silent = layout.silent.float().numpy()[None]
    scope = np.zeros((1, n, n), np.float32)
    for i in range(n):
        for src in layout.scope_source[i].tolist():
            if src >= 0:
                scope[0, i, src] += 1.0
    pool = np.zeros((1, n, n), np.float32)
    start = np.zeros((1, n), np.float32)
    unit = layout.unit.numpy()
    for u in sorted(set(unit.tolist()) - {-1}):
        members = np.nonzero(unit == u)[0]
        first = members[0]
        pool[0, first, members] = 1.0 / len(members)
        start[0, first] = 1.0
    return silent, scope, pool, start


def _worker(model_path: str, units_name: str, io_path: str, steps: int) -> None:
    """Run one model in this process: inputs from ``io_path``, outputs written back to it.

    coremltools' Python bindings crash on macOS 27 when a second model is loaded or run in
    the same process, so every component runs in a process of its own. With ``steps`` the
    model is the DiT and the four MeanFlow steps run from ``x_t``."""
    import coremltools as ct

    data = dict(np.load(io_path))
    start = time.perf_counter()
    model = ct.models.MLModel(model_path, compute_units=getattr(ct.ComputeUnit, units_name))
    load_ms = (time.perf_counter() - start) * 1000
    times = []
    if steps:
        schedule = np.linspace(1.0, 0.0, steps + 1, dtype=np.float32)
        x = data.pop("x_t")
        for index in range(steps):
            start = time.perf_counter()
            out = model.predict({**data, "x_t": x, "t": schedule[index:index + 1],
                                 "delta_t": np.array([schedule[index] - schedule[index + 1]],
                                                     np.float32)})
            times.append((time.perf_counter() - start) * 1000)
            x = (x + out["v_pred"] * (schedule[index + 1] - schedule[index])).astype(np.float32)
        result = {"latent": x}
    else:
        for _ in range(3):
            start = time.perf_counter()
            result = model.predict(data)
            times.append((time.perf_counter() - start) * 1000)
    np.savez(io_path, **{k: np.array(v) for k, v in result.items()},
             _load_ms=np.array(load_ms), _ms=np.array(times))


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _worker(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coreml", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--compute-units", default="CPU_ONLY,ALL")
    parser.add_argument("--decode", action="store_true")
    parser.add_argument("--aux-cpu", action="store_true",
                        help="Run every component except the DiT on the CPU, as the runtime does")
    args = parser.parse_args()

    import subprocess
    import tempfile

    ref = dict(np.load(args.reference))
    f32 = lambda x: np.asarray(x, dtype=np.float32)

    for units_name in [u.strip() for u in args.compute_units.split(",") if u.strip()]:
        print(f"===== compute units {units_name}")

        def run(name, inputs, steps=0):
            """Outputs and the fastest of the timed predictions (the first may compile)."""
            with tempfile.TemporaryDirectory() as temporary:
                io_path = str(Path(temporary) / "io.npz")
                np.savez(io_path, **inputs)
                subprocess.run([sys.executable, __file__, "--worker",
                                str(args.coreml / f"{name}.mlpackage"),
                                "CPU_ONLY" if args.aux_cpu and name != "dit_step" else units_name,
                                io_path,
                                str(steps)], check=True, stderr=subprocess.DEVNULL)
                out = dict(np.load(io_path))
            times = out.pop("_ms")
            load_ms = float(out.pop("_load_ms"))
            print(f"    [{name}: load {load_ms:.0f} ms, predict ms {np.round(times, 1).tolist()}]")
            return out, float(times.min())

        text_ids = ref["text_ids"].astype(np.int32)
        out, ms = run("text_encoder", {"input_ids": text_ids, "mask": f32(np.ones(text_ids.shape))})
        text_state = out["text_state"]
        print(f"text_encoder   {ms:7.1f} ms  SNR {snr(ref['text_state'], text_state)[0]:6.1f} dB"
              f"  max {snr(ref['text_state'], text_state)[1]:.2e}")

        style_ids = ref["style_ids"].astype(np.int32)
        out, ms = run("caption_encoder", {"input_ids": style_ids,
                                          "mask": f32(np.ones(style_ids.shape))})
        # An empty caption is encoded and then masked out, as upstream does.
        caption_state = out["caption_state"] * ref["style_mask"].astype(np.float32)[:, :, None]
        print(f"caption_enc    {ms:7.1f} ms  SNR {snr(ref['style_state'], caption_state)[0]:6.1f} dB"
              f"  max {snr(ref['style_state'], caption_state)[1]:.2e}")

        ref_latent = ref["ref_latent"]
        frames = ref_latent.shape[1]
        padded = int(np.ceil(frames / 4) * 4)
        latent_in = np.zeros((1, padded, 32), np.float32)
        latent_in[:, :frames] = ref_latent
        mask_in = np.zeros((1, padded), np.float32)
        mask_in[:, :frames] = ref["ref_mask"].astype(np.float32)
        out, ms = run("speaker_encoder", {"ref_latent": latent_in, "mask": mask_in})
        speaker_state, speaker_mask = out["speaker_state"], out["speaker_mask"]
        print(f"speaker_enc    {ms:7.1f} ms  SNR {snr(ref['speaker_state'], speaker_state)[0]:6.1f} dB"
              f"  max {snr(ref['speaker_state'], speaker_state)[1]:.2e}"
              f"  mask equal {np.array_equal(ref['speaker_mask'].astype(np.float32), speaker_mask)}")

        silent, scope, pool, start = duration_layout(text_ids, args.source_root, args.checkpoint)
        out, ms = run("duration", {
            "text_state": f32(ref["text_state"]), "text_mask": f32(np.ones(text_ids.shape)),
            "speaker_state": f32(ref["speaker_state"]),
            "has_speaker": f32([float(ref["speaker_mask"].any())]),
            "caption_state": f32(ref["style_state"]),
            "caption_mask": f32(ref["style_mask"]), "silent": silent, "scope_matrix": scope,
            "pool_matrix": pool, "unit_start": start,
        })
        log_frames = float(out["log_frames"].reshape(-1)[0])
        print(f"duration       {ms:7.1f} ms  log_frames {log_frames:.5f} vs {float(ref['log_frames'][0]):.5f}"
              f"  frames {np.expm1(log_frames):.2f} vs {np.expm1(float(ref['log_frames'][0])):.2f}"
              f"  (silent {int(silent.sum())}, scope links {int(scope.sum())}, units {int(start.sum())})")

        # Context keys/values from the official states, then each step on the official input.
        kv = {}
        for kind, state in (("text", ref["text_state"]), ("caption", ref["style_state"]),
                            ("speaker", ref["speaker_state"])):
            out, ms = run(f"context_kv_{kind}", {f"{kind}_state": f32(state)})
            kv.update(out)
            print(f"context_kv_{kind:<8}{ms:5.1f} ms")
        masks = {
            "text_mask": f32(np.ones(text_ids.shape)),
            "speaker_mask": f32(ref["speaker_mask"]),
            "caption_mask": f32(ref["style_mask"]),
        }
        schedule = np.linspace(1.0, 0.0, 5, dtype=np.float32)
        for index in range(4):
            out, ms = run("dit_step", {
                "x_t": f32(ref["steps_x"][index:index + 1]),
                "t": f32([schedule[index]]), "delta_t": f32([schedule[index] - schedule[index + 1]]),
                **masks, **kv,
            })
            db, err = snr(ref["steps_v"][index], out["v_pred"][0])
            print(f"dit_step {index}     {ms:7.1f} ms  SNR {db:6.1f} dB  max {err:.2e}")

        # Whole pipeline on Core ML outputs alone, from the official noise.
        kv = {}
        for kind, state in (("text", text_state), ("caption", caption_state),
                            ("speaker", speaker_state)):
            kv.update(run(f"context_kv_{kind}", {f"{kind}_state": f32(state)})[0])
        masks["speaker_mask"] = f32(speaker_mask)
        out, _ = run("dit_step", {"x_t": f32(ref["noise"]), **masks, **kv}, steps=4)
        x = out["latent"]
        db, err = snr(ref["latent"], x)
        print(f"pipeline latent  4 steps  SNR {db:6.1f} dB  max {err:.2e}")
        np.save(args.reference.with_suffix(f".coreml-{units_name}.latent.npy"), x)

        if args.decode:
            sys.path.insert(0, str(args.source_root))
            import soundfile as sf
            import torch
            from irodori_tts.codec import DACVAECodec

            codec = DACVAECodec.load(repo_id="Aratako/Semantic-DACVAE-Japanese-32dim",
                                     device="cpu", dtype=torch.float32)
            with torch.inference_mode():
                audio = codec.decode_latent(torch.from_numpy(x)).squeeze().numpy()
            audio = audio[: int(ref["target_samples"][0])]
            n = min(len(audio), len(ref["audio"]))
            db, err = snr(ref["audio"][:n], audio[:n])
            print(f"pipeline audio   SNR {db:6.1f} dB  max {err:.2e}")
            sf.write(args.reference.with_suffix(f".coreml-{units_name}.wav"), audio,
                     codec.sample_rate)


if __name__ == "__main__":
    main()
