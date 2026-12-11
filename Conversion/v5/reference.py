"""Write reference tensors and audio of the official Irodori-TTS v5 runtime.

Usage:
  python Conversion/v5/reference.py --checkpoint /path/to/model.safetensors \
    --source-root /path/to/Irodori-TTS --output artifacts/v5/reference/case.npz \
    --text "..." [--style "..."] [--ref-wav voice.wav] [--seed 0]

The official runtime synthesizes the request once (its audio is saved next to the
npz as ``*.official.wav``). The same request is then replayed stage by stage with
the runtime's own helpers, and every intermediate tensor the Core ML pipeline
reproduces is saved, together with the replayed audio, so that each converted
component can be compared on identical inputs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--style", default="")
    parser.add_argument("--ref-wav", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    sys.path.insert(0, str(args.source_root))
    import soundfile as sf
    import torch
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
    from irodori_tts.meanflow import sample_euler_meanflow
    from irodori_tts.request import SamplingRequest
    from irodori_tts.rf import draw_initial_noise
    from dataclasses import replace

    runtime = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=str(args.checkpoint), model_device=args.device)
    )
    model = runtime.model
    request = SamplingRequest(
        text=args.text,
        style_caption=args.style or None,
        ref_wav=args.ref_wav,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    official = runtime.synthesize(request, log_fn=print)
    official_audio = official.audio.squeeze().float().cpu().numpy()
    sf.write(args.output.with_suffix(".official.wav"), official_audio, official.sample_rate)

    out: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        plan = runtime._plan_request(request, log_fn=print)
        runtime._prepare_request(plan, include_untagged_text=False, log_fn=print)
        batch = plan.condition_batch
        conditions = model.encode_conditions(batch, include_prefix=False)
        log_frames = model.duration_log_frames(conditions, batch["text_ids"])
        frames = int(plan.target_frames)
        prefix, prefix_mask, prefix_positions, target_start = model.encode_prefix(
            torch.zeros(1, 0, model.cfg.latent_dim, device=model.device),
            torch.zeros(1, 0, dtype=torch.bool, device=model.device),
        )
        conditions = replace(
            conditions,
            prefix=prefix,
            prefix_mask=prefix_mask,
            prefix_positions=prefix_positions,
            target_start=target_start,
        )
        noise = draw_initial_noise(
            plan.used_seed, (1, frames, model.cfg.latent_dim), device=model.device, dtype=model.dtype
        )[0]
        latent_mask = torch.ones(1, frames, dtype=torch.bool, device=model.device)

        # Each step's input and output, for checking the DiT step alone.
        steps_x, steps_v = [], []
        context_kv = model.project_context(conditions)
        schedule = torch.linspace(1.0, 0.0, plan.num_steps + 1)
        x = noise.clone()
        for index in range(plan.num_steps):
            t, nxt = schedule[index], schedule[index + 1]
            v = model.velocity(
                x, t.expand(1), conditions, latent_mask,
                delta_t=(t - nxt).expand(1), context_kv=context_kv,
            )
            steps_x.append(x.cpu().numpy())
            steps_v.append(v.cpu().numpy())
            x = x + v * (nxt - t)
        reference = sample_euler_meanflow(
            model, conditions, latent_mask, initial_noise=noise, num_steps=plan.num_steps
        )
        if (reference - x).abs().max().item() > 1e-5:
            raise RuntimeError("Stepwise replay differs from sample_euler_meanflow")
        audio = runtime._decode_candidates(plan, x)[0].squeeze().float().cpu().numpy()

    def put(name: str, value) -> None:
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy() if value.is_floating_point() \
                else value.detach().cpu().numpy()
        out[name] = np.asarray(value)

    for key in ("text_ids", "text_mask", "style_ids", "style_mask", "voice_ids", "voice_mask",
                "ref_latent", "ref_mask"):
        put(key, batch[key])
    put("text_state", conditions.text)
    put("style_state", conditions.style)
    put("speaker_state", conditions.speaker)
    put("speaker_mask", conditions.speaker_mask)
    put("log_frames", log_frames)
    put("target_frames", np.array([frames]))
    put("target_samples", np.array([plan.target_samples]))
    put("noise", noise)
    put("steps_x", np.concatenate(steps_x))
    put("steps_v", np.concatenate(steps_v))
    put("latent", x)
    put("audio", audio)
    np.savez(args.output, **out)
    sf.write(args.output.with_suffix(".replay.wav"), audio, runtime.codec.sample_rate)
    print("official samples", official_audio.shape, "replay samples", audio.shape)
    n = min(len(official_audio), len(audio))
    print("official vs replay max abs", float(np.abs(official_audio[:n] - audio[:n]).max()))
    for name, value in out.items():
        print(f"{name}: {value.shape} {value.dtype}")


if __name__ == "__main__":
    main()
