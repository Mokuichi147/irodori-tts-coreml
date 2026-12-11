"""Assemble a v5 Core ML model folder that the native runtime can load.

The v5 components come from ``export_v5.py``. The codec (reference encoder and decoder
stages) and AudioSeal are the same as in v4.1, so they are copied from a v4.1 bundle.
Files are APFS clones (``cp -c``): the bundle takes no extra space and contains no
symbolic links, which the Swift bundle validation rejects.

Usage:
    python Conversion/v5/assemble_bundle.py --coreml artifacts/v5/coreml \
        --v41-bundle ".../Models/standard" --checkpoint .../model.safetensors \
        --tokenizer .../snapshots/<rev>/tokenizer --output artifacts/v5/bundle \
        [--dit artifacts/v5/coreml-fp32/dit_step.mlpackage --dit-precision float32]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

V5_COMPONENTS = {
    "text_encoder": (["input_ids", "mask"], ["text_state"]),
    "caption_encoder": (["input_ids", "mask"], ["caption_state"]),
    "speaker_encoder": (["ref_latent", "mask"], ["speaker_state", "speaker_mask"]),
    "duration": (["text_state", "text_mask", "speaker_state", "has_speaker", "caption_state",
                  "caption_mask", "silent", "scope_matrix", "pool_matrix", "unit_start"],
                 ["log_frames"]),
}
for _kind in ("text", "caption", "speaker"):
    V5_COMPONENTS[f"context_kv_{_kind}"] = (
        [f"{_kind}_state"],
        [f"{_kind}_{part}_{layer}" for layer in range(12) for part in ("k", "v")],
    )

# Same codec and watermark as v4.1.
SHARED = ["dacvae_encode_stats", "decoder_stage_0"]
SHARED_PACKAGES = ["decoder_stage_1_2d_fixed_w64", "decoder_stage_1_2d_fixed_w57",
                   "decoder_stage_1_2d_w128", "decoder_stage_2_2d_fixed_w256",
                   "decoder_stage_3_2d_w511", "audioseal_generator", "audioseal_detector"]


def clone(source: Path, target: Path) -> None:
    if target.exists():
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    subprocess.run(["cp", "-c", "-R", "-L", str(source), str(target)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coreml", type=Path, required=True)
    parser.add_argument("--v41-bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dit", type=Path, help="DiT package (default: <coreml>/dit_step.mlpackage)")
    parser.add_argument("--dit-precision", choices=["mixed-linear", "float32"], default="mixed-linear")
    args = parser.parse_args()

    from safetensors import safe_open

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, (inputs, outputs) in V5_COMPONENTS.items():
        clone(args.coreml / f"{name}.mlpackage", out / f"{name}.mlpackage")
        meta = {"name": name, "model": "Irodori-TTS-v5-Small-MF", "compute_precision": "float32",
                "inputs": inputs, "outputs": {n: n for n in outputs}}
        (out / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    for name in SHARED:
        clone(args.v41_bundle / f"{name}.mlpackage", out / f"{name}.mlpackage")
        clone(args.v41_bundle / f"{name}.json", out / f"{name}.json")
    for name in SHARED_PACKAGES:
        clone(args.v41_bundle / f"{name}.mlpackage", out / f"{name}.mlpackage")
    clone(args.v41_bundle / "audioseal.json", out / "audioseal.json")

    dit_name = ("dit_step_v5_mixed_linear" if args.dit_precision == "mixed-linear"
                else "dit_step_v5_fp32") + ".mlpackage"
    for stale in out.glob("dit_step_v5_*.mlpackage"):
        shutil.rmtree(stale)
    clone(args.dit or args.coreml / "dit_step.mlpackage", out / dit_name)

    (out / "tokenizer").mkdir(exist_ok=True)
    for file in ("tokenizer.json", "tokenizer_config.json"):
        clone(args.tokenizer / file, out / "tokenizer" / file)

    with safe_open(str(args.checkpoint), framework="np") as source:
        config = json.loads(source.metadata()["config_json"])
        codes = source.get_tensor("duration_predictor.bracket_codes")
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    # Per token id bracket flags of the duration predictor (int8, as in the checkpoint).
    (out / "duration_bracket_codes.bin").write_bytes(codes.astype("int8").tobytes())

    core = {
        "format": "irodori-coreml-only-v5",
        "model": "Irodori-TTS-v5-Small-MF",
        "dit": dit_name,
        "dit_precision": args.dit_precision,
        "text_vocab_size": int(config["text_vocab_size"]),
        "text_special_tokens": list(config["text_special_tokens"]),
        "bracket_code_count": int(codes.shape[0]),
        "limits": {"text_tokens": int(config["max_text_len"]),
                   "style_tokens": int(config["max_style_len"]),
                   "latent_frames": 1500, "speaker_tokens": 751},
        "reference_encoding": "deterministic mean",
        "contains_onnx": False,
    }
    (out / "coreml-only.json").write_text(json.dumps(core, indent=2, ensure_ascii=False) + "\n")
    print(f"assembled {out} ({dit_name}, {codes.shape[0]} bracket codes)")


if __name__ == "__main__":
    main()
