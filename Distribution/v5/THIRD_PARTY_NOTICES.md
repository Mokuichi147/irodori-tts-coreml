# Third-party notices and model provenance

This is a community Core ML conversion of Irodori-TTS v5 Small MF. The license
of the conversion code does not replace the conditions of the checkpoint,
tokenizer, audio codec, watermark model or reference recordings.

| Component | Source and attribution | Declared license / included text |
|---|---|---|
| Irodori-TTS v5 Small MF weights (DiT, text/caption/speaker encoders, duration predictor) | [Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF/tree/add78d8687cf8b99808ca79adf2212e1c3ee2aa6), revision `add78d8687cf8b99808ca79adf2212e1c3ee2aa6` | MIT, [text](LICENSES/MIT.txt) |
| Irodori implementation and derived conversion modules | [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS/tree/671c62b078acc6477662488d12da8e5814029e45), Copyright (c) 2026 Aratako | MIT, [text](LICENSES/MIT.txt) |
| Japanese ModernBERT encoder initialization / tokenizer | [sbintuitions/modernbert-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m), SB Intuitions and contributors | MIT, [text](LICENSES/ModernBERT-MIT.txt) |
| Japanese semantic DACVAE (decoder and reference statistics, reused from v4.1) | [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim/tree/47376ee24834d7a05a48ebabfe3cde29b3c5e214), Aratako and contributors | Model card declares MIT; the Meta and Descript ancestry below still applies |
| DACVAE implementation | [facebookresearch/dacvae](https://github.com/facebookresearch/dacvae), Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved. | Apache-2.0, [text](LICENSES/Apache-2.0.txt) |
| DACVAE base weights | [facebook/dacvae-watermarked](https://huggingface.co/facebook/dacvae-watermarked/tree/8680102d141858a21bd533543966a2eb2e569f92) | Apache-2.0, [Meta clarification for weights](https://huggingface.co/facebook/dacvae-watermarked/discussions/1); [text](LICENSES/Apache-2.0.txt) |
| Descript DAC architecture | [descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec), Copyright (c) 2023-present, Descript | MIT, [text](LICENSES/Descript-MIT.txt) |
| AudioSeal implementation and watermark generator/detector weights (reused from v4.1) | [facebookresearch/audioseal](https://github.com/facebookresearch/audioseal), [facebook/audioseal](https://huggingface.co/facebook/audioseal/tree/3c19eba53390776cf2cc9ed5f6c9ac67ce72ecba); Copyright (c) Meta Platforms, Inc. and affiliates. | MIT, [text](LICENSES/AudioSeal-MIT.txt) |
| v4.1 Core ML decoder, statistics and AudioSeal packages | [AILogDev/Irodori-TTS-v4.1-Small-MF-CoreML](https://huggingface.co/AILogDev/Irodori-TTS-v4.1-Small-MF-CoreML), bundle 0.1.0; derived from [raratu/Onsei-iOS-Models](https://huggingface.co/raratu/Onsei-iOS-Models/tree/158b33fdb7fe95753922586c76bc8640feafd897) | Inherits the component terms above; files are byte-identical, checked against that bundle's manifest (see `provenance.json`) |

The v5 components were exported directly from the PyTorch checkpoint with
coremltools; no ONNX intermediate is used for them. No Python environment,
ONNX Runtime binary, user recording or voice-feature cache is bundled.

Changes: Core ML ML Programs replace PyTorch execution. The DiT uses the
mixed-linear precision policy of the v4.1 conversion and four MeanFlow steps.
The condition encoders, duration predictor and context KV projections use FP32.
No quantization or retraining was performed.

Meta organization member Matt Le (`lematt1991`) explicitly confirmed on
2025-12-19 that the DACVAE model weights are also Apache-2.0 in the official
[license discussion](https://huggingface.co/facebook/dacvae-watermarked/discussions/1).
Preserve Apache-2.0 for the Meta-derived portions, MIT for the other listed
portions, their attribution and notices of the Core ML conversion.

## Use conditions

In addition to the licenses, follow the upstream
[ethical restrictions](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF#ethical-restrictions):
do not clone or impersonate the voice of any individual without their explicit
consent; do not generate deepfakes or synthetic speech intended to mislead
others or spread misinformation. A voice generated without reference audio may
coincidentally resemble a real person. Users are responsible for complying with
the laws that apply to them. Permission to run a model does not establish
permission to distribute another person's recordings.

Conversion-only dependencies (coremltools BSD-3-Clause, PyTorch, NumPy,
safetensors, Transformers and others) are installed separately and are not
redistributed.
