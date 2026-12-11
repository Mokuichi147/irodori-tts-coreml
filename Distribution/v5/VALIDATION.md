# Validation — Irodori-TTS v5 Small MF Core ML

All measurements: Apple M3 Mac, 16 GB memory, macOS 27, running these Core ML
packages. Upstream reference: the official PyTorch implementation
at the revisions listed in `provenance.json`.

## Text processing

Normalized text, token IDs and the tag-aware duration layout (silent tokens,
scope matrix, pooling matrix) were compared with upstream on 31 sentences
covering nested, unclosed and extra tags, free-form `[...]` descriptions,
brackets, emoji, English, rare kanji and literal special-token strings.
All 31 matched exactly.

## End-to-end agreement with upstream

The Core ML pipeline was given the same initial noise as upstream for three
cases (case 3 is 988 frames, about 39.6 s). SNR against the official output:

| Case | DiT | Latent SNR | Audio SNR |
|---|---|---:|---:|
| 1 | mixed-linear (distributed) | 36.7 dB | 25.2 dB |
| 2 | mixed-linear (distributed) | 29.8 dB | 20.2 dB |
| 3 | mixed-linear (distributed) | 25.8 dB | 14.6 dB |
| 1 | FP32 (not distributed) | 68.3 dB | 29.2 dB |
| 2 | FP32 (not distributed) | 99.2 dB | 30.4 dB |
| 3 | FP32 (not distributed) | 48.0 dB | 29.6 dB |

The audio decoder reused from v4.1 alone gives about 30 dB against the PyTorch
decoder for the same latent (case 1: 29.2 dB, case 3: 30.2 dB); this bounds the
audio SNR. Predicted durations with a reference voice were identical to
upstream (205.07 frames in case 1) after loudness normalization to -16 LUFS.
SNR is a numerical measure, not a listening test.

## Speed

Warm runs (third of three passes) with a reference voice and the AudioSeal watermark on (the default).
RTF is processing time divided by audio duration.

| Text | Audio | Time | RTF | First PCM |
|---|---:|---:|---:|---:|
| short | 3.4 s | 713 ms | 0.207 | 592 ms |
| medium | about 7.4 s | 1427 ms | 0.192 | — |
| long | about 20 s | 3632 ms | 0.181 | 2523 ms |
| with tags | 8.3 s | 1429 ms | 0.172 | — |

The first load from a new folder took about 31 s, mostly Core ML compilation; later loads took about 2 s. The first
synthesis of a new input shape is slower while Core ML prepares it. Process
memory footprint was about 210 MiB after loading and 560–612 MiB after
synthesis.

## Not validated

iPhone / iPad, Intel Macs, listening tests, and the voice-design and
continuation features of upstream v5 (not supported by this conversion).
