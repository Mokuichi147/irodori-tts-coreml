---
language:
- ja
pipeline_tag: text-to-speech
license: other
license_name: mit-and-apache-2.0
license_link: https://huggingface.co/Mokuichi147/Irodori-TTS-v5-Small-MF-CoreML/blob/main/THIRD_PARTY_NOTICES.md
library_name: coreml
base_model:
- Aratako/Irodori-TTS-v5-Small-MF
- Aratako/Semantic-DACVAE-Japanese-32dim
- sbintuitions/modernbert-ja-310m
tags:
- coreml
- macos
- voice-cloning
---

# Irodori-TTS v5 Small MF — Core ML

[Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) を Core ML に変換したモデルです。日本語の音声合成、参照音声による声のクローン、話し方の指示（Style caption）、タグによる表現の制御に対応します。上流の Voice Design と続きの生成には対応していません。

コミュニティによる変換で、Aratako 氏や Apple の公式提供ではありません。

## 構成

| ファイル | 役割 | 精度 |
|---|---|---|
| `dit_step_v5_mixed_linear.mlpackage` | DiT（MeanFlow、4 ステップ） | 一部の線形層を FP16、他は FP32 |
| `text_encoder` / `caption_encoder` | 本文・Style caption のエンコーダー | FP32 |
| `speaker_encoder` | 参照音声の潜在表現から話者の特徴を作る | FP32 |
| `duration` | タグを考慮した長さ予測 | FP32 |
| `context_kv_text` / `context_kv_caption` / `context_kv_speaker` | DiT の cross-attention 用の K/V | FP32 |
| `dacvae_encode_stats`、`decoder_stage_*` | 音声コーデック（Semantic-DACVAE-Japanese-32dim）の符号化・復号 | 従来どおり |
| `audioseal_generator` / `audioseal_detector` | AudioSeal の透かしの付与・検出 | FP32 |
| `tokenizer/`、`config.json`、`duration_bracket_codes.bin` | トークナイザー、モデル設定、長さ予測用のタグ表 | — |

- コーデックは v4.1 と共通です。コーデックと AudioSeal のパッケージは、[v4.1 の Core ML 版](https://huggingface.co/AILogDev/Irodori-TTS-v4.1-Small-MF-CoreML) と同じファイルです。
- 本文は BOS を含めて 1024 トークン、Style caption は 256 トークン、音声は 1500 フレーム（約 60 秒）までです。
- 参照音声は -16 LUFS に正規化し、事後分布の平均で符号化します（上流と同じ）。
- 出力は 48 kHz・モノラルです。
- 約 4.3 GB です。`manifest.json` に全ファイルのサイズと SHA-256、`provenance.json` に変換元のリビジョンがあります。
- 対象は macOS 14 以降です。検証は M3 の Mac（メモリ 16 GB）でのみ行いました。

## タグ

- `[説明]`: 自由記述の演技指示（例: `[sigh]`、`[soft chuckle]`、`[calm, measured narration]`）
- 範囲タグ: `<whisper>`、`<emphasis>`、`<soft>`、`<fast>`、`<slow>`、`<stress>`、`<forceful>` と、それぞれの閉じタグ

## 精度と速度

上流の PyTorch 実装と同じ初期ノイズで合成し、出力を比べました。音声の一致度（SNR）は 15〜25 dB です。主な差は、コーデックの復号器自体の誤差（約 30 dB）と DiT の混合精度によるものです。

M3 の Mac での RTF は 0.17〜0.21 です。初回の読み込みは Core ML のコンパイルで約 30 秒かかり、2 回目以降は約 2 秒です。

詳細は [VALIDATION.md](VALIDATION.md) にあります。

## 音声の透かし

上流の実装は、SilentCipher が使える環境では SilentCipher で透かしを入れます。このモデルは SilentCipher を含まず、AudioSeal の付与・検出モデルを同梱しています。

## ライセンスと使用条件

部品ごとに MIT / Apache-2.0 の条件が適用されます。同梱の `LICENSES/`、`NOTICE`、`NOTICE-v4.1`、[部品別の表記](THIRD_PARTY_NOTICES.md) を保持してください。

上流モデルの [倫理上の制限](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF#ethical-restrictions) に従ってください。

- 本人の明確な同意なしに、特定の人物（声優、著名人、公人など）の声をクローン・模倣しないでください。
- 人をだます目的のディープフェイクや偽情報の生成に使わないでください。
- 参照音声なしで生成した声が、偶然に実在の人物に似ることがあります。
- 利用者は、生成物の利用が適用される法令に従うことに責任を負います。

---

## English summary

A community Core ML conversion of [Irodori-TTS v5 Small MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) for macOS 14 or later. It supports Japanese speech synthesis, voice cloning, style captions and the v5 text tags.

- **Precision**: the DiT (four MeanFlow steps) uses mixed-linear precision. The text, caption and speaker encoders, the duration predictor and the context K/V projections are FP32.
- **Reused files**: the codec and AudioSeal watermark packages are identical to the v4.1 Core ML bundle.
- **Validation**: done on an M3 Mac only. See VALIDATION.md.
- **License**: MIT and Apache-2.0 by component. See THIRD_PARTY_NOTICES.md.
- **Use conditions**: follow the upstream ethical restrictions. Do not impersonate anyone without consent, and do not make deceptive deepfakes.
- Not affiliated with or endorsed by the upstream authors or Apple.
