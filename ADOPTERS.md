# Granite Speech Adopters

Companies that use IBM Granite Speech models
(`granite-speech-3.x`, `granite-4.0-1b-speech`, `granite-speech-4.1-*`, `granite-speech-5.0-*`)
in a product, a platform, or their own evaluation work.

## Adding your company

Open a PR that adds one row to the right table. Each row needs **one** signal:

- **A public artifact:** a link to your product, docs, release notes or code that shows Granite
  Speech, plus the Granite Speech model and the product version or date it first shipped in.
- **A statement:** one sentence on how you use Granite Speech, with the name and role of the person
  at your company who shared it and the date.

```markdown
| Company | Use | Granite Speech model(s) | Signal |
|---|---|---|---|
| Example Inc. | Meeting transcription in Example Notes | granite-speech-5.0-2b | [Release notes v2.3](https://example.com/releases/2.3) (shipped 2026-11) |
| Example Inc. | Meeting transcription in Example Notes | granite-speech-5.0-2b | "We use Granite Speech for on-device notes." Jane Doe, CTO, 2026-12-01 |
```

## How this list was seeded

The Granite team seeded the rows below from public artifacts found on Hugging Face, GitHub and
vendor sites; the companies did not submit them. Every row links to its evidence. No company
has given a statement yet. All links were last checked **2026-12-09**.

---

## Products that ship Granite Speech

| Company | Use | Granite Speech model(s) | Signal |
|---|---|---|---|
| SonoJot | Local dictation and meeting transcription for Windows and macOS. Its "Desktop EN v1" and "Mobile EN v1" engines are pruned, 4-bit Granite CTC models. | 5.0-470m-turboctc | [sonojot-desktop-en-v1](https://huggingface.co/SonoJot/sonojot-desktop-en-v1) (2026-12-01); [sonojot.com](https://sonojot.com); [models.json](https://github.com/Cody-Stevens/sonojot/blob/HEAD/rewrite/crates/sonojot-core/src/written_form/models.json) |
| FUTO | Used as the distillation teacher for FUTO's streaming ASR: a 440M English CTC model built from the Granite encoder. | 4.1-2b-nar | [futo-org/gravel-ctc-440m](https://huggingface.co/futo-org/gravel-ctc-440m) (2026-07-15) |
| Grunder Labs | Emotion and nonverbal-sound detection added on top of Granite ASR (noncommercial research release). | 4.0-1b | [Grunder/granite-speech-emotion-1b](https://huggingface.co/Grunder/granite-speech-emotion-1b) (2026-10-08) |
| Ping (T3 Code) | Local dictation model in the T3 Code speech catalog. | 4.0-1b, 4.1-2b, 4.1-2b-nar, 5.0 | [apps/server/src/speech/catalog.json](https://github.com/pingdotgg/t3code/blob/HEAD/apps/server/src/speech/catalog.json) |
| Anomaly (Hex) | Local dictation app; `granite_speech_5` added as a `ModelId` in the Hex SDK. | 5.0-470m-turboctc | [sdk/.changeset/granite-speech-5.md](https://github.com/anomalyco/hex/blob/HEAD/sdk/.changeset/granite-speech-5.md) |
| Earendil (pi-voice) | Voice transcription for the pi agent. | 4.1-2b, 5.0-470m-turboctc | [catalog/catalog.json](https://github.com/earendil-works/pi-voice/blob/HEAD/catalog/catalog.json) |
| TypeWhisper | Granite plugin for its macOS and Windows dictation apps. | 4.0-1b, 5.0 | [GranitePlugin.swift](https://github.com/TypeWhisper/typewhisper-mac/blob/HEAD/TypeWhisperPluginSDK/Plugins/GranitePlugin/GranitePlugin.swift); [Windows plugin](https://github.com/TypeWhisper/typewhisper-win/tree/HEAD/plugins/TypeWhisper.Plugin.GraniteSpeech); macOS release notes mention Granite from v1.8.1-rc2 (2026-10-27) |
| Neywa Labs | mlx-audio (the Granite Speech port for Apple Silicon) and the Nativ Mac app, which finds and runs Granite Speech models. | 4.0, 4.1, 5.0 | [mlx-audio granite_speech](https://github.com/Neywa-Labs/mlx-audio); [Nativ tests](https://github.com/Neywa-Labs/nativ/blob/HEAD/Tests/NativTests/LocalModelDiscoveryTests.swift) |
| Kizuna AI Lab (Sokuji) | ASR backend in a real-time speech translation app. | 5.0-470m-turboctc | [CLAUDE.md](https://github.com/kizuna-ai-lab/sokuji/blob/HEAD/CLAUDE.md); [punctuation benchmark notes, 2026-09-14](https://github.com/kizuna-ai-lab/sokuji/blob/HEAD/docs/superpowers/notes/2026-09-14-asr-punctuation-benchmark.md) |
| Tone | Granite STT service, with a Kubernetes deployment, in its voice-agent builder. | 3.3-2b | [granite_stt_service.py](https://github.com/tonehq/tone/blob/HEAD/core/services/pipeline/granite_stt_service.py); [k8s deployment](https://github.com/tonehq/tone/blob/HEAD/build/kubernetes/stt/granite/deployment.yaml) |
| Linagora (LinTO) | Hugging Face backend in the LinTO STT API, which supports Granite Speech. | 3.3-8b, 4.1-2b, 5.0-2b | [linto_stt/engines/hf/README.md](https://github.com/linto-ai/linto-stt/blob/HEAD/linto_stt/engines/hf/README.md) |
| Voixful | On-device Apple Core AI build that ships with the Voixful app (needs Voixful 0.3.0+). | 4.1-2b-nar, 5.0-2b, 5.0-470m-turboctc | [voixful-granite-speech-5.0-2b](https://huggingface.co/AustinJiangH/voixful-granite-speech-5.0-2b) (2026-12-05) |
| Panita | Model source for the Panita desktop app (the app checks each file's checksum). | 4.0-1b, 4.1-2b, -nar, -plus | [epapanita/granite-speech-4.1-2b-gguf](https://huggingface.co/epapanita/granite-speech-4.1-2b-gguf) (2026-08-13) |
| Voice Tide | Granite Speech GGUF shipped as a Voice Tide language pack. | 4.0-1b, 4.1-2b, -nar, -plus | [voicetide/granite-speech-4.1-2b-gguf](https://huggingface.co/voicetide/granite-speech-4.1-2b-gguf) (2026-10-07) |
| Sayzly | GGUF files the Sayzly app downloads. | 4.0-1b, 4.1-2b, -nar, -plus, 5.0-470m-turboctc | [sayzly/granite-speech-4.1-2b-gguf](https://huggingface.co/sayzly/granite-speech-4.1-2b-gguf) (2026-11-19) |
| ReLingo | In-browser, on-device transcription (onnxruntime-web, WebGPU). | 5.0-470m-turboctc | [relingo/relingo-granite-ctc](https://huggingface.co/relingo/relingo-granite-ctc) (2026-11-19) |
| Diarize | ONNX build plus a precompiled Qualcomm QNN build for the Snapdragon X Elite NPU. | 5.0-470m-turboctc | [diarizeapp/…-onnx-qnn](https://huggingface.co/diarizeapp/granite-speech-5.0-470m-turboctc-onnx-qnn) (2026-10-02) |
| App Automaton | Publishes 1 Granite Speech model repo(s) on Hugging Face | 4.0-1b | [appautomaton/granite-4.0-1b-speech-int8-mlx](https://huggingface.co/appautomaton/granite-4.0-1b-speech-int8-mlx) (2026-08-03); [github.com](https://github.com/appautomaton/mlx-speech); found 2026-12-09 by the discovery job |
| Ghostwriter | Publishes 6 Granite Speech model repo(s) on Hugging Face | 5.0-470m-turboctc, 5.0-470m-turboctc-nc, 4.1-2b, 4.1-2b-nar, 4.1-2b-plus, 4.0-1b | [ghostwriter-app/granite-speech-5.0-470m-turboctc-nc-gguf](https://huggingface.co/ghostwriter-app/granite-speech-5.0-470m-turboctc-nc-gguf) (2026-12-08); 6 repos in total; found 2026-12-09 by the discovery job |
| earheart-hq | Talk to your coding agents — press a hotkey, speak your prompt, and it lands in Claude Code, Codex, or Cursor. Fully local voice dictation ( | Granite Speech (version not stated) | [earheart-hq/earheart](https://github.com/earheart-hq/earheart) (★35); found 2026-12-09 by the discovery job |

## Platforms and infrastructure that offer or serve Granite Speech

| Company | Use | Granite Speech model(s) | Signal |
|---|---|---|---|
| Amazon Web Services | Available on Amazon SageMaker JumpStart. | 4.1-2b | [AWS What's New](https://aws.amazon.com/about-aws/whats-new/2026/01/granite-speech-4.1-2b-edge-kanana-2-30b-a3b-instruct-openfold3-jumpstart) (2026-09-14) |
| Microsoft | In the Microsoft Foundry model catalog; 4.1-2b is generally available on vLLM with `/v1/audio/transcriptions`. | 3.3-2b, 4.0-1b, 4.1-2b | [Foundry catalog](https://ai.azure.com/catalog/models/ibm-granite-granite-speech-4.1-2b); ["Now in Foundry" blog](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/now-in-foundry-nvidia-nemotron-3-super-120b-a12b-ibm-granite-4-0-1b-speech-and-s/4506917) (2026-03-30) |
| Oracle | Deployment guidance for Granite Speech in OCI Data Science AI Quick Actions. | 3.3-8b | [multimodal-models-tips.md](https://github.com/oracle-samples/oci-data-science-ai-samples/blob/HEAD/ai-quick-actions/multimodal-models-tips.md) |
| Google | LiteRT-LM ports for on-device use (Android, macOS). | 5.0-2b, 5.0-470m-turboctc | [litert-community/granite-speech-5.0-2b](https://huggingface.co/litert-community/granite-speech-5.0-2b) (2026-11-06) |
| NVIDIA | TensorRT model families for Granite Speech, with FP8 calibration. | 3.x/4.x (`granite_speech`), 4.1-plus, 5.0-470m-turboctc | [TensorRT-Model-Connect families/granite_speech5](https://github.com/NVIDIA/TensorRT-Model-Connect/tree/HEAD/families/granite_speech5) |
| Intel | AutoRound GGUF export supports Granite Speech. | 3.3-2b, 4.0-1b, 4.1-2b-plus | [auto_round/…/gguf/conversion/granite.py](https://github.com/intel/auto-round/blob/HEAD/auto_round/export/formats/gguf/conversion/granite.py) |
| Hugging Face | Hosts the models and demos, supports them in Transformers and Transformers.js, and ranks them on the Open ASR Leaderboard. | all | [transformers granite_speech docs](https://huggingface.co/docs/transformers/model_doc/granite_speech); [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) |
| Replicate | Hosted paid API under the official `ibm-granite` account. | 3.3-8b, 4.1-2b | [replicate.com/ibm-granite/granite-speech-4.1-2b](https://replicate.com/ibm-granite/granite-speech-4.1-2b) |
| Ollama | Official model in the Ollama library. | 5.0-2b | [ollama.com/ibm/granite5-speech](https://ollama.com/ibm/granite5-speech) |
| Unsloth AI | Listed in the Unsloth Studio audio.cpp model catalog. | 5.0-470m-turboctc | [audio-cpp-catalog.ts](https://github.com/unslothai/unsloth/blob/HEAD/studio/frontend/src/features/audio/audio-cpp-catalog.ts) |
| Superlinked | Dedicated Granite Speech adapter and model bundle in the SIE inference server. | 5.0-2b | [granite_speech adapter](https://github.com/superlinked/sie/blob/HEAD/packages/sie_server/src/sie_server/adapters/granite_speech/adapter.py); [model bundle](https://github.com/superlinked/sie/blob/HEAD/packages/sie_server/models/ibm-granite__granite-speech-5.0-2b.yaml) |
| GPUStack | In the GPUStack model catalog (served with vLLM). | 3.3-2b, 3.3-8b | [model-catalog.yaml](https://github.com/gpustack/gpustack/blob/HEAD/gpustack/assets/model-catalog.yaml) |
| Lablup | Granite Speech benchmarks in the mlxcel inference engine (Metal, CUDA, ROCm). | 4.x / 5.0 | [benchmarks/](https://github.com/lablup/mlxcel/tree/HEAD/benchmarks) |
| Izwi | ASR model in the Izwi local voice-AI engine, with concurrency benchmarks. | 4.1-2b-plus | [cuda-family-api.toml](https://github.com/izwi-ai/izwi/blob/HEAD/benchmarks/manifests/cuda-family-api.toml) |
| Mashbox Labs | TPU weights in the Mashbox runtime format. | 4.1-2b | [mashbox-labs/granite-speech-4.1-2b-TPU](https://huggingface.co/mashbox-labs/granite-speech-4.1-2b-TPU) (2026-10-30; mashbox 0.1.10) |
| Loom AI | GGUF export for the loom.cpp runtime. | 4.0-1b | [loom-ai-org/granite-speech-4.0-1b-loom](https://huggingface.co/loom-ai-org/granite-speech-4.0-1b-loom) (2026-08-11) |
| Pollard Weights | Memory-fit quantization · role-aware GGUF builds · running frontier LLMs on small hardware · MoE expert placement | 5.0-2b | [PollardWeights/granite-speech-5.0-2b-Pollard](https://huggingface.co/PollardWeights/granite-speech-5.0-2b-Pollard) (2026-10-29); [github.com](https://github.com/WestWaters/pollard-weights); found 2026-12-09 by the discovery job |
| Forkjoin.ai | Publishes 1 Granite Speech model repo(s) on Hugging Face | 4.0-1b | [forkjoin-ai/granite-4.0-1b-speech-onnx](https://huggingface.co/forkjoin-ai/granite-4.0-1b-speech-onnx) (2026-03-09); [forkjoin.ai](https://forkjoin.ai); found 2026-12-09 by the discovery job |
| Lipik | Publishes 2 Granite Speech model repo(s) on Hugging Face | 5.0-470m-turboctc, 4.1-2b | [lipik/granite-speech-4.1-2b-gguf](https://huggingface.co/lipik/granite-speech-4.1-2b-gguf) (2026-10-28); [lipik.refflux.dev](https://lipik.refflux.dev); 2 repos in total; found 2026-12-09 by the discovery job |
| Moonbox | Publishes 4 Granite Speech model repo(s) on Hugging Face | 5.0-470m-turboctc, 5.0-2b | [moonbox-dev/granite-speech-5.0-470m-turboctc-TensorRT](https://huggingface.co/moonbox-dev/granite-speech-5.0-470m-turboctc-TensorRT) (2026-12-03); 4 repos in total; found 2026-12-09 by the discovery job |
| ZeroModels | Open-Source ML | 5.0-470m-turboctc, 4.1-2b, 4.1-2b-plus, 4.0-1b, 3.3-8b, 3.3-2b | [zeromodels/granite-speech-5.0-470m-turboctc](https://huggingface.co/zeromodels/granite-speech-5.0-470m-turboctc) (2026-08-27); [github.com](https://github.com/IMvision12/ZeroModels); 6 repos in total; found 2026-12-09 by the discovery job |
| DHT-AI-Studio | Open-source multimodal AI framework & agent harness — an enterprise AI runtime for building agentic applications over video, audio, images,  | Granite Speech (version not stated) | [DHT-AI-Studio/RAPTOR](https://github.com/DHT-AI-Studio/RAPTOR) (★24); found 2026-12-09 by the discovery job |
| VocaHQ | Optional self-hosted speech-to-text headless gateway for Voca clients | Granite Speech (version not stated) | [VocaHQ/vocagateway](https://github.com/VocaHQ/vocagateway) (★15); found 2026-12-09 by the discovery job |
| KarpelesLab | Pure-Rust local inference for language, vision, image, speech and embedding models from Hugging Face (safetensors, GGUF, MLX). SIMD CPU kern | Granite Speech (version not stated) | [KarpelesLab/oxinfer](https://github.com/KarpelesLab/oxinfer) (★7); found 2026-12-09 by the discovery job |
| OpenVoiceOS Model Exports | Publishes 2 Granite Speech model repo(s) on Hugging Face | 4.1-2b-nar, 3.3-2b | [OpenVoiceOS-Model-Exports/granite-speech-4.1-2b-nar-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/granite-speech-4.1-2b-nar-onnx) (2026-08-03); [github.com](https://github.com/istupakov/onnx-asr); 2 repos in total; found 2026-12-15 by the discovery job |
| Xylolabs Inc. | Quantized open models for llama.cpp, MLX and Tenstorrent Tensix. Edge AI for equipment faults and robots. | 4.1-2b | [Xylolabs/granite-speech-4.1-2b-Tenstorrent-Tensix](https://huggingface.co/Xylolabs/granite-speech-4.1-2b-Tenstorrent-Tensix) (2026-12-10); [raw.githubusercontent.com](https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg); found 2026-12-15 by the discovery job |
| Epistates | Apple Silicon ML framework in Rust for LLM, VLM, speech, and image inference, fine-tuning (LoRA/QLoRA/DoRA, GRPO, DPO, distillation), and se | Granite Speech (version not stated) | [Epistates/pmetal](https://github.com/Epistates/pmetal) (★343); found 2026-12-15 by the discovery job |

## Evaluation and research use

| Company | Use | Granite Speech model(s) | Signal |
|---|---|---|---|
| Google Research | Granite Speech encoder in the MSEB speech-embedding benchmark. | 5.0-470m-turboctc | [mseb/encoders/granite_speech_encoder.py](https://github.com/google-research/mseb/blob/HEAD/mseb/encoders/granite_speech_encoder.py) |
| Microsoft | Included in PazaBench, an ASR leaderboard for low-resource languages. | 3.3-2b, 3.3-8b | [microsoft/paza-bench](https://huggingface.co/spaces/microsoft/paza-bench) |
| Kyutai | Used as the ASR judge for intelligibility in Pocket TTS evaluation. | 4.1-2b | [training/eval/librispeech.py](https://github.com/kyutai-labs/pocket-tts/blob/HEAD/training/eval/librispeech.py) |
| Qualcomm AI Research | Encoder analysis in "Depth through Recurrence: Towards Ultra-Efficient On-Device ASR". | 4.0-1b | [arXiv:2610.37833](https://arxiv.org/abs/2610.37833) |
| Hume AI | Benchmark-optimization probes in "Towards Quantifying Benchmark Optimization in ASR Models". | 4.1-2b | [arXiv:2608.19936](https://arxiv.org/abs/2608.19936); [HumeAI/asr-benchmark-optimization](https://github.com/HumeAI/asr-benchmark-optimization) |
| Amazon AGI | Co-authored the SHALLOW hallucination benchmark (with PoliTo, Univ. of Palermo and Kore Univ. of Enna). | 3.3-8b | [arXiv:2510.16567](https://arxiv.org/abs/2510.16567) |
| Nyra Health | Verbatim-transcription and word-timing benchmarks. | 4.1-2b-plus | [benchmark/models.json](https://github.com/nyrahealth/nyra_verbatim_speech_benchmark/blob/HEAD/benchmark/models.json) |
| Omi Health | Medical-dialogue STT evaluation. | 3.3-2b | [granite-speech-3.3-2b_medical_wer.json](https://github.com/Omi-Health/medical-STT-eval/blob/HEAD/results/metrics/granite-speech-3.3-2b_medical_wer.json) |
| Treble Technologies | Ranked on the FFASR leaderboard. | 5.0-470m-turboctc | [treble-technologies/ffasr](https://huggingface.co/spaces/treble-technologies/ffasr) |
| TheStage AI | Compared against in the TheWhisper optimization benchmark. | 3.3-8b | [TheStageAI/TheWhisper](https://github.com/TheStageAI/TheWhisper) |
| Sybil Solutions | WER results (AMI, Earnings22, GigaSpeech and others) in its local-AI registry. | various | [data/registry/benchmark/](https://github.com/sybil-solutions/local-ai-registry/tree/HEAD/data/registry/benchmark) |
| olewave | Open benchmark for phone & word timestamp accuracy on human-labeled TIMIT and Buckeye across clean and degraded speech (reverb, noise, music | 4.1-2b-plus | [olewave/fa-bench](https://github.com/olewave/fa-bench) (★32); found 2026-12-09 by the discovery job |
| withdavid-ai | David AI's ASR I18N Benchmark | Granite Speech (version not stated) | [withdavid-ai/dai-asr-i18n](https://github.com/withdavid-ai/dai-asr-i18n) (★25); found 2026-12-09 by the discovery job |
| SALT-Research | SHALLOW, the first hallucination benchmark for ASR models | 3.3-8b | [SALT-Research/SHALLOW](https://github.com/SALT-Research/SHALLOW) (★6); found 2026-12-09 by the discovery job |
