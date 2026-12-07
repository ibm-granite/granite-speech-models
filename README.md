<p align="center">
  <img src="figures/granite_speech_repo_headbar.png" />
</p>

<p align="center">
  :hugs: <a href="https://huggingface.co/collections/ibm-granite/granite-speech-67e45da088d5092ff6b901c7">Hugging Face Collection</a>&nbsp; | &nbsp;
  :newspaper: <a href="https://huggingface.co/blog/ibm-granite/granite-speech-5">Granite Speech 5.0 Blog</a>&nbsp; | &nbsp;
  :trophy: <a href="https://huggingface.co/spaces/hf-audio/open_asr_leaderboard">Open ASR Leaderboard</a>&nbsp; | &nbsp;
  :books: <a href="#papers">Papers</a>&nbsp; | &nbsp;
  :wrench: <a href="#notebooks">Notebooks</a>&nbsp; | &nbsp;
  :handshake: <a href="ADOPTERS.md">Adopters</a>
</p>

# Granite Speech Models

Granite Speech is IBM's family of open, compact speech models for **automatic speech recognition (ASR)** and
**automatic speech translation (AST)**. They range from a 470M-parameter CTC model fast enough for phones and laptops
to 2B-parameter speech-language models that add translation, keyword biasing, speaker attribution and word
timestamps. All of them are trained on public and synthetic data and, except for one research model, released under Apache 2.0.

> **Latest: Granite Speech 5.0** (October 2026)
> - **[granite-speech-5.0-2b](https://huggingface.co/ibm-granite/granite-speech-5.0-2b):** our most accurate model. It is more robust to noise and
>   far-field audio, supports language-ID prompting, handles keyword lists of up to 2,000 entries, and translates long-form speech better.
> - **[granite-speech-5.0-470m-turboctc](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc):** now covers 7 languages and outputs
>   punctuation and capitalization natively, with very high throughput for edge and batch transcription.

## Model lineup

### Current models

| Model | Size | Type | Languages | Highlights | License |
|---|---|---|---|---|---|
| [granite-speech-5.0-2b](https://huggingface.co/ibm-granite/granite-speech-5.0-2b) | 2B | Speech LLM | en, fr, de, es, pt, ja (+ it, zh as translation targets) | Best accuracy; ASR and bidirectional AST; punctuation and capitalization; keyword biasing; language-ID prompting | Apache 2.0 |
| [granite-speech-5.0-470m-turboctc](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | 470M | CTC (non-autoregressive) | en, fr, de, es, pt, it, ja | Fastest; edge and on-device use; punctuated and capitalized output | Apache 2.0 |
| [granite-speech-4.1-2b-plus](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus) | 2B | Speech LLM | en, fr, de, es, pt | **Speaker-attributed ASR** and **word-level timestamps** (updated Oct 2026) | Apache 2.0 |
| [granite-speech-4.1-2b-nar](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-nar) | 2B | Non-autoregressive LLM editing ([NLE](https://arxiv.org/abs/2603.08397)) | en, fr, de, es, pt | High-throughput, low-latency ASR | Apache 2.0 |

### Earlier releases

| Model | Released | Notes |
|---|---|---|
| [granite-speech-5.0-470m-turboctc-nc](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc-nc) | Aug 2026 | English-only TurboCTC trained on more data. **Research and non-commercial use only** (CC-BY-NC-SA-4.0). |
| [granite-speech-4.1-2b](https://huggingface.co/ibm-granite/granite-speech-4.1-2b) | Apr 2026 | Predecessor of 5.0-2b: ASR, AST, punctuation and keyword biasing in 6 languages |
| [granite-4.0-1b-speech](https://huggingface.co/ibm-granite/granite-4.0-1b-speech) | Mar 2026 | First release in 6 languages (including Japanese) with keyword biasing. It is named after its 1B base LLM; the model itself has about 2B parameters. |
| [granite-speech-3.3-8b](https://huggingface.co/ibm-granite/granite-speech-3.3-8b) / [3.3-2b](https://huggingface.co/ibm-granite/granite-speech-3.3-2b) | 2025 | Ranked #1 on the Open ASR Leaderboard in June 2025. Built on Granite 3.3 instruct with LoRA adapters. |
| [granite-speech-3.2-8b](https://huggingface.co/ibm-granite/granite-speech-3.2-8b) | Apr 2025 | First release, English only |

Official **GGUF** builds are available for
[5.0-2b](https://huggingface.co/ibm-granite/granite-speech-5.0-2b-GGUF),
[4.1-2b](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-GGUF),
[4.1-2b-plus](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus-GGUF) and
[4.0-1b](https://huggingface.co/ibm-granite/granite-4.0-1b-speech-GGUF), and an **ONNX** build for
[5.0-2b](https://huggingface.co/ibm-granite/granite-speech-5.0-2b-ONNX) (Transformers.js / WebGPU).

### Which model should I use?

| If you need… | Use |
|---|---|
| The best transcription or translation quality | `granite-speech-5.0-2b` |
| Maximum speed, on-device use, or large batch jobs | `granite-speech-5.0-470m-turboctc` |
| Who spoke when, or word timings (meetings, captions) | `granite-speech-4.1-2b-plus` |
| Low-latency ASR on GPU servers | `granite-speech-4.1-2b-nar` |
| Better recognition of names, acronyms or jargon | `granite-speech-5.0-2b` with a keyword list |

## Quick start

### Transformers

**granite-speech-5.0-2b** (`pip install transformers torchaudio soundfile`):

```python
import torch, torchaudio
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_name = "ibm-granite/granite-speech-5.0-2b"
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(model_name)
tokenizer = processor.tokenizer
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name, device_map=device, torch_dtype=torch.bfloat16)

wav, sr = torchaudio.load(hf_hub_download(model_name, "multilingual_sample.wav"), normalize=True)  # mono, 16 kHz

chat = [{"role": "user", "content": "<|audio|>transcribe the speech with proper punctuation and capitalization."}]
prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
inputs = processor(prompt, wav, device=device, return_tensors="pt").to(device)
out = model.generate(**inputs, max_new_tokens=200, do_sample=False, num_beams=1)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

For best results, transcribe segments of up to about 2 minutes, and split longer recordings with a voice activity detector (VAD).

**granite-speech-5.0-470m-turboctc** (`pip install "transformers>=5.16.0"`):

```python
from transformers import AutoModelForCTC, AutoProcessor

model_id = "ibm-granite/granite-speech-5.0-470m-turboctc"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForCTC.from_pretrained(model_id, device_map="auto")

inputs = processor(speech_samples, sampling_rate=16000, device=model.device)  # list of 16 kHz float arrays
inputs.to(model.device, dtype=model.dtype)
print(processor.batch_decode(model.generate(**inputs), skip_special_tokens=True))
```

### Serving and local runtimes

```shell
# vLLM: OpenAI-compatible server (chat completions with audio)
vllm serve ibm-granite/granite-speech-5.0-2b --max-model-len 2048

# llama.cpp: offline use, or a server with /v1/audio/transcriptions
llama-cli -st -hf ibm-granite/granite-speech-5.0-2b-GGUF:Q8_0 --audio audio.wav \
  -p "transcribe the speech with proper punctuation and capitalization."
llama-server -hf ibm-granite/granite-speech-5.0-2b-GGUF:Q8_0 --port 9797

# Ollama
ollama run ibm/granite5-speech:2b audio.wav "transcribe the speech with proper punctuation and capitalization."

# mlx-audio (Apple Silicon)
pip install -U mlx-audio jinja2
python -m mlx_audio.stt.generate --model ibm-granite/granite-speech-5.0-2b --audio audio.wav --output-path transcript
```

For GGUF files we recommend `Q8_0`. Lower-bit quantizations lose accuracy on audio longer than about a minute.

See each model card for full examples, including online vLLM usage, audio.cpp, transcribe.cpp and LiteRT-LM.

### Prompts for granite-speech-5.0-2b

| Task | Prompt |
|---|---|
| ASR (raw) | `can you transcribe the speech into a written format?` |
| ASR (punctuated) | `transcribe the speech with proper punctuation and capitalization.` |
| ASR with keyword biasing | `transcribe the speech to text. Keywords: <kw1>, <kw2>, ...` |
| ASR with language ID | `The speech is in <language>. Transcribe it exactly; do not translate. can you transcribe the speech into a written format?` |
| Translation | `translate the speech to <language>.` (en, fr, de, es, ja, it, zh) |
| Translation (punctuated) | `translate the speech to <language> with proper punctuation and capitalization.` |

Most prompts can also be written in the target language, for example `Transcrivez la parole avec une ponctuation et des majuscules appropriées.`
See the [model card](https://huggingface.co/ibm-granite/granite-speech-5.0-2b#usage) for details.
The speaker-attribution and timestamp prompts for 4.1-2b-plus are described in its [model card](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus).

## Ecosystem support

| Runtime / framework | Models | Notes |
|---|---|---|
| [Hugging Face Transformers](https://huggingface.co/docs/transformers/model_doc/granite_speech) | all | `GraniteSpeech` since 4.52; `GraniteSpeechPlus` since 5.8; TurboCTC (`GraniteSpeech5ForCTC`) since 5.16. 4.1-2b-nar uses `trust_remote_code`. |
| [vLLM](https://docs.vllm.ai/en/latest/models/supported_models) | 3.x, 4.x, 5.0-2b | OpenAI-compatible serving; 4.1-plus needs v0.23 or later |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 4.0, 4.1, 5.0-2b | GGUF and mmproj files; `llama-server` provides `/v1/audio/transcriptions` |
| [Ollama](https://ollama.com/ibm/granite5-speech) | 5.0-2b | `ibm/granite5-speech` |
| [mlx-audio](https://github.com/Blaizzy/mlx-audio) / [mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift) | 4.0, 4.1, 5.0 | Apple Silicon |
| [Transformers.js](https://huggingface.co/ibm-granite/granite-speech-5.0-2b-ONNX) | 4.0, 4.1, 5.0-2b | In-browser inference with WebGPU |
| [LiteRT-LM](https://huggingface.co/litert-community/granite-speech-5.0-2b) | 5.0-2b, 5.0-470m | On-device (Android, macOS) |
| [audio.cpp](https://github.com/0xShug0/audio.cpp), [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), [CrispASR](https://github.com/CrispStrobe/CrispASR) | various | C++/ggml engines with no Python dependency (Metal, CUDA, Vulkan, ROCm, CPU) |
| [Docling](https://docling-project.github.io/docling/usage/processing_audio_media) | 4.1-plus, 5.0 | Audio and video document conversion |
| [granite-speech](https://github.com/ibm-granite/granite-speech) (pip) | 4.1 | Whisper-style `transcribe()` API and CLI |
| Hosted | various | [watsonx.ai](https://www.ibm.com/products/watsonx-ai/foundation-models), [Microsoft Foundry](https://ai.azure.com/catalog/models/ibm-granite-granite-speech-4.1-2b), [Amazon SageMaker JumpStart](https://aws.amazon.com/about-aws/whats-new/2026/01/granite-speech-4.1-2b-edge-kanana-2-30b-a3b-instruct-openfold3-jumpstart), [Replicate](https://replicate.com/ibm-granite) |

## Evaluations

**granite-speech-5.0-2b** on the English [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) benchmarks (official results as of October 21, 2026):

<p align="center"><img src="https://huggingface.co/ibm-granite/granite-speech-5.0-2b/resolve/main/assets/granite-5.0-2b-vs-open-english.png" width="85%"/></p>

Noisy and reverberant speech on the [FFASR leaderboard](https://huggingface.co/spaces/treble-technologies/ffasr):

<p align="center"><img src="https://huggingface.co/ibm-granite/granite-speech-5.0-2b/resolve/main/assets/granite-speech-5.0-2b-ffasr-wer.png" width="85%"/></p>

Multilingual ASR (CommonVoice) and speech translation (CoVoST X→En, FLEURS En→X):

<p align="center">
  <img src="https://huggingface.co/ibm-granite/granite-speech-5.0-2b/resolve/main/assets/granite-speech-5.0-2b-wer-cv.png" width="85%"/><br>
  <img src="https://huggingface.co/ibm-granite/granite-speech-5.0-2b/resolve/main/assets/granite-speech-5.0-2b-bleu-x-en.png" width="85%"/><br>
  <img src="https://huggingface.co/ibm-granite/granite-speech-5.0-2b/resolve/main/assets/granite-speech-5.0-2b-bleu-en-x.png" width="85%"/>
</p>

**granite-speech-5.0-470m-turboctc** accuracy vs. throughput (RTFx):

<p align="center"><img src="https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/resolve/main/assets/granite-speech-5.0-470m-turboctc-pareto-rtfx.png" width="85%"/></p>

Each model card has the full results, including keyword-biasing F1, punctuation and capitalization metrics, speaker-attribution and timestamp accuracy, and Japanese CER.

## Notebooks

| Notebook | Model | Colab |
|---|---|---|
| [Fine-tuning a Granite Speech LLM on custom data](notebooks/fine_tuning_granite_speech.ipynb) | 5.0-2b | [Open](https://colab.research.google.com/github/ibm-granite/granite-speech-models/blob/main/notebooks/fine_tuning_granite_speech.ipynb) |
| [Fine-tuning TurboCTC on a new language (Dutch)](notebooks/finetune_granite_speech_5_turboctc.ipynb) | 5.0-470m-turboctc | [Open](https://colab.research.google.com/github/ibm-granite/granite-speech-models/blob/main/notebooks/finetune_granite_speech_5_turboctc.ipynb) |
| [Self-speculative decoding with CTC drafts (BPE)](notebooks/speculative_decoding_bpe.ipynb) | 4.1-2b | [Open](https://colab.research.google.com/github/ibm-granite/granite-speech-models/blob/main/notebooks/speculative_decoding_bpe.ipynb) |
| [Self-speculative decoding](notebooks/speculative_decoding_notebook.ipynb) | 4.0-1b | [Open](https://colab.research.google.com/github/ibm-granite/granite-speech-models/blob/main/notebooks/speculative_decoding_notebook.ipynb) |
| [Two-pass spoken question answering](notebooks/two_pass_spoken_qa.ipynb) | 3.3 | [Open](https://colab.research.google.com/github/ibm-granite/granite-speech-models/blob/main/notebooks/two_pass_spoken_qa.ipynb) |

## Papers

- [Granite-speech: open-source speech-aware LLMs with strong English ASR capabilities](https://arxiv.org/abs/2505.08699)
- [Self-Speculative Decoding for LLM-based ASR with CTC Encoder Drafts](https://arxiv.org/abs/2603.11243)
- [NLE: Non-autoregressive LLM-based ASR by Transcript Editing](https://arxiv.org/abs/2603.08397)
- [Contextual Biasing for ASR in Speech LLM with Common Word Cues and Bias Word Position Prediction](https://arxiv.org/abs/2604.12398)
- [In-Sync: Adaptation of Speech Aware Large Language Models for ASR with Word Level Timestamp Predictions](https://arxiv.org/abs/2604.22817)
- [Speaker Attributed Automatic Speech Recognition Using Speech Aware LLMs](https://arxiv.org/abs/2604.11269)

## Adopters

See [ADOPTERS.md](ADOPTERS.md) for companies using Granite Speech. If your company uses it, open a PR to add yourself.

## Responsible use

The speech LLMs are trained mainly for ASR and translation, which limits how audio input can steer them. If they get an
unfamiliar or malformed prompt, they fall back to plain transcription. They may still produce inaccurate, biased or unwanted
output. For additional safety, we recommend pairing them with [Granite Guardian](https://huggingface.co/collections/ibm-granite/granite-guardian),
which detects and flags risks in prompts and responses. All models were trained on IBM's Blue Vela supercomputing cluster
(NVIDIA H100 GPUs); each model card details its training data.

## License

Model weights are released under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), except
`granite-speech-5.0-470m-turboctc-nc`, which uses [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Resources

- ⭐️ Latest Granite updates: https://www.ibm.com/granite
- 🚀 Tutorials, best practices and prompt engineering: https://www.ibm.com/granite/docs/
- 💡 Granite learning resources: https://ibm.biz/granite-learning-resources

## Citation

```bibtex
@misc{granite-speech-5.0-2b,
  title={Granite 5.0 Speech},
  author={IBM Granite Speech Team},
  year={2026},
  url={https://huggingface.co/ibm-granite/granite-speech-5.0-2b}
}

@article{saon2025granite,
  title={Granite-speech: open-source speech-aware LLMs with strong English ASR capabilities},
  author={Saon, George and others},
  journal={arXiv preprint arXiv:2505.08699},
  year={2025}
}
```
