# Benchmark datasets and models

The tables cover the [benchmark reports](../reports/README.md) and separate pilot tests.
Rows marked **Optional** describe additional inputs or models that the scripts support.
Sample counts refer to the selected test sets.
Repeated requests can use the same sample.

The [Bodhan OCR and ASR datasets](bodhan.md) require a Hugging Face account with read access.

## LLM

### Models

| Model | Role | Use |
| --- | --- | --- |
| [Google Gemma 4 31B IT, QAT W4A16](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct) | Default | Run tutoring sessions and short chat requests with the [`gemma31b-w4` target](../../config/llm_targets.yaml). |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Control | Check throughput and GPU stability on one [Intel B70](../reports/intel-b70/README.md). |
| Gemma 4 31B IT ([FP8 block](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block), [BF16](https://huggingface.co/google/gemma-4-31B-it)) | Optional | Serve on two GPUs with [`gemma31b-tp2`](../../scripts/serve_llm.sh). |
| Gemma 4 26B-A4B IT ([FP8 dynamic](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic), [BF16](https://huggingface.co/google/gemma-4-26B-A4B-it)) | Optional | Select the weights with [`gemma26b-a4b-fp8` and `BF16`](../../scripts/serve_llm.sh). |

### Datasets

| Dataset or workload | Test inputs | Purpose |
| --- | --- | --- |
| [ShareGPT V3](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered) | `ShareGPT_V3_unfiltered_cleaned_split.json` | Measure throughput and latency for independent chat requests. |
| [Socratic tutoring sessions](../../bench/workloads/llm/sessions.py) | Simulated students share a system prompt and keep separate conversation histories. | Measure response time and cache use as conversations grow. |
| [SocraticBench replay](../workloads/llm.md#replay-socraticbench-conversations) | 130 recorded conversations with 1,905 teacher replies. | **Optional** compare next replies with the same history and measure latency. |
| [Random prompts](../../bench/workloads/llm/standard.py) | 1,024 input tokens and 128 output tokens by default | **Optional** fixed-length load test. |

## OCR

### Models

| Model | Role | Use |
| --- | --- | --- |
| [Bodhan IndicOCR](https://huggingface.co/bodhan-ai/indic-ocr) | Page parser | Detect page layout, recognize text and produce [Markdown and text block coordinates](../workloads/ocr.md). |

### Datasets

| Dataset | Test inputs | Purpose |
| --- | --- | --- |
| [Bodhan Indic OCR Sample Data](https://huggingface.co/datasets/bodhan-ai/indic-ocr-sample-data) | 500 printed pages in 22 languages and 550 handwritten pages in 11 languages | Measure full-page accuracy on the [99-page pilot and the full set](bodhan.md). |
| [NayanaOCRBench Natural](https://huggingface.co/datasets/Cognitive-Lab/NayanaOCRBench_Natural) | 10 Hindi and 10 Kannada pages in the pilot, plus 10 new pages per language | Test layout, reading order, recognition and page throughput. |
| [Sarvam Indic OCR Bench](https://huggingface.co/datasets/sarvamai/indic-ocr-bench) | 51 Hindi and 51 Kannada text blocks | Compare decoders on isolated text blocks. |
| [OmniDocBench](https://huggingface.co/datasets/opendatalab/OmniDocBench) | 20 English pages in the [A100 tests](../reports/cdac-a100/README.md) | Measure page latency, throughput and character errors. |
| [DrawEduMath](https://huggingface.co/datasets/Heffernan-WPI-Lab/DrawEduMath) | Handwritten math answers from students | **Optional** handwriting input for [page tests](../../bench/datasets/public.py). |
| Wikisource ([Hindi](https://hi.wikisource.org/), [Kannada](https://kn.wikisource.org/)) | Scanned pages with proofread text | **Optional** reference text for [OCR scoring](../../bench/datasets/public.py). |
| [Generated practice sheets](../../bench/workloads/ocr/placeholders.py) | Typed English exercises | **Optional** smoke test when page scans are unavailable. |

## TTS

### Models

| Model | Role | Use |
| --- | --- | --- |
| [Bodhan Indic-Speak](https://huggingface.co/bodhan-ai/indic-speak) | Speech generator | Generate speech tokens from text. |
| [SNAC 24 kHz](https://huggingface.co/hubertsiuzdak/snac_24khz) and [Vocos](../../bench/workloads/tts/waveform.py) | Audio decoder | Convert speech tokens to audio with the Vocos weights from Indic-Speak. |
| [Bodhan Indic-Transcribe-Core](https://huggingface.co/bodhan-ai/indic-transcribe-core) | Intelligibility check | [Transcribe generated audio](../../bench/workloads/tts/intelligibility.py) and compare it with the input text. |

### Datasets

| Dataset or prompt set | Test inputs | Purpose |
| --- | --- | --- |
| [Tutoring prompts](../../bench/workloads/tts/texts.py) | 12 prompts in Hindi, English and Kannada, including one mixed Hindi-English prompt | Measure startup delay, playback stalls and speech intelligibility. |
| [Sarvam TTS General Benchmark](https://huggingface.co/datasets/sarvamai/tts-general-benchmark) | The [pilot](../workloads/tts.md) selected 40 prompts each in Hindi, English and Kannada. | Test different text lengths and use cases in a partially completed pilot. |
| [Seed 1004 regression set](../../config/tts/seed1004-regression.jsonl) | Five tutoring prompts in a fixed order | Check whether generation reaches the token limit again with the same seeds. |
| [Tutoring challenge](../../config/tts/tutoring-challenge.jsonl) | Six prompts in Hindi, English and Kannada | **Optional** checks for names, quantities, units and language changes. |
| [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r) | Hindi and Kannada recordings with transcripts | **Optional** check of transcription errors on human speech. |

## ASR

### Models

| Model | Role | Use |
| --- | --- | --- |
| [Bodhan Indic-Transcribe-Core](https://huggingface.co/bodhan-ai/indic-transcribe-core) | Speech recognizer | Measure [transcription accuracy](../workloads/asr.md), latency and throughput. |

### Datasets

| Dataset | Test inputs | Purpose |
| --- | --- | --- |
| [Bodhan ASR Eval 500](https://huggingface.co/datasets/bodhan-ai/asr-eval-500) | 500 recordings across 23 language codes from DiarBench, FLEURS, Lahaja, MUCS and Svarah | Measure [word and character errors](bodhan.md) on full recordings. |
| [Pratham ReadNet](https://huggingface.co/datasets/PrathamOrgAI/ReadNet) | Children reading in Hindi and Marathi | Measure latency and throughput on children's speech. |
| [Google FLEURS](https://huggingface.co/datasets/google/fleurs) | Adults reading in Hindi and Kannada | Measure latency and throughput on adult speech. |
| [VoiceArena Monsoon ASR](https://huggingface.co/datasets/VoiceArena/MonsoonASR-Open-ASR-leaderboard-hi-IN) | 753 conversational Hindi recordings | Measure transcription accuracy on conversational speech. |
| [VoiceArena Entity ASR](https://huggingface.co/datasets/VoiceArena/Entity_ASR_Dataset) | 117 eligible Indian-accented English recordings | Check whether the transcript preserves named entities. |
| [Generated tutoring audio](../../scripts/run_all.sh) | Indic-Speak recordings of the tutoring prompts | **Optional** fallback when the public audio manifest is missing. |

The [hardware comparison](../reports/comparison/README.md) used 298 clips from ReadNet and FLEURS combined.
