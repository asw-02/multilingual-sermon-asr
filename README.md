# Multilingual Sermon ASR

Transcribe a Tamil sermon and its live German interpretation from a single recording. The local web app produces a searchable transcript, Bible references linked to the audio, and a short summary in each language.

[Screenshots](#screenshots) · [Architecture](#architecture) · [Windows setup](#windows) · [Linux setup](#linux) · [Live captions](docs/live-captions.md)

## Why split the recording?

A preacher speaks in Tamil. An interpreter repeats the message in German, sometimes before the room falls silent. A single language setting can turn an entire reply into the wrong words. Cutting only at pauses can leave two languages in the same clip.

![Illustration of alternating Tamil speech and German interpretation on one timeline](docs/timeline.svg)

A single word on screen can have two causes. The audio may have been cut at the wrong speaker change, or the transcript may have a period in the middle of a sentence. The archive checks both boundaries separately. You can always return to the original timed segments.

## Screenshots

These screenshots show the running app with a fictional sermon, *The Good Shepherd*. The transcript and summaries are illustrative examples. Select any image to open it at full size.

In **Transcript → Parallel view**, Tamil appears on the left and German on the right. The app pairs nearby turns by time. An interpreter may condense several sentences into one reply, so use the timestamps to check the match.

[![Parallel view with timestamped Tamil and German turns from the fictional sermon](docs/screenshots/parallel.png)](docs/screenshots/parallel.png)

In **Overview**, select a timestamp next to a Bible reference to hear the passage. For example, Psalm 23:1 appears in Tamil at 00:12 and in German at 00:19. You can edit the topic and summary in both languages.

[![Sermon overview with a two-color language timeline, two Bible references and side-by-side Tamil and German summaries](docs/screenshots/overview.png)](docs/screenshots/overview.png)

| Upload and archive | Transcript | Export |
| --- | --- | --- |
| [![Drop an audio file or reopen a saved recording](docs/screenshots/upload.png)](docs/screenshots/upload.png) | [![Tamil and German transcript with the Tamil passage at 00:12 highlighted](docs/screenshots/transcript.png)](docs/screenshots/transcript.png) | [![Download options for the sermon, structured data and subtitles](docs/screenshots/export.png)](docs/screenshots/export.png) |
| Drop a file into the browser or open a saved recording. | Search, filter by language, compare raw text or show segments marked **Needs review**. | Download Markdown, JSON, text or SRT subtitles. Use **Print / PDF** for a printable copy. |

The interface is in English. The archive currently supports Tamil and German. The optional [microphone app](docs/live-captions.md) handles live Tamil input separately.

## Architecture

The V3 pipeline keeps separate records of the audio segments, the sentences and the reading paragraphs. A change to the reading layout leaves the original audio and ASR output available for review.

```mermaid
flowchart TD
    A["Recording · FFmpeg · 16 kHz mono"] --> B["Silero VAD · speech intervals"]
    B --> C["Whisper Small · language scores"]
    B --> D["WeSpeaker · voice embeddings"]
    C --> E["Group voices and refine speaker boundaries"]
    D --> E
    E --> F["Recheck language in context and group compatible clips"]
    F -->|Tamil V11 E3| V["ONNX Runtime · IndicConformer CTC"]
    V --> W["Sermon Only · KenLM 5-gram · Beam 50"]
    W --> J
    F -->|Tamil with checkpoint| G["IndicConformer CTC"]
    F -->|German fallback or Tamil fallback| H["faster-whisper Large v3"]
    F -->|German default| I["Parakeet TDT 0.6B v3"]
    G --> J["Second pass on selected clips · keep alternatives"]
    H --> J
    I --> J
    J --> K["Timed segments · optional Cadence-Fast for Tamil"]
    K --> L["Bible references with audio links"]
    K --> M["Sentences from word timestamps"]
    M --> N["Qwen3 14B · classify candidate boundaries"]
    N --> O["Validate joins and preserve source timestamps"]
    O --> P["Reading paragraphs and parallel view"]
    O --> Q["Qwen3 14B · German summary and Tamil translation"]
    L --> R["Local archive · review and export"]
    P --> R
    Q --> R
    M -->|Chronological subtitles| R
```

### 1. Find speaker and language changes

[WeSpeaker](sermon/voices.py) groups similar voices within the recording. A reader and a preacher can both speak Tamil and still have different speaker labels. Each cluster needs at least three similar clips. With multiple clusters, overlapping windows spaced up to 300 ms apart locate speaker changes. The pipeline moves cuts toward quiet points and checks the resulting clips again. With too few examples it falls back to language-specific profiles or language detection alone.

[Language routing](sermon/routing.py) checks weak predictions against up to 16 seconds of surrounding speech. Clear changes limit the context window. A sensitive second pass looks for quiet speech in gaps of at least 1.2 seconds. Compatible clips in the same language can form a turn up to 18 seconds long.

### 2. Transcribe each turn

| Language | Default | Optional |
| --- | --- | --- |
| Tamil | [V11 E3 Sermon Only](#offline-v11-e3-sermon-only) when installed | Whisper Large v3 or [IndicConformer CTC](#use-a-custom-tamil-checkpoint) with Cadence-Fast punctuation |
| German | [Parakeet TDT 0.6B v3](#german-speech-recognition) | Whisper Large v3 |

[The speech pipeline](sermon/speech.py) gives Whisper a small [sermon vocabulary](sermon/vocabulary.json) and recently mentioned names. For very short, uncertain or empty clips, it can repeat decoding with a quarter second of silence at each edge. If the first transcript has words, a differing second result appears as an alternative in **Details**. An empty first pass can be filled from the retry.

Cadence-Fast restores punctuation over up to 45 seconds of compatible Tamil speech. [Sentence splitting](sermon/sentences.py) uses approximate Whisper word times, Parakeet token times or IndicConformer CTC emissions. When timestamps are missing or a user edits the text, the app keeps the segment intact.

### 3. Build a readable transcript

[The sentence editor](sermon/reading.py) sends candidate boundaries from the same speaker and language to local Qwen3 14B. The model chooses whether to keep a break, join with a space or comma, or reconnect a hyphenated word. The app applies the changes, checks the character sequence and retains source IDs and timestamps. If a batch fails validation, unchecked lines stay separate.

| Transcript control | Use it to |
| --- | --- |
| **Reading view** | Read connected sentences. During rapid exchanges, each speaker gets a paragraph with links to the original turns. |
| **Parallel view** | Compare nearby Tamil and German passages side by side. |
| **Sentences** | Follow the chronological sentence boundaries used for subtitles. |
| **Details** | Check language scores, listen to short clips, inspect alternatives and correct text. |
| **Original (raw text)** | Inspect the original ASR output before later punctuation and edits. |

Markdown and plain text use reading paragraphs. SRT keeps chronological sentence timing. JSON includes all views and the underlying decisions. A link ending in `#JOB_ID@78` opens the transcript at 78 seconds. Upload an older recording again to process it with V3. Its earlier archive entry remains available for comparison.

### 4. Check references and summarize

[The reference parser](sermon/analysis.py) matches Bible book names and spoken numbers in both languages. It checks [chapter and verse limits](sermon/books.json) for 66 books using Schlachter 2000 numbering. The overview lists references before the topic and summaries. Qwen3 takes notes from both languages, writes a German summary and translates it into Tamil. The optional NLLB translator can handle the Tamil step.

Before sharing, check the linked audio for names, numbers and Bible references. Speaker labels are local to the recording. Overlap, music and short interjections can still cause mistakes. The displayed score is the lowest Whisper language score in a merged segment. It does not measure transcript accuracy. Editing a segment refreshes references and flags the existing summary for review.

## Website exchange

[PC setup, local model verification and pilot handoff in German](docs/church-site/PC-HANDOFF.md)

After review, you can [export a V3 archive job or process a song batch](docs/church-site/README.md)
with a local embedding model. This optional command leaves the existing archive and downloads unchanged.

## Installation

Use 64-bit Python 3.11, FFmpeg on your PATH, and Docker with the Compose plugin. On Windows, start Docker Desktop with Linux containers. Allow roughly 40 GB of free space for downloads and images, more for optional models. CPU processing can take a long time. A compatible NVIDIA GPU is optional.

Setup downloads packages, images and weights. Once installed, the archive uses local models without an API key. Python runs the web app, Docker runs Ollama and, optionally, the IndicConformer worker.

```sh
git clone https://github.com/asw-02/multilingual-sermon-asr.git
cd multilingual-sermon-asr
```

### Windows

Run these commands in PowerShell with the Python launcher (`py`) installed.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Setup.ps1
.\SermonArchive.cmd
```

The launcher opens [Sermon Archive](http://127.0.0.1:8765). For later sessions, start Docker Desktop and double-click `SermonArchive.cmd`.

### Linux

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-sermon.txt
python -m sermon.setup_models
docker compose up -d qwen
docker compose exec -T qwen ollama pull qwen3:14b-q4_K_M
HF_HUB_OFFLINE=1 python -m uvicorn sermon.server:app --host 127.0.0.1 --port 8765
```

Open [Sermon Archive](http://127.0.0.1:8765) and drop in an MP3, WAV, FLAC, M4A, OGG, AAC, Opus or WebM file. The limits are 512 MB and three hours per recording. Run a single server worker. Recordings are processed one at a time.

### Offline V11 E3 Sermon Only

[Request access](https://huggingface.co/Asw02/SriLankanTamilChristianSermon-ASR) · [Browser demo](https://huggingface.co/spaces/Asw02/SriLankanTamilChristianSermon-ASR) · [Training and scoring](https://github.com/asw-02/tamil-asr-finetuning) · [Archive app](https://github.com/asw-02/multilingual-sermon-asr)

![Offline recognition with ONNX Runtime, Tamil CTC and the fixed KenLM sermon decoder](docs/v11-offline.png)

After manual approval, activate a Python 3.11 environment in the repository root. Sign in with the approved Hugging Face account. Keep your read token outside the project. Run the installer once with network access before setting offline mode.

```sh
python -m pip install "huggingface_hub>=1,<3"
hf auth login
python setup_v11.py
python -m pip install -r .models/indic-v11-sermon/requirements.txt
python -X utf8 .models/indic-v11-sermon/transcribe.py sermon.mp3 -o sermon.txt
```

The installer fetches the pinned ONNX export, tokenizer, KenLM 5-gram, Python decoder, scripts and license files. It checks SHA-256 and skips verified files. No NeMo checkpoint or compiler is required. Use a separate directory for older Auto models. The decoder uses beam width 50, LM weight 0.7 and insertion bonus 1.8 on every Tamil segment.

The [demo](https://huggingface.co/spaces/Asw02/SriLankanTamilChristianSermon-ASR) processes 1–60 seconds locally, up to 15 MB. Above 30 seconds it splits at quiet points. For a direct comparison, use the same mono 16 kHz PCM16 WAV of 1–30 seconds and run `python -X utf8 .models/indic-v11-sermon/inference.py clip.wav`. Compare the raw text before punctuation. Long recordings can differ because the archive, browser and command line choose boundaries differently.

Restart the archive after installation. Choose **V11 E3 · Sermon Only** for Tamil. The archive prefers the installed V11 backend unless overridden by an explicit checkpoint or `SERMON_TAMIL`. Without V11 it uses a configured checkpoint or Whisper. Set `SERMON_V11_DIR` to install and load a different folder. Adjust the script paths above to match. The archive reads the selected model per upload and keeps previous transcripts intact. The optional live captions app is independent.

### Use a custom Tamil checkpoint

Place a trusted Tamil IndicConformer CTC checkpoint at `.models/indic-v8.nemo` or set `INDIC_CHECKPOINT` to its absolute path on the host. Docker must be able to read the file. The default Whisper setup works without this file. To create your own checkpoint, see [Tamil ASR Fine-Tuning](https://github.com/asw-02/tamil-asr-finetuning).

On Windows, run setup with the extra switch and restart the app.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Setup.ps1 -Indic
.\SermonArchive.cmd
```

On Linux, use the active virtual environment and restart the server after these steps.

```sh
docker build -t sermon-indicconformer:local indic
python -m sermon.setup_models --indic
```

### German speech recognition

Setup installs [Parakeet TDT 0.6B v3](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) by default. It runs locally on CPU using INT8 ONNX. To upgrade an existing installation, run the following in the activated environment and restart the archive.

```powershell
python -m pip install -r requirements-sermon.txt
python -m sermon.setup_models
```

Whisper Large v3 takes over when Parakeet is missing or fails to load. A decoder error switches the remaining German segments to Whisper. An empty result after a padded retry uses Whisper for that segment only. The archive records runtime fallbacks in the result. Select Whisper at upload or set `SERMON_GERMAN=whisper` to prefer it. Use `--no-parakeet` to skip the download. Whisper still checks language and provides the Tamil fallback.

### Configuration

Set environment variables before launching the server.

| Variable | Default and purpose |
| --- | --- |
| `SERMON_OLLAMA` | `http://127.0.0.1:11438`. Set `http://127.0.0.1:11434` to use an existing local Ollama service. The Windows launcher then skips Compose. |
| `SERMON_QWEN` | `qwen3:14b-q4_K_M`. Pull any replacement in the same Ollama instance first. |
| `SERMON_GPU` | Set to `1` for NVIDIA-enabled Ollama on Windows. On Linux use `docker compose -f compose.yaml -f compose.gpu.yaml up -d qwen`. |
| `SERMON_DEVICE` | `cpu` or `cuda` for Whisper. CUDA needs compatible cuBLAS and cuDNN libraries. The Windows starter checks for local CUDA libraries. |
| `SERMON_LID`, `SERMON_WHISPER` | `small` and `large-v3`. Cache other faster-whisper models before offline use. |
| `SERMON_GERMAN` | `parakeet` (default when available) or `whisper`. |
| `SERMON_VOCAB` | Set to `0` to disable the Whisper sermon prompt and vocabulary hints. |
| `SERMON_CONTEXT` | Local Ollama context in tokens. Defaults to 4096. |
| `SERMON_QWEN_CPU` | Set to `1` to run Qwen on CPU if GPU resources are limited. Whisper keeps its own device setting. |
| `SERMON_TRANSLATOR` | `qwen`. Set `nllb` to use the locally converted NLLB 1.3B model for Tamil summaries. See [model setup](docs/live-captions.md). |

### Storage and recovery

- The app stores unencrypted source audio and results under `.sermons/`. Keep the server on localhost. It has no user authentication. Deleting a recording in the app removes its audio and results.
- If the summary fails, the transcript remains available. Check `docker compose exec -T qwen ollama list`, then choose **Generate summary**. An interrupted transcription requires a new upload.
- Stop the server with Ctrl+C and stop Ollama with `docker compose stop`. The Docker volume retains the downloaded model.
- Check the terms for each model and dataset before distributing weights or data.

## Tests and distribution

Run the tests and build a source ZIP from the archive virtual environment.

```sh
python -m pytest -q
python -m sermon.package
```

The tests use synthetic fixtures and mocked inference. The packaging command builds `sermon-archive.zip` from an explicit list of application files. Share the ZIP or the repository URL. Each installation downloads its own models.

## Evaluating language routing

Compare two archive jobs for the same recording. The evaluator checks the audio hashes. Supply an existing Tamil alignment directory with `candidate.jsonl` containing `word_spans` triples in milliseconds and `transcript.jsonl` containing `start_ms` and `end_ms`. Replace the example directories with your own paths.

```sh
python -m sermon.evaluate .sermons/OLD_ID .sermons/NEW_ID ./alignment --probes .models/control.npz
```

The optional probes file caches Whisper Large v3 language scores on fixed two-second windows. Use a different cache path for every recording. The report counts seconds assigned to Tamil, German or neither. High-confidence German probes outside aligned Tamil passages are a diagnostic proxy. Measure accuracy on manually labeled held-out audio before drawing conclusions about other recordings.

For a corrected Tamil reference, install `rapidfuzz` and add `--text` to the evaluation command. Each usable line in `transcript.jsonl` needs a `text` field. The evaluator skips reference lines with a rejection reason and compares the remaining text to the full Tamil transcript. It counts single-word entries separately for raw segments, sentences, edited lines and reading paragraphs. Compare `ta_text` and `reading_ta` to isolate the effect of the boundary editor. The report also counts joins, second passes and alternatives. The sentence-ending F1 score checks whether a period, question mark or exclamation mark follows an exactly matched word after alignment. It does not distinguish the three marks. Unmatched words count toward word error rate and are excluded from this punctuation score. The matched words can differ between runs.
