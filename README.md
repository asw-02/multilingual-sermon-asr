# Multilingual Sermon ASR

Transcribe a Tamil sermon and its live German interpretation from a single recording. The local web app produces a searchable transcript, Bible references linked to the audio, and a short summary in each language.

[Screenshots](#screenshots) · [Windows setup](#windows) · [Linux setup](#linux) · [Live captions](docs/live-captions.md)

## Why split the recording?

A preacher speaks in Tamil. An interpreter repeats the message in German, sometimes before the room falls silent. A single language setting can turn an entire reply into the wrong words. Cutting only at pauses can leave two languages in the same clip.

![Illustration of alternating Tamil speech and German interpretation on one timeline](docs/timeline.svg)

The archive estimates who is speaking and which language they use. It keeps both versions in chronological order so you can listen to a difficult passage and compare the two accounts.

## Screenshots

These screenshots show the running app with a fictional sermon, *The Good Shepherd*. The transcript and summaries are illustrative examples. Select any image to open it at full size.

In **Overview**, select a timestamp next to a Bible reference to hear the passage. For example, Psalm 23:1 appears in Tamil at 00:12 and in German at 00:19. You can edit the topic and summary in both languages.

[![Sermon overview with a two-color language timeline, two Bible references and side-by-side Tamil and German summaries](docs/screenshots/overview.png)](docs/screenshots/overview.png)

| Upload and archive | Transcript | Export |
| --- | --- | --- |
| [![Drop an audio file or reopen a saved recording](docs/screenshots/upload.png)](docs/screenshots/upload.png) | [![Tamil and German transcript with the Tamil passage at 00:12 highlighted](docs/screenshots/transcript.png)](docs/screenshots/transcript.png) | [![Download options for the sermon, structured data and subtitles](docs/screenshots/export.png)](docs/screenshots/export.png) |
| Drop a file into the browser or open a saved recording. | Search, filter by language, compare raw text or show segments marked **Needs review**. | Download Markdown, JSON, text or SRT subtitles. Use **Print / PDF** for a printable copy. |

The interface is in English. The archive currently supports Tamil and German. The optional [microphone app](docs/live-captions.md) handles live Tamil input separately.

## Architecture

```mermaid
flowchart TD
    A["Recording · FFmpeg · 16 kHz mono"] --> B["Silero voice activity detection"]
    B --> C["Whisper Small language scores"]
    C --> D["WeSpeaker voice matching and boundary checks"]
    D -->|Tamil with checkpoint| E["IndicConformer CTC"]
    E --> F["Cadence-Fast punctuation"]
    D -->|German or Tamil fallback| G["faster-whisper Large v3"]
    F --> H["Timestamped bilingual transcript"]
    G --> H
    H --> I["Bible reference parser and verse checks"]
    H --> J["Qwen3 14B via local Ollama"]
    I --> K["Sermon Archive · review and export"]
    J --> K
    H --> K
```

**Language and speaker matching.** Each language needs at least two clear examples of two seconds or more to form a voice profile. If the voices are sufficiently distinct, 1.5-second windows spaced at most 0.6 seconds apart help locate speaker changes. The pipeline moves each cut to a nearby quiet point and scores the resulting segments again. Without reliable profiles it uses language scores alone. A strong language prediction can override a conflicting voice match and trigger a review flag.

**Transcription.** The default setup uses Whisper for both languages. If you supply a Tamil IndicConformer checkpoint, the application sends Tamil segments to a local NeMo worker. Cadence-Fast inserts punctuation at existing word boundaries. Raw output stays available for comparison.

**References and summaries.** A separate parser matches book names, digits and spoken numbers in both languages. [Chapter and verse limits](sermon/books.json) cover 66 books using Schlachter 2000 numbering. Qwen3 takes notes from both transcripts, consolidates repeated ideas into a German summary and translates the title and summary into Tamil.

### What to review

Speaker labels A and B apply only within a recording. Overlap, music, short interjections, additional speakers and code-switching can confuse the routing. The displayed score is the lowest Whisper language score in a merged segment. It is not a measured accuracy rate.

Check names, numbers, Bible references and summary details before sharing. Verse numbering varies by edition. The parser can miss allusions, and a valid verse number can still be wrong. Use the linked audio to verify it.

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

### Configuration

Set environment variables before launching the server.

| Variable | Default and purpose |
| --- | --- |
| `SERMON_OLLAMA` | `http://127.0.0.1:11438`. Set `http://127.0.0.1:11434` to use an existing local Ollama service. The Windows launcher then skips Compose. |
| `SERMON_QWEN` | `qwen3:14b-q4_K_M`. Pull any replacement in the same Ollama instance first. |
| `SERMON_GPU` | Set to `1` for NVIDIA-enabled Ollama on Windows. On Linux use `docker compose -f compose.yaml -f compose.gpu.yaml up -d qwen`. |
| `SERMON_DEVICE` | `cpu` or `cuda` for Whisper. CUDA needs compatible cuBLAS and cuDNN libraries. The Windows starter checks for local CUDA libraries. |
| `SERMON_LID`, `SERMON_WHISPER` | `small` and `large-v3`. Cache other faster-whisper models before offline use. |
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
