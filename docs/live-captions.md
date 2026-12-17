# Live captions for Tamil speech

This optional CPU prototype takes microphone input from one speaker and sends Tamil captions and translations to connected browser clients. Use [Sermon Archive](../README.md) for recordings that already contain a German interpreter.

## Start a session

Use the archive virtual environment or install `requirements.txt` in a separate Python 3.11 environment.

```sh
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

1. Open [Live captions](http://127.0.0.1:8000) in a browser. Choose a speech recognition model and an NLLB translation model. Start with Whisper Small and Distilled 600M for a CPU trial.
2. Select **Load models**. First use downloads weights and converts NLLB to CTranslate2 INT8. Allow time and disk space for conversion.
3. Choose German, English or Spanish as the caption language. Select **Start microphone**, grant permission and speak in Tamil. A second tab can follow the same session in a different language.
4. Stop the microphone and wait for queued captions before switching models. Changes apply to everyone in the session.

Keep the prototype on localhost. It has no access controls for different users. Browsers require a secure context for microphone access. Slow inference can drop queued audio.

## Optional models

The [Tamil file transcription page](http://127.0.0.1:8000/transcription) accepts recordings up to 500 MB and requires a custom model. For IndicConformer, build the [worker](../README.md#use-a-custom-tamil-checkpoint) and set `INDIC_CHECKPOINT` to the absolute path of your checkpoint. For Whisper, put the exported CTranslate2 model in `.models/whisper-large-v3-predigt-int8/`. This folder name is retained for existing installations.

To prepare [NLLB-200 distilled 1.3B](https://huggingface.co/facebook/nllb-200-distilled-1.3B) for the archive's optional German-to-Tamil summary translation, run the following command while online.

```sh
python -c "from app import Models; Models.load_nllb('nllb-200-distilled-1.3B')"
```

Set `SERMON_TRANSLATOR=nllb` before starting the archive. If the converted model is absent, Qwen3 handles translation. Review NLLB's research use and license terms on its model card.
