# Local website export

[PC setup and pilot checklist in German](PC-HANDOFF.md)

In the running archive use **Export → Website export** on a reviewed V3 job. For a song request use **Process a website song request** on the home page. Start the server with the approved model digest in its environment. Both actions use the same local worker and file contract as the commands below.

The archive can now create a reviewed sermon file and process a song request from a compatible website. Both commands run on the archive PC. They write a new file without uploading it. Keep exports and song requests outside the repository. The website integration is being developed separately.

Use the archive Python environment and update its dependencies with `python -m pip install -r requirements-sermon.txt`. Start the existing local Ollama service. If necessary install the additional embedding model once. The existing chat model is used for summaries.

```powershell
docker compose exec -T qwen ollama pull qwen3-embedding:8b
$models = (Invoke-RestMethod 'http://127.0.0.1:11438/api/tags').models
$models | Where-Object name -eq 'qwen3-embedding:8b' | Select-Object name,digest
```

Agree on the exact 64-character model digest with the website operator. Set `LOCAL_EMBEDDING_WEIGHTS_SHA256` to that value without a `sha256:` prefix on both sides. A mismatch stops the export. For an existing local service use `SERMON_OLLAMA` as described in the [installation guide](../../README.md). Only loopback addresses are accepted. No model is downloaded by the exporter.

## Reviewed sermon

Finish a V3 archive job. Check names, timing, uncertain or overlapping speech, inferred Bible references and both summaries against the recording. Finish editing before exporting. Use the job directory containing `source.*`, `status.json` and `result.json`. Substitute actual paths in these examples.

```powershell
python -m sermon.website_export sermon .sermons/JOB_ID ../sermon.json --reviewed
```

The original audio file must match the one on the website byte for byte. The export keeps both spoken languages in chronological order. Edited lines or unreliable word starts retain segment timing. Stale summaries must be reviewed or regenerated in the archive. This first version exports no chapters. It does not expose speakers, internal alternatives, raw text or local paths.

## Songs

```powershell
python -m sermon.website_export songs ../songs-request.json ../songs-result.json
```

The command checks the request before embedding any text. The output contains only identifiers, hashes, the profile and vectors. Interrupted jobs can reuse valid vectors from `.sermons/.embeddings/` on the next run. Keep this private cache with the local archive.

See the [shared v1 contract](json-contract.md) and [schema](exchange-v1.schema.json). The synthetic [sermon](examples/sermon.json), [request](examples/songs-request.json) and [result](examples/songs-result.json) use a test-only zero digest. Run `python -m pytest -q tests/test_exchange.py` to test without an installed model.
