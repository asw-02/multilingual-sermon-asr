"""Build a distributable source ZIP using a positive file list."""
from zipfile import ZIP_DEFLATED, ZipFile

from .speech import ROOT

FILES = [
    "sermon/exchange.py", "sermon/embeddings.py", "sermon/check_embedding.py", "sermon/website_export.py",
    "docs/church-site/PC-HANDOFF.md", "docs/church-site/README.md", "docs/church-site/json-contract.md",
    "docs/church-site/exchange-v1.schema.json", "docs/church-site/examples/sermon.json",
    "docs/church-site/examples/songs-request.json", "docs/church-site/examples/songs-result.json",
    "tests/test_exchange.py",
    "indic/alignment.py", "indic/v11_worker.py", "sermon/tamil.py", "tests/test_v11.py",
    "setup_v11.py", "docs/v11-offline.png",
    "sermon/voices.py", "sermon/reading.py", "tests/test_reading.py",
    "sermon/routing.py", "sermon/sentences.py", "sermon/vocabulary.json", "tests/test_context.py",
    ".gitignore",
    "README.md",
    "SermonArchive.cmd",
    "Setup.ps1",
    "Start-Archive.ps1",
    "app.py",
    "compose.gpu.yaml",
    "compose.yaml",
    "docs/live-captions.md",
    "docs/screenshots/export.png",
    "docs/screenshots/overview.png",
    "docs/screenshots/parallel.png",
    "docs/screenshots/transcript.png",
    "docs/screenshots/upload.png",
    "docs/timeline.svg",
    "indic/Dockerfile",
    "indic/worker.py",
    "requirements-sermon.txt",
    "requirements.txt",
    "sermon/__init__.py",
    "sermon/analysis.py",
    "sermon/books.json",
    "sermon/evaluate.py",
    "sermon/export.py",
    "sermon/numbers.py",
    "sermon/package.py",
    "sermon/punctuation.py",
    "sermon/server.py",
    "sermon/setup_models.py",
    "sermon/speech.py",
    "sermon/translate.py",
    "sermon/web/app.js",
    "sermon/web/index.html",
    "sermon/web/style.css",
    "static/app.js",
    "static/index.html",
    "static/style.css",
    "static/transcription.css",
    "static/transcription.html",
    "static/transcription.js",
    "tests/test_app.py",
    "tests/test_distribution.py",
    "tests/test_sermon.py",
]


if __name__ == "__main__":
    with ZipFile(ROOT / "sermon-archive.zip", "w", ZIP_DEFLATED) as bundle:
        for path in FILES:
            bundle.write(ROOT / path, "sermon-archive/" + path)
