from pathlib import Path
import re
import xml.etree.ElementTree as ET

from sermon.package import FILES, ROOT


def test_source_bundle_includes_documentation_and_excludes_local_data():
    assert len(set(FILES)) == len(FILES)
    for name in FILES:
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT) and path.is_file()
        assert not any(part in {".models", ".sermons", ".env", "data"} for part in Path(name).parts)
        assert path.suffix not in {".mp3", ".wav", ".nemo", ".pt", ".jsonl", ".zip"}
        if path.suffix == ".md":
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if link.startswith(("#", "https://", "http://")):
                    continue
                target = (path.parent / link.split("#")[0]).resolve()
                assert target.relative_to(ROOT).as_posix() in FILES
    ET.parse(ROOT / "docs/timeline.svg")
