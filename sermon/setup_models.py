"""Online bootstrap. Inference itself runs with local files only."""
import argparse
import hashlib
import shutil
from pathlib import Path
from faster_whisper.utils import download_model
from huggingface_hub import hf_hub_download, snapshot_download
from .speech import MODELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indic",action="store_true",help="Download Cadence-Fast for a custom .nemo checkpoint")
    parser.add_argument("--parakeet",action="store_true",help="Parakeet TDT 0.6B v3 (INT8 ONNX)")
    parser.add_argument("--no-parakeet",dest="parakeet",action="store_false",
                        help="Skip the German model and use Whisper")
    parser.set_defaults(parakeet=True)
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    for model in ["small","large-v3"]:
        if not any((MODELS/f"models--Systran--faster-whisper-{model}/snapshots").glob("*/model.bin")):
            download_model(model)
    path=MODELS/"wespeaker.onnx"
    if not path.exists():
        src=Path(hf_hub_download("Alkd/speaker-embedding-onnx","model.onnx"))
        if hashlib.sha256(src.read_bytes()).hexdigest()!="fe9ad5d8200b998ab627916b27e792f03f72b514867f8f60c79fff98fda6e395":
            raise ValueError("WeSpeaker checksum mismatch. Verify the source before use.")
        shutil.copyfile(src,path)
    if args.parakeet:
        try:
            snapshot_download("istupakov/parakeet-tdt-0.6b-v3-onnx",
                              revision="12905fe4f1766394867ef901b8ef4673a1f4fe2b",
                              local_dir=MODELS/"parakeet-v3",
                              allow_patterns=["config.json","vocab.txt","nemo128.onnx","*.int8.onnx"])
        except OSError as exc:
            print(f"Parakeet download failed ({exc}). Whisper remains available.")
    if args.indic:
        snapshot_download("ai4bharat/Cadence-Fast",revision="8971c5011e4fba5dcfbcac52744587d7da605534",
                          local_dir=MODELS/"cadence-models"/"Cadence-Fast",
                          allow_patterns=["*.json","*.safetensors"])


if __name__=="__main__":
    main()
