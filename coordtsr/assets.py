"""Download the public upstream files needed for offline text encoding."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile

from huggingface_hub import hf_hub_download

BIOMEDCLIP = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDBERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
CLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BERT_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    out = args.destination
    out.mkdir(parents=True, exist_ok=False)
    names = ("open_clip_config.json", "open_clip_pytorch_model.bin", "tokenizer.json",
             "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
    for name in names:
        copyfile(hf_hub_download(BIOMEDCLIP, name, revision=CLIP_REVISION), out / name)
    (out / "text_architecture").mkdir()
    copyfile(hf_hub_download(BIOMEDBERT, "config.json", revision=BERT_REVISION),
             out / "text_architecture" / "config.json")


if __name__ == "__main__":
    main()
