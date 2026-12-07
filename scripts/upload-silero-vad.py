#!/usr/bin/env python3
"""Upload a converted Silero VAD model to an owner's whisper-vad repository."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local model file")
    parser.add_argument("--name", help="Destination filename (default: local filename)")
    parser.add_argument("--owner", default="ggml-org", help="HF organization or user (default: ggml-org)")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model file not found: {args.model}")

    result = HfApi().upload_file(
        path_or_fileobj=str(args.model),
        path_in_repo=args.name or args.model.name,
        repo_id=f"{args.owner}/whisper-vad",
        repo_type="model",
        revision="main",
    )
    print(result)


if __name__ == "__main__":
    main()
