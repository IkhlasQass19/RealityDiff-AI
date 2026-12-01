"""Provision the three exact local checkpoints used in the RealityDiff learned benchmark.

Run from the project root. Requires only Python 3.11+ and about 0.92 GiB of free
disk space. Checkpoint licenses and upstream model cards are in docs/MODELS.md.
"""

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Checkpoint:
    name: str
    filename: str
    url: str
    size: int
    sha256: str


CHECKPOINTS = (
    Checkpoint("yolo", "yolo11n.pt",
               "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
               5613764, "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
    Checkpoint("sam", "sam_vit_b_01ec64.pth",
               "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
               375042383, "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"),
    Checkpoint("clip", "open_clip_model.safetensors",
               "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/resolve/"
               "1a25a446712ba5ee05982a381eed697ef9b435cf/open_clip_model.safetensors",
               605143316, "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"),
)


def verify(path, checkpoint):
    if path.stat().st_size != checkpoint.size:
        raise ValueError(f"{path} has an unexpected byte length. Move the file aside before retrying.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != checkpoint.sha256:
        raise ValueError(f"{path} failed SHA-256 verification. Move the file aside before retrying.")


def provision(directory, checkpoint, verify_only=False):
    path = directory / checkpoint.filename
    if path.exists() or verify_only:
        verify(path, checkpoint)
        return "verified"

    request = Request(checkpoint.url, headers={"User-Agent": "RealityDiff-Model-Provisioner/1"})
    with tempfile.NamedTemporaryFile(dir=directory, prefix=f".{path.name}.", delete=False) as output:
        temp = Path(output.name)
    try:
        size = 0
        digest = hashlib.sha256()
        with urlopen(request, timeout=90) as stream, temp.open("wb") as output:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if size > checkpoint.size:
                    raise ValueError(f"Download exceeds the expected byte length for {path.name}.")
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if size != checkpoint.size or digest.hexdigest() != checkpoint.sha256:
            raise ValueError(f"Downloaded {path.name} failed size or SHA-256 verification.")
        # Public checkpoints may be mounted read-only by a different container UID.
        temp.chmod(0o644)
        # Publish atomically without clobbering a pre-existing file, even if a
        # second process populated this destination while we were downloading.
        try:
            os.link(temp, path)
        except FileExistsError:
            verify(path, checkpoint)
            return "verified"
        return "downloaded"
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("weights"), help="Checkpoint directory")
    parser.add_argument("--only", nargs="+", choices=[c.name for c in CHECKPOINTS], help="Selected checkpoints")
    parser.add_argument("--verify-only", action="store_true", help="Validate existing files without network access")
    args = parser.parse_args()
    try:
        if not args.verify_only:
            args.directory.mkdir(parents=True, exist_ok=True)
        for checkpoint in CHECKPOINTS:
            if not args.only or checkpoint.name in args.only:
                result = provision(args.directory, checkpoint, args.verify_only)
                print(f"{result} {checkpoint.filename}  sha256={checkpoint.sha256}", flush=True)
    except (OSError, ValueError, URLError) as exc:
        print(f"Model provisioning failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
