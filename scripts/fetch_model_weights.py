"""Download the two upstream checkpoints for a source checkout on Windows."""

from hashlib import file_digest
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "results/model_library/seren_v3_original/deploy/model/weights"
SOURCES = (
    (
        "chronos2_dc9f1b73592b/model.safetensors",
        "https://huggingface.co/amazon/chronos-2/resolve/29ec3766d36d6f73f0696f85560a422f50e8498c/model.safetensors",
        477_930_472,
        "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
    ),
    (
        "tirex2_4894fc5cf604/model.ckpt",
        "https://huggingface.co/NX-AI/TiRex-2/resolve/30788a311699acba7e6393ad9700ea7b7cb9bb2d/model.ckpt",
        380_613_375,
        "184b160ffbe4c01a26beeba14015ff3507c7497e1f3577114187bbc1d19fcac1",
    ),
)


def matches(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest() == digest


def download(relative, url, size, digest):
    path = WEIGHTS / relative
    if matches(path, size, digest):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".part")
    if not matches(pending, size, digest):
        command = ["curl.exe", "--fail", "--location", "--continue-at", "-", "--connect-timeout", "20"]
        for attempt in range(3):
            if pending.is_file() and pending.stat().st_size >= size:
                pending.unlink()
            outcome = subprocess.run([*command, "--output", str(pending), url])
            if outcome.returncode == 0 and matches(pending, size, digest):
                break
        else:
            raise SystemExit(f"Download incomplete or SHA-256 failed: {path.name}. Run this command again to resume.")
    pending.replace(path)
    print(f"Verified {path.name}")


if __name__ == "__main__":
    for source in SOURCES:
        download(*source)
