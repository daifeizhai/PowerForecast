"""Install the verified Windows x64 CPU wheel, resuming interrupted downloads."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from http.client import HTTPException
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import Request, urlopen


VERSION = "2.8.0+cpu"
WHEEL = "torch-2.8.0+cpu-cp312-cp312-win_amd64.whl"
URL = "https://download.pytorch.org/whl/cpu/" + WHEEL.replace("+", "%2B")
SIZE = 619_352_539
SHA256 = "2be20b2c05a0cce10430cc25f32b689259640d273232b2de357c35729132256d"
CHUNK_SIZE = 32 * 1024 * 1024


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def fetch_part(cache, start):
    end = min(start + CHUNK_SIZE, SIZE) - 1
    length = end - start + 1
    path = cache / f"{start:012d}.part"
    if path.is_file() and path.stat().st_size == length:
        return path
    request = Request(URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    for attempt in range(3):
        temp = None
        try:
            with urlopen(request, timeout=45) as response:
                expected = f"bytes {start}-{end}/{SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"Unexpected response for bytes {start}-{end}.")
                with NamedTemporaryFile(dir=cache, delete=False) as file:
                    temp = Path(file.name)
                    received = 0
                    while chunk := response.read(1024 * 1024):
                        received += len(chunk)
                        if received > length:
                            raise OSError("More bytes than requested.")
                        file.write(chunk)
            if received != length:
                raise OSError(f"Incomplete download for bytes {start}-{end}.")
            temp.replace(path)
            print(f"Downloaded PyTorch bytes {start}-{end}.", flush=True)
            return path
        except (OSError, HTTPException):
            if attempt == 2:
                raise
            sleep(attempt + 1)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def wheel_path(cache):
    wheel = cache / WHEEL
    if wheel.is_file() and wheel.stat().st_size == SIZE and digest(wheel) == SHA256:
        return wheel

    starts = range(0, SIZE, CHUNK_SIZE)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(lambda start: fetch_part(cache, start), starts))
    with wheel.open("wb") as target:
        for part in parts:
            with part.open("rb") as source:
                while block := source.read(1024 * 1024):
                    target.write(block)
    if digest(wheel) != SHA256:
        wheel.unlink()
        for part in parts:
            part.unlink()
        raise OSError("PyTorch wheel SHA-256 failed. Re-run setup to download a fresh copy.")
    for part in parts:
        part.unlink()
    return wheel


def main():
    try:
        if version("torch") == VERSION:
            return
    except PackageNotFoundError:
        pass
    cache = Path(sys.prefix) / "powerforecast-wheel-cache"
    cache.mkdir(exist_ok=True)
    print(f"Downloading PyTorch CPU from the official PyTorch host ({SIZE / 1e6:.0f} MB).", flush=True)
    wheel = wheel_path(cache)
    print("PyTorch wheel SHA-256 verified.", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check",
                    "install", "--no-deps", str(wheel)], check=True)
    wheel.unlink()


if __name__ == "__main__":
    main()
