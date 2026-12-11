"""Launch the local forecast UI using the repository's Python environment."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = "results/model_library/seren_it_v3_fitted_wave/deploy"
DEFAULT_VERSION = "seren-v3-fitted-wave"
PYTHON_OPTIONS = ("-E", "-s", "-B", "-u", "-X", "utf8")
IMPORT_PROBE = "import ctypes, numpy, pyarrow"


def probe(executable, setup="", setup_args=()):
    return subprocess.run(
        [str(executable), *PYTHON_OPTIONS, "-c", setup + IMPORT_PROBE, *setup_args],
        cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
    )


def serve_command():
    portable = ROOT / "runtime" / "python" / "python.exe"
    if portable.is_file():
        return [str(portable), *PYTHON_OPTIONS, "-m", "scripts.standard_power"]
    venv = ROOT / ".venv"
    windows = sys.platform == "win32"
    executable = venv / ("Scripts/python.exe" if windows else "bin/python")
    if not executable.is_file():
        raise RuntimeError(f"Project Python environment not found at {executable}.")
    check = probe(executable)
    if check.returncode == 0:
        return [str(executable), *PYTHON_OPTIONS, "-m", "scripts.standard_power"]
    if not windows:
        raise RuntimeError(check.stderr.strip())

    # Keep the virtual environment's packages when its Windows redirector cannot load DLLs.
    settings = {}
    for line in (venv / "pyvenv.cfg").read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            settings[key.strip()] = value.strip()
    base = Path(settings.get("executable") or Path(settings.get("home", "")) / "python.exe")
    packages = venv / "Lib/site-packages"
    if not base.is_absolute() or not base.is_file() or not packages.is_dir():
        raise RuntimeError(f"Project Python failed its import check.\n{check.stderr.strip()}")
    setup = "import sys; sys.path.insert(1, sys.argv.pop(1)); "
    fallback = probe(base, setup, (str(packages),))
    if fallback.returncode != 0:
        raise RuntimeError(f"Project Python and its base interpreter failed their import checks.\n{fallback.stderr.strip()}")
    print(f"Using {base} with the project's .venv packages.", flush=True)
    launch = setup + "import runpy; runpy.run_module('scripts.standard_power', run_name='__main__')"
    return [str(base), *PYTHON_OPTIONS, "-c", launch, str(packages)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", help="指定模型包，省略时使用 V3 统一模型包")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP 监听地址")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-root", action="append", default=[], help="额外的本地模型目录，可重复指定")
    args = parser.parse_args()
    try:
        command = serve_command()
        serve = [*command, "serve", "--bundle", args.bundle or DEFAULT_BUNDLE,
                 "--host", args.host, "--port", str(args.port)]
        if args.bundle is None:
            serve.extend(("--expected-default-version", DEFAULT_VERSION))
        for root in args.model_root:
            serve.extend(("--model-root", root))
        return subprocess.call(serve, cwd=ROOT)
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
