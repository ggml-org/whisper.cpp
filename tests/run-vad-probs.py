"""Prepare a pinned Silero environment and run the probability comparison.

Normally invoked through CMake:
  cmake --build build --target check-vad-probs-6.2.0
  cmake --build build --target check-vad-probs-6.3.0
  cmake --build build --target check-vad-segments-6.3.0

The segments targets compare synthetic speech-boundary cases against the
corrected Silero 6.3 algorithm, including when using 6.2 model weights. Probability
targets continue to use each model's own package version.

Requires Python 3.9-3.12 with venv/pip. Select it at CMake configuration time
with -DPython3_EXECUTABLE=/path/to/python if necessary.

Virtual Python environments live under build/tests/venvs and are reused.
The first run downloads dependencies
"""

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import venv


DEPENDENCIES = {
    "torch": "2.5.1",
    "torchaudio": "2.5.1",
    "numpy": "1.26.4",
    "onnxruntime": "1.20.1",
    "packaging": "24.2",
}


def run(command):
    print(f"Running: {shlex.join(map(str, command))}", flush=True)
    subprocess.run(command, check=True)


def prepare_environment(directory, version):
    python = directory / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    marker = directory / "vad-probs-ready.json"
    packages = dict(DEPENDENCIES, **{"silero-vad": version})
    configuration = {"python": sys.version, "platform": sys.platform, "packages": packages}
    # Verify package versions as well as the marker, in case the environment was edited.
    probe = (
        "import importlib.metadata as m, json; "
        f"print(json.dumps({{p: m.version(p).split('+')[0] for p in {list(packages)!r}}}))"
    )
    if python.is_file() and marker.is_file():
        try:
            if json.loads(marker.read_text()) == configuration:
                result = subprocess.run([str(python), "-c", probe], capture_output=True, text=True, check=True)
                if json.loads(result.stdout) == packages:
                    print(f"Reusing Silero {version} environment: {directory}", flush=True)
                    return python
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass

    marker.unlink(missing_ok=True)
    print(f"Preparing Silero {version} environment: {directory}", flush=True)
    venv.EnvBuilder(with_pip=True).create(directory)
    pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
    torch_packages = [f"{name}=={packages[name]}" for name in ("torch", "torchaudio")]
    if sys.platform != "darwin":
        run(pip + ["--index-url", "https://download.pytorch.org/whl/cpu"] + torch_packages)
    else:
        run(pip + torch_packages)
    run(pip + [f"{name}=={version}" for name, version in packages.items()])
    run([str(python), "-m", "pip", "check"])
    # Do not mark an environment ready until the model can actually be loaded.
    run([str(python), "-c", "from silero_vad import load_silero_vad; load_silero_vad(onnx=False)"])
    marker.write_text(json.dumps(configuration, indent=2) + "\n")
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--venv", required=True, type=Path)
    parser.add_argument("--version", required=True, help="Exact silero-vad package version")
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--check", choices=("probabilities", "segments"), default="probabilities")
    parser.add_argument("--atol", default=0.005, type=float)
    parser.add_argument("audio", nargs="*", type=Path)
    args = parser.parse_args()
    if args.check == "probabilities" and not args.audio:
        parser.error("probability comparisons require at least one audio file")
    if args.check == "segments" and args.audio:
        parser.error("segment comparisons use synthetic probabilities, not audio files")
    if not (3, 9) <= sys.version_info[:2] < (3, 13):
        parser.error("the pinned PyTorch dependencies require Python 3.9-3.12")
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and non-negative")
    for path in [args.runner, args.model, *args.audio]:
        if not path.is_file():
            parser.error(f"file not found: {path}")
    try:
        python = prepare_environment(args.venv.resolve(), args.version)
        script = "compare-vad-probs.py" if args.check == "probabilities" else "compare-vad-segments.py"
        command = [str(python), str(Path(__file__).with_name(script)),
                   "--runner", str(args.runner.resolve()), "--model", str(args.model.resolve())]
        if args.check == "probabilities":
            command += ["--atol", str(args.atol), *[str(path.resolve()) for path in args.audio]]
        run(command)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"VAD comparison failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
