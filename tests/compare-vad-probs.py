"""
This script will run the Silero-VAD version installed in the current python
environment, and then a c++ runner that will run the converted model and
compare the outputs.

Example usage:
Build: cmake --build build --target test-vad-probs
Run: python tests/compare-vad-probs.py --runner build/bin/test-vad-probs \
    --model models/for-tests-silero-v6.2.0-ggml.bin --atol 0.005 samples/jfk.wav
"""

import argparse
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import wave


def read_probabilities(command):
    print(f"Running: {shlex.join(command)}", flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
    probabilities = []
    for line in result.stdout.splitlines():
        match = re.fullmatch(r"\[(\d+)\] probability: (\S+)", line)
        if not match or int(match[1]) != len(probabilities):
            raise ValueError(f"Invalid probability output: {line!r}")
        value = float(match[2])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid probability: {value}")
        probabilities.append(value)
    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runner", required=True, type=Path, help="Path to test-vad-probs executable")
    parser.add_argument("--model", required=True, type=Path, help="Converted GGML model")
    parser.add_argument("--atol", required=True, type=float, help="Maximum permitted absolute probability error")
    parser.add_argument("audio", nargs="+", type=Path, help="Mono 16 kHz PCM16 WAV files")
    args = parser.parse_args()

    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and non-negative")

    reference = Path(__file__).with_name("silero-probs.py")
    print(f"GGML model: {args.model.resolve()}", flush=True)
    failed = False
    for audio in args.audio:
        try:
            with wave.open(str(audio), "rb") as wav:
                if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype()) != (1, 16000, 2, "NONE"):
                    raise ValueError("audio must be uncompressed mono 16 kHz PCM16 WAV")
                expected_count = (wav.getnframes() + 511) // 512
            if expected_count == 0:
                raise ValueError("audio must not be empty")
            expected = read_probabilities([sys.executable, str(reference), str(audio)])
            actual = read_probabilities([str(args.runner.resolve()), str(args.model.resolve()), str(audio)])
            if len(expected) != expected_count or len(actual) != expected_count:
                raise ValueError(f"Expected {expected_count} windows, got Python={len(expected)}, C++={len(actual)}")
            errors = [abs(a - b) for a, b in zip(actual, expected)]
            worst = max(range(expected_count), key=errors.__getitem__)
            mean = sum(errors) / expected_count
            passed = errors[worst] <= args.atol
            print(f"{audio}: {'PASS' if passed else 'FAIL'}; {expected_count} windows; "
                  f"mean absolute error={mean:.9g}; max={errors[worst]:.9g}; atol={args.atol:g}")
            print(f"  Worst window [{worst}]: Python={expected[worst]:.10f}, C++={actual[worst]:.10f}", flush=True)
            failed |= not passed
        except (OSError, EOFError, ValueError, wave.Error, subprocess.CalledProcessError) as error:
            print(f"{audio}: FAIL: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
