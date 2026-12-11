"""Compare speech boundaries using identical synthetic probabilities.

Runs the installed Silero get_speech_timestamps with a scripted model, so this
also supports 6.2, which has no public get_speech_timestamps_from_probs function.
The C++ adapter overwrites model predictions with the same float32 values.
No transcription or neural-network accuracy is tested here.

Boundaries must agree exactly after rounding Python sample offsets to the C++
API's centiseconds. Known implementation differences are failures, not skips.
Forced-split cases follow the scenarios in Silero's tests/test_max_speech_split.py.
Uses Silero's legacy last-silence split strategy (use_max_poss_sil_at_max_speech=False),
which matches the strategy implemented by whisper.cpp. It does not test Silero's
newer longest-silence strategy.

CMake uses Silero 6.3.0's corrected segmentation for every model version. Running
this script with 6.2 still exposes its historical forced-split bugs on the
python side (https://github.com/snakers4/silero-vad/pull/813).
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch
from silero_vad import __version__, get_speech_timestamps


class ScriptedModel:
    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.reset_states()

    def reset_states(self):
        self.index = 0

    def __call__(self, chunk, sampling_rate):
        assert sampling_rate == 16000 and len(chunk) == 512
        value = self.probabilities[self.index]
        self.index += 1
        return torch.tensor(value, dtype=torch.float32)


def cases():
    yield "silence", [0.0] * 40, {}, 0
    yield "speech_at_both_edges", [0.9] * 40, {}, 0
    yield "leading_and_trailing_silence", [0.05] * 10 + [0.9] * 30 + [0.05] * 10, {}, 0
    yield "short_speech_rejected", [0.05] * 10 + [0.9] * 3 + [0.05] * 10, {}, 0
    yield "brief_pause_keeps_speech", [0.9] * 20 + [0.05] * 2 + [0.9] * 20, {}, 0
    yield "160ms_pause_splits_speech", [0.9] * 20 + [0.05] * 5 + [0.9] * 20, {}, 0
    yield "separated_speech", [0.9] * 20 + [0.05] * 12 + [0.9] * 20, {}, 0
    yield "no_padding", [0.05] * 10 + [0.9] * 30 + [0.05] * 10, {"speech_pad_ms": 0}, 0
    yield "large_padding_no_overlap", [0.9] * 20 + [0.05] * 12 + [0.9] * 20, {"speech_pad_ms": 300}, 0
    yield "low_threshold_ends_speech", [0.9] * 20 + [0.0] * 20, {"threshold": 0.1}, 0
    yield "partial_final_window", [0.9] * 40, {}, 300
    yield "partial_single_window", [0.9], {"min_speech_duration_ms": 0}, 300
    # 4096 padded samples exceed 250 ms, but the 3796 real samples do not.
    yield "padding_must_not_satisfy_min_duration", [0.9] * 8, {}, 300
    yield "forced_split_continuous_speech", [0.9] * 200, {
        "max_speech_duration_s": 2.0, "min_speech_duration_ms": 0, "speech_pad_ms": 0}, 0
    yield "forced_split_hysteresis", [0.9] * 20 + [0.45] * 280, {
        "max_speech_duration_s": 5.0, "speech_pad_ms": 0}, 0
    yield "forced_split_during_pause", [0.9] * 155 + [0.05] * 10 + [0.9] * 50, {
        "max_speech_duration_s": 5.0, "min_silence_duration_ms": 500, "speech_pad_ms": 0}, 0
    yield "fractional_max_duration", [0.9] * 100, {
        "max_speech_duration_s": 1.5, "min_speech_duration_ms": 0, "speech_pad_ms": 0}, 0
    yield "subsecond_max_duration", [0.9] * 50, {
        "max_speech_duration_s": 0.5, "min_speech_duration_ms": 0, "speech_pad_ms": 0}, 0
    # The first below-threshold window coincides with the forced cut (no temp_end yet).
    yield "forced_split_at_pause_start", [0.9] * 62 + [0.05] * 10 + [0.9] * 30, {
        "max_speech_duration_s": 2.0, "speech_pad_ms": 0}, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--case", help="Run only the named case")
    args = parser.parse_args()
    selected = [case for case in cases() if args.case is None or case[0] == args.case]
    if not selected:
        parser.error(f"unknown case: {args.case}")
    print(f"Silero {__version__}; runner={args.runner.resolve()}; model={args.model.resolve()}", flush=True)
    torch.set_num_threads(1)
    failures = 0
    for name, probabilities, overrides, trim in selected:
        params = dict(threshold=0.5, min_speech_duration_ms=250,
                      min_silence_duration_ms=100, max_speech_duration_s=float("inf"), speech_pad_ms=30)
        params.update(overrides)
        # Match the actual values read into C++ floats, not Python float64 literals.
        probabilities = torch.tensor(probabilities, dtype=torch.float32).tolist()
        n_samples = len(probabilities) * 512 - trim
        model = ScriptedModel(probabilities)
        expected_samples = get_speech_timestamps(
            torch.zeros(n_samples), model, sampling_rate=16000, return_seconds=False,
            use_max_poss_sil_at_max_speech=False, **params)
        assert model.index == len(probabilities)
        expected = [[int(s[key] / 16000.0 * 100.0 + 0.5) for key in ("start", "end")]
                    for s in expected_samples]
        command = [str(args.runner.resolve()), str(args.model.resolve()),
                   *[str(params[key]) for key in ("threshold", "min_speech_duration_ms",
                     "min_silence_duration_ms", "max_speech_duration_s", "speech_pad_ms")],
                   str(n_samples)]
        try:
            result = subprocess.run(command, input="\n".join(map(str, probabilities)),
                                    capture_output=True, text=True, check=True)
            actual = json.loads(result.stdout)
            if not isinstance(actual, list) or any(
                    not isinstance(s, list) or len(s) != 2 or
                    any(type(t) is not int for t in s) for s in actual):
                raise ValueError(f"Invalid segment output: {result.stdout!r}")
            passed = actual == expected
            print(f"{name}: {'PASS' if passed else 'FAIL'}; Python={expected}; C++={actual}", flush=True)
            failures += not passed
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"{name}: FAIL: {error}", file=sys.stderr)
            if isinstance(error, subprocess.CalledProcessError):
                print(error.stderr, file=sys.stderr)
            failures += 1
    print(f"{len(selected) - failures}/{len(selected)} speech-boundary cases passed", flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
