# Snapdragon-based devices (Hexagon NPU)

whisper.cpp uses the ggml Hexagon backend (`ggml/src/ggml-hexagon`), the same one used by llama.cpp.
The HTP device is registered as a GPU-type device, so whisper tools use it by default (`-ng` falls back to CPU,
`-dev N` selects the device index).

## Setup

The cross-compilation toolchain images are provided by the
[Qualcomm Snapdragon Toolchain registry](https://github.com/snapdragon-toolchain):

* **Android toolchain**: `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`
* **Linux toolchain**: `ghcr.io/snapdragon-toolchain/arm64-linux:v0.8`

Only Docker is required on the host.

## How to Build

### Using build.py script (Recommended)

`scripts/snapdragon/build.py` copies `docs/backend/snapdragon/CMakeUserPresets.json` to the repo root,
runs the build in the toolchain container, installs into `pkg-TARGET/whisper.cpp` and optionally pushes it to the device.

Linux target (e.g. Arduino VENTUNO Q), deployed to `~/whisper.cpp` on the device:
```
$ ./scripts/snapdragon/build.py --target linux:user@host --push
```

Android target:
```
$ ./scripts/snapdragon/build.py --target adb --push
```

Use `--toolchain-version` to select a different container tag and `--no-docker` to build natively.

### Manual CMake Build

```bash
~/src/whisper.cpp$ docker run -it --rm -u $(id -u):$(id -g) --volume $(pwd):/workspace --platform linux/amd64 ghcr.io/snapdragon-toolchain/arm64-linux:v0.8

[d]/workspace> cp docs/backend/snapdragon/CMakeUserPresets.json .
[d]/workspace> cmake --preset arm64-linux-snapdragon-release -B build-snapdragon
[d]/workspace> cmake --build build-snapdragon -j $(nproc)
[d]/workspace> cmake --install build-snapdragon --prefix pkg-snapdragon/whisper.cpp
```

The package contains `bin/` (whisper tools) and `lib/` (ggml, whisper and the `libggml-htp-v*.so` DSP skels).

## How to Run

On the device, from the package directory (HTP is used by default, `-ng` forces CPU):

```
$ LD_LIBRARY_PATH=./lib ./bin/whisper-cli -m ggml-base-q8_0.bin -f jfk.wav -t 4
```

The `libggml-htp-v*.so` DSP skel is loaded from the directory of `libggml-hexagon.so`, `ADSP_LIBRARY_PATH` is not needed.

From the host, `scripts/snapdragon/run.py` sets the library paths and maps the `--hex-*` options to the
`GGML_HEXAGON_*` environment variables:

```
$ ./scripts/snapdragon/run.py --target linux:user@host -- whisper-cli -m ~/models/whisper/ggml-base-q8_0.bin -f ~/models/whisper/jfk.wav
$ ./scripts/snapdragon/run.py --target linux:user@host -- whisper-bench -m ~/models/whisper/ggml-base-q8_0.bin
$ ./scripts/snapdragon/run.py --target linux:user@host --hex-opfilter MUL_MAT -- whisper-cli ...
```

Look for `using HTP0 backend` in the log.

## Model types

All the weight types produced by `whisper-quantize` run on HTP: F16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and Q2_K-Q6_K.

**Q8_0 is the recommended type.** With Q4_1, Q5_0, Q5_1 (the quantized models published on Hugging Face), Q2_K and Q3_K
the token embedding lookup (GET_ROWS) is not supported by HTP and runs on CPU at every decoder step. The transcription
is correct, but decoding is about 2x slower than with Q8_0.

To get a different type, requantize the F16 model: `whisper-quantize models/ggml-base.bin models/ggml-base-q4_k.bin q4_k`.

## Status

Tested on Arduino VENTUNO Q (QCS8275, HTP v75), `whisper-cli` with default options (flash attention, 5 beams), 4 threads.

Encoder time on `samples/jfk.wav` (11.0 s), median of interleaved runs, first run discarded:

| Model | CPU Q5_1 | HTP Q5_1 | CPU Q8_0 | HTP Q8_0 |
|-------|----------|----------|----------|----------|
| tiny  | 800 ms   | 60 ms    | 452 ms   | 58 ms    |
| base  | 1791 ms  | 99 ms    | 1506 ms  | 99 ms    |
| small | 6848 ms  | 222 ms   | 2640 ms  | 224 ms   |

Full transcription of `gb1.ogg` (198.7 s, from `make samples`), processing time without model load and real-time factor:

| Model | CPU Q5_1        | HTP Q5_1       | CPU Q8_0        | HTP Q8_0       |
|-------|-----------------|----------------|-----------------|----------------|
| tiny  | 28.9 s (0.145)  | 15.0 s (0.075) | 18.7 s (0.094)  | 8.0 s (0.040)  |
| base  | 40.1 s (0.202)  | 19.4 s (0.098) | 26.6 s (0.134)  | 10.5 s (0.053) |
| small | 178.5 s (0.898) | 30.6 s (0.154) | 107.1 s (0.539) | 17.4 s (0.087) |

HTP and CPU transcripts agree on 98-99% of the words. The differences are mostly proper names, in both directions:
small numerical differences change the beam search path.

## Open issues

* CPY with f32 <-> f16 conversion is only supported by HTP when src and dst have the same shape and rows fit in VTCM.
  The KV cache writes use a `ggml_view_2d` with the source shape for this reason. With `-nfa` the V cache copy
  (transposed f32 -> f16) is still not supported and whisper aborts.
* GET_ROWS is not supported by HTP for Q4_1, Q5_0, Q5_1, Q2_K and Q3_K weights (see [Model types](#model-types)).

## Backend development

The Hexagon backend is developed in [llama.cpp](https://github.com/ggml-org/llama.cpp) and synced into `ggml/`.
Its profiling, tracing and binary inspection tools are in llama.cpp, see `scripts/snapdragon/ggml-hexagon-*.py` and
`docs/backend/snapdragon/developer.md` there.
