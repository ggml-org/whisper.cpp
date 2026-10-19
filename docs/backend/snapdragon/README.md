# Snapdragon-based devices (Hexagon NPU)

whisper.cpp uses the ggml Hexagon backend (`ggml/src/ggml-hexagon`), the same one used by llama.cpp.
The HTP device is registered as a GPU-type device, so whisper tools use it by default (`-ng` falls back to CPU,
`-dev N` selects the device index).

## Setup

The cross-compilation toolchain images are provided by the
[Qualcomm Snapdragon Toolchain registry](https://github.com/snapdragon-toolchain):

* **Android toolchain**: `ghcr.io/snapdragon-toolchain/arm64-android:v0.7`
* **Linux toolchain**: `ghcr.io/snapdragon-toolchain/arm64-linux:v0.7`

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
~/src/whisper.cpp$ docker run -it --rm -u $(id -u):$(id -g) --volume $(pwd):/workspace --platform linux/amd64 ghcr.io/snapdragon-toolchain/arm64-linux:v0.7

[d]/workspace> cp docs/backend/snapdragon/CMakeUserPresets.json .
[d]/workspace> cmake --preset arm64-linux-snapdragon-release -B build-snapdragon
[d]/workspace> cmake --build build-snapdragon -j $(nproc)
[d]/workspace> cmake --install build-snapdragon --prefix pkg-snapdragon/whisper.cpp
```

The package contains `bin/` (whisper tools) and `lib/` (ggml, whisper and the `libggml-htp-v*.so` DSP skels).

## How to Run

On the device, from the package directory (HTP is used by default, `-ng` forces CPU):

```
$ LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib ./bin/whisper-cli -m ggml-base.bin -f jfk.wav -t 4
```

From the host, `scripts/snapdragon/run.py` sets `LD_LIBRARY_PATH` / `ADSP_LIBRARY_PATH` and maps the `--hex-*` options to the
`GGML_HEXAGON_*` environment variables:

```
$ ./scripts/snapdragon/run.py --target linux:user@host -- whisper-cli -m ~/models/whisper/ggml-base.bin -f ~/models/whisper/jfk.wav
$ ./scripts/snapdragon/run.py --target linux:user@host -- whisper-bench -m ~/models/whisper/ggml-base.bin
$ ./scripts/snapdragon/run.py --target linux:user@host --hex-opfilter MUL_MAT -- whisper-cli ...
```

Look for `using HTP0 backend` in the log.

## Status

Tested on Arduino VENTUNO Q (QCS8275, HTP v75), `whisper-cli` on `samples/jfk.wav`, encoder time,
4 threads, median of 4 interleaved runs (first run discarded). The transcript matches the CPU run of the same model.

| Model | CPU Q8_0 | HTP F16 | HTP Q8_0 | HTP Q4_0 | HTP Q4_K | HTP Q6_K | HTP Q5_K |
|-------|----------|---------|----------|----------|----------|----------|----------|
| base  | 845 ms   | 185 ms  | 209 ms   | 197 ms   | 204 ms   | 281 ms   | 308 ms   |
| small | 2641 ms  | 413 ms  | 491 ms   | 447 ms   | 483 ms   | 815 ms   | 915 ms   |

HTP runs F16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K and Q6_K weights natively. To get a quantized model, requantize the F16 one:
`whisper-quantize models/ggml-base.bin models/ggml-base-q4_k.bin q4_k`.

## Open issues

* `Q5_0`/`Q5_1`, the quantized whisper models published on Hugging Face, are not supported by HTP: MUL_MAT runs on CPU,
  slower than a pure CPU run (`-ng`).
* CPY with f32 <-> f16 conversion is only supported by HTP when src and dst have the same shape and rows fit in VTCM.
  The KV cache writes use a `ggml_view_2d` with the source shape for this reason. With `-nfa` the V cache copy
  (transposed f32 -> f16) is still not supported and whisper aborts.
