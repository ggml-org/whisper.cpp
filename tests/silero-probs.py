"""Print original Silero probabilities for a mono 16 kHz PCM16 WAV file."""

import argparse
import array
import sys
import wave

import torch
from silero_vad import __version__, load_silero_vad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", help="Mono 16 kHz PCM16 WAV file")
    args = parser.parse_args()

    with wave.open(args.audio, "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype()) != (1, 16000, 2, "NONE"):
            parser.error("audio must be uncompressed mono 16 kHz PCM16 WAV")
        samples = array.array("h", wav.readframes(wav.getnframes()))
    if not samples:
        parser.error("audio must not be empty")
    if sys.byteorder != "little":
        samples.byteswap()

    print(f"Silero {__version__}; PyTorch {torch.__version__}; {len(samples)} samples", file=sys.stderr)
    torch.set_num_threads(1)
    audio = torch.tensor(samples, dtype=torch.float32) / 32768.0
    model = load_silero_vad(onnx=False)
    model.reset_states()
    with torch.no_grad():
        # audio_forward resets state and zero-pads the final 512-sample window.
        probabilities = model.audio_forward(audio, sr=16000)[0]
    for i, value in enumerate(probabilities):
        print(f"[{i}] probability: {value:.10f}")


if __name__ == "__main__":
    main()

