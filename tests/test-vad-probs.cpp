#include "whisper.h"
#include "common-whisper.h"

#include <cstdio>
#include <limits>
#include <vector>

// This program is intended to be used with compare-vad-probs.py to get
// probabilites from a converted silero vad model.
int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s MODEL AUDIO.wav\n", argv[0]);
        return 1;
    }

    std::vector<float> samples;
    std::vector<std::vector<float>> channels;
    if (!read_audio_data(argv[2], samples, channels, false) || samples.empty() ||
            samples.size() > (size_t) std::numeric_limits<int>::max()) {
        fprintf(stderr, "Failed to read a non-empty audio file of supported length\n");
        return 1;
    }

    ggml_backend_load_all();

    whisper_vad_context_params params = whisper_vad_default_context_params();
    params.use_gpu = false;
    whisper_vad_context * ctx = whisper_vad_init_from_file_with_params(argv[1], params);
    if (!ctx) {
        return 1;
    }

    if (!whisper_vad_detect_speech(ctx, samples.data(), (int) samples.size())) {
        whisper_vad_free(ctx);
        return 1;
    }

    const float * probs = whisper_vad_probs(ctx);
    for (int i = 0; i < whisper_vad_n_probs(ctx); ++i) {
        printf("[%d] probability: %.10f\n", i, probs[i]);
    }

    whisper_vad_free(ctx);
    return 0;
}
