#include "whisper.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

// Test adapter: feed identical scripted probabilities to both implementations.
int main(int argc, char ** argv) {
    if (argc != 8) {
        fprintf(stderr, "Usage: %s MODEL THRESHOLD MIN_SPEECH_MS MIN_SILENCE_MS MAX_SPEECH_S PAD_MS N_SAMPLES\n", argv[0]);
        return 1;
    }
    whisper_vad_params params = whisper_vad_default_params();
    int n_samples;
    try {
        params.threshold = std::stof(argv[2]);
        params.min_speech_duration_ms = std::stoi(argv[3]);
        params.min_silence_duration_ms = std::stoi(argv[4]);
        params.max_speech_duration_s = std::stof(argv[5]);
        params.speech_pad_ms = std::stoi(argv[6]);
        n_samples = std::stoi(argv[7]);
    } catch (const std::exception & error) {
        fprintf(stderr, "Invalid parameters: %s\n", error.what());
        return 1;
    }
    if (n_samples <= 0) {
        return 1;
    }

    std::vector<float> probs;
    float value;
    while (std::cin >> value) {
        if (!std::isfinite(value) || value < 0 || value > 1) {
            return 1;
        }
        probs.push_back(value);
    }
    if (!std::cin.eof() || probs.size() != (size_t) ((n_samples - 1) / 512 + 1)) {
        fprintf(stderr, "Expected one probability per 512-sample window\n");
        return 1;
    }

    ggml_backend_load_all();
    whisper_vad_context_params cparams = whisper_vad_default_context_params();
    cparams.use_gpu = false;
    whisper_vad_context * ctx = whisper_vad_init_from_file_with_params(argv[1], cparams);
    if (!ctx) {
        return 1;
    }
    // The public API has no probability-buffer allocator. Run silence to size it,
    // then replace every prediction before exercising the segmentation function.
    std::vector<float> silence(n_samples, 0.0f);
    if (!whisper_vad_detect_speech(ctx, silence.data(), n_samples) ||
            whisper_vad_n_probs(ctx) != (int) probs.size()) {
        whisper_vad_free(ctx);
        return 1;
    }
    std::copy(probs.begin(), probs.end(), whisper_vad_probs(ctx));
    whisper_vad_segments * segments = whisper_vad_segments_from_probs(ctx, params);
    if (!segments) {
        whisper_vad_free(ctx);
        return 1;
    }
    // JSON in the public API's centisecond units; diagnostics go to stderr.
    printf("[");
    for (int i = 0; i < whisper_vad_segments_n_segments(segments); ++i) {
        printf("%s[%.0f, %.0f]", i ? ", " : "",
                whisper_vad_segments_get_segment_t0(segments, i),
                whisper_vad_segments_get_segment_t1(segments, i));
    }
    printf("]\n");
    whisper_vad_free_segments(segments);
    whisper_vad_free(ctx);
    return 0;
}
