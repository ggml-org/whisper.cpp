#include "whisper.h"
#include "common-whisper.h"

#include <cstdio>
#include <cstdlib>
#include <cfloat>
#include <string>

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <audio-file>\n", argv[0]);
        return 1;
    }

    ggml_backend_load_all();

    std::string whisper_model_path = WHISPER_MODEL_PATH;
    std::string vad_model_path     = VAD_MODEL_PATH;
    std::string sample_path        = argv[1];

    std::vector<float> pcmf32;
    std::vector<std::vector<float>> pcmf32s;
    assert(read_audio_data(sample_path.c_str(), pcmf32, pcmf32s, false));

    struct whisper_context_params cparams = whisper_context_default_params();
    struct whisper_context * wctx = whisper_init_from_file_with_params(
            whisper_model_path.c_str(), cparams);

    if (!wctx) {
        fprintf(stderr, "failed to load model '%s'\n", whisper_model_path.c_str());
        return 1;
    }

    struct whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
    wparams.vad            = true;
    wparams.vad_model_path = vad_model_path.c_str();

    wparams.token_timestamps = true;

    if (const char * max_len = std::getenv("MAX_LEN")) {
        wparams.max_len = std::atoi(max_len);
    }

    wparams.vad_params.threshold               = 0.5f;
    wparams.vad_params.min_speech_duration_ms  = 250;
    wparams.vad_params.min_silence_duration_ms = 100;
    wparams.vad_params.max_speech_duration_s   = FLT_MAX;
    wparams.vad_params.speech_pad_ms           = 30;

    assert(whisper_full_parallel(wctx, wparams, pcmf32.data(), pcmf32.size(), 1) == 0);

    const int n_segments = whisper_full_n_segments(wctx);
    assert(n_segments > 0);

    // Segments are ordered and non-overlapping in original audio time, and
    // tokens within each segment are monotonically ordered. Together these
    // verify that the mapping from the VAD-compressed timeline back to the
    // original audio timeline is consistent across both segment and token
    // timestamps.
    int64_t prev_seg_t1 = -1;
    for (int i = 0; i < n_segments; ++i) {
        const int64_t seg_t0 = whisper_full_get_segment_t0(wctx, i);
        const int64_t seg_t1 = whisper_full_get_segment_t1(wctx, i);
        assert(seg_t1 >= seg_t0); // zero-duration possible when boundaries snap to same original point
        assert(seg_t0 >= prev_seg_t1);
        prev_seg_t1 = seg_t1;

        const int n_tokens = whisper_full_n_tokens(wctx, i);
        assert(n_tokens > 0);
        int64_t prev_tok_t0 = -1;
        for (int j = 0; j < n_tokens; ++j) {
            const int64_t tok_t0 = whisper_full_get_token_t0(wctx, i, j);
            const int64_t tok_t1 = whisper_full_get_token_t1(wctx, i, j);
            assert(tok_t0 >= 0 && tok_t1 >= tok_t0);
            assert(tok_t0 >= prev_tok_t0);
            prev_tok_t0 = tok_t0;
        }
    }

    const int n_vad = whisper_full_n_vad_segments(wctx);
    assert(n_vad > 0);
    int64_t vad_prev_end = -1;
    for (int i = 0; i < n_vad; ++i) {
        const int64_t t0 = whisper_full_get_vad_segment_t0(wctx, i);
        const int64_t t1 = whisper_full_get_vad_segment_t1(wctx, i);
        assert(t1 > t0);
        assert(t0 >= vad_prev_end);
        vad_prev_end = t1;
    }

    whisper_free(wctx);

    return 0;
}
