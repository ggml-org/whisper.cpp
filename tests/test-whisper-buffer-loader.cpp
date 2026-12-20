#include "whisper.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

static void test_bad_hparams(int32_t n_audio_head, int32_t n_text_head, int32_t n_audio_state, int32_t n_text_state) {
    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;

    const int32_t header[12] = {
        0x67676d6c,    // GGML_FILE_MAGIC
        51864,         // n_vocab
        1500,          // n_audio_ctx
        n_audio_state, // n_audio_state
        n_audio_head,  // n_audio_head
        4,             // n_audio_layer
        448,           // n_text_ctx
        n_text_state,  // n_text_state
        n_text_head,   // n_text_head
        4,             // n_text_layer
        80,            // n_mels
        1,             // ftype (f16)
    };

    uint8_t buf[sizeof(header)] = {};
    std::memcpy(buf, header, sizeof(header));

    struct whisper_context * ctx = whisper_init_from_buffer_with_params(buf, sizeof(buf), cparams);
    assert(ctx == nullptr);
}

int main() {
    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;

    struct whisper_context * ctx_empty = whisper_init_from_buffer_with_params(nullptr, 1, cparams);
    assert(ctx_empty == nullptr);

    uint8_t truncated[8] = { 0 };
    struct whisper_context * ctx_trunc = whisper_init_from_buffer_with_params(truncated, sizeof(truncated), cparams);
    assert(ctx_trunc == nullptr);

    // Crafted hparams that previously caused SIGFPE or UB on model load (#4259)
    test_bad_hparams(0, 6, 384, 384);   // n_audio_head == 0
    test_bad_hparams(6, 0, 384, 384);   // n_text_head == 0
    test_bad_hparams(7, 6, 384, 384);   // n_audio_state % n_audio_head != 0
    test_bad_hparams(6, 6, 384, 512);   // n_audio_state != n_text_state

    printf("test-whisper-buffer-loader: OK\n");
    return 0;
}
