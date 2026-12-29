#include "whisper.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

static bool stop_at_encoder_cb(struct whisper_context *, struct whisper_state *, void * user_data) {
    int * calls = static_cast<int *>(user_data);
    (*calls)++;
    return false;
}

int main() {
    ggml_backend_load_all();

    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;

    struct whisper_context * ctx = whisper_init_from_file_with_params(WHISPER_MODEL_PATH, cparams);
    assert(ctx != nullptr);

    // 200 ms of silence (> 100 ms minimum so whisper_full_with_state reaches temperature generation)
    std::vector<float> pcmf32(WHISPER_SAMPLE_RATE / 5, 0.0f);

    struct whisper_full_params base = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    base.language       = "en";
    base.no_timestamps  = true;
    base.print_progress = false;
    base.print_realtime = false;

    // Tiny positive temperature_inc must fail instead of looping/OOMing (#4286)
    {
        struct whisper_full_params params = base;
        params.temperature     = 0.0f;
        params.temperature_inc = 1e-18f;
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) != 0);
    }

    // Float32 stagnation: 0.2f + 1e-9f == 0.2f
    {
        struct whisper_full_params params = base;
        params.temperature     = 0.2f;
        params.temperature_inc = 1e-9f;
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) != 0);
    }

    // Excessively many fallback steps
    {
        struct whisper_full_params params = base;
        params.temperature     = 0.0f;
        params.temperature_inc = 1e-5f;
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) != 0);
    }

    // Negative / non-finite temperature or non-finite temperature_inc
    {
        struct whisper_full_params params = base;
        params.temperature = -1.0f;
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) != 0);

        params.temperature = std::numeric_limits<float>::quiet_NaN();
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) != 0);

        params.temperature = std::numeric_limits<float>::infinity();
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) != 0);

        params.temperature     = 0.0f;
        params.temperature_inc = std::numeric_limits<float>::quiet_NaN();
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) != 0);

        params.temperature_inc = std::numeric_limits<float>::infinity();
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) != 0);
    }

    // Initial temperature > 1.0 with positive temperature_inc must not leave temperatures empty
    {
        struct whisper_full_params params = base;
        params.temperature     = 1.5f;
        params.temperature_inc = 0.2f;
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) == 0);
    }

    // Disabled fallback (temperature_inc <= 0) and fine-grained valid fallback (0.01) still work
    {
        struct whisper_full_params params = base;
        params.temperature     = 0.0f;
        params.temperature_inc = 0.0f;
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) == 0);

        params.temperature_inc = -1.0f;
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) == 0);

        int encoder_calls = 0;
        params.temperature_inc                  = 0.01f;
        params.encoder_begin_callback           = stop_at_encoder_cb;
        params.encoder_begin_callback_user_data = &encoder_calls;
        assert(whisper_full(ctx, params, pcmf32.data(), pcmf32.size()) == 0);
        assert(encoder_calls == 1);
    }

    whisper_free(ctx);

    printf("test-whisper-temperature-inc: OK\n");
    return 0;
}
