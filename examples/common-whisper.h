#pragma once

#include <string>
#include <vector>
#include <cstdint>

struct whisper_context;

// Read WAV audio file and store the PCM data into pcmf32
// fname can be a buffer of WAV data instead of a filename
// The sample rate of the audio must be equal to COMMON_SAMPLE_RATE
// If stereo flag is set and the audio has 2 channels, the pcmf32s will contain 2 channel PCM
bool read_audio_data(
        const std::string & fname,
        std::vector<float> & pcmf32,
        std::vector<std::vector<float>> & pcmf32s,
        bool stereo);

// decode audio bytes already held in memory (uploaded file, network buffer)
bool read_audio_data(
        const char * buffer,
        size_t buffer_size,
        std::vector<float> & pcmf32,
        std::vector<std::vector<float>> & pcmf32s,
        bool stereo);

// convert timestamp to string, 6000 -> 01:00.000
std::string to_timestamp(int64_t t, bool comma = false);

// given a timestamp get the sample
int timestamp_to_sample(int64_t t, int n_samples, int whisper_sample_rate);

// Returns the number of trailing bytes still needed for s to end on a complete UTF-8 codepoint.
int utf8_trailing_bytes_needed(const std::string & s);

// Returns the text of token i_token of segment i_segment, joined with the next tokens while it ends inside a
// UTF-8 codepoint, e.g. Kazakh "ә" is two tokens. Printing each token separately with escape codes around it
// would split such characters. Moves i_token to the last token joined and sets p to the lowest probability.
std::string get_token_text_utf8(struct whisper_context * ctx, int i_segment, int & i_token, float & p);

// write text to file, and call system("command voice_id file")
bool speak_with_file(const std::string & command, const std::string & text, const std::string & path, int voice_id);
