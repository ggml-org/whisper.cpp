#include "common-whisper.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void expect(bool cond, const char * msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        std::abort();
    }
}

static void append_u16_le(std::vector<uint8_t> & buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

static void append_u32_le(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}

static uint8_t flac_crc8(const uint8_t * data, size_t len) {
    uint8_t crc = 0;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x80) ? static_cast<uint8_t>((crc << 1) ^ 0x07) : static_cast<uint8_t>(crc << 1);
        }
    }
    return crc;
}

static uint16_t flac_crc16(const uint8_t * data, size_t len) {
    uint16_t crc = 0;
    for (size_t i = 0; i < len; i++) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x8005) : static_cast<uint16_t>(crc << 1);
        }
    }
    return crc;
}

// Build a minimal 42-byte FLAC stream with a STREAMINFO block claiming total_samples
// and no audio frames (reproduces #4272).
static std::vector<uint8_t> make_flac_streaminfo_only(
        uint64_t total_samples,
        uint32_t sample_rate = 16000,
        uint8_t channels = 1,
        uint16_t block_size = 4096) {
    std::vector<uint8_t> buf;
    buf.reserve(42);

    // "fLaC" magic
    buf.push_back('f');
    buf.push_back('L');
    buf.push_back('a');
    buf.push_back('C');

    // Last metadata block (bit 7) | type 0 (STREAMINFO), length = 34
    buf.push_back(0x80);
    buf.push_back(0x00);
    buf.push_back(0x00);
    buf.push_back(0x22);

    // min_block_size, max_block_size (big-endian)
    buf.push_back(static_cast<uint8_t>((block_size >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(block_size & 0xFF));
    buf.push_back(static_cast<uint8_t>((block_size >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(block_size & 0xFF));

    // min_frame_size = 0, max_frame_size = 0 (3 bytes each)
    for (int i = 0; i < 6; i++) {
        buf.push_back(0x00);
    }

    // 20-bit sample_rate | 3-bit (channels - 1) | 5-bit (bps - 1) | 36-bit total_samples
    const uint64_t packed =
        (static_cast<uint64_t>(sample_rate & 0xFFFFF) << 44) |
        (static_cast<uint64_t>((channels - 1) & 0x7) << 41) |
        (static_cast<uint64_t>(15) << 36) |
        (total_samples & ((1ULL << 36) - 1));
    for (int shift = 56; shift >= 0; shift -= 8) {
        buf.push_back(static_cast<uint8_t>((packed >> shift) & 0xFF));
    }

    // 16-byte MD5 signature (zeroed)
    for (int i = 0; i < 16; i++) {
        buf.push_back(0x00);
    }

    return buf;
}

// Append a valid mono 16-bit constant FLAC frame of 192 samples at 16 kHz.
static void append_flac_constant_frame_192(std::vector<uint8_t> & buf, int16_t sample_value) {
    const size_t frame_start = buf.size();

    // Sync code (14 bits: 11111111111110) | reserved (0) | fixed blocksize (0)
    buf.push_back(0xFF);
    buf.push_back(0xF8);
    // Blocksize code 0x1 (192 samples) | sample rate code 0x0 (from STREAMINFO)
    buf.push_back(0x10);
    // Channel assignment 0x0 (mono) | sample size 0x4 (16-bit) | reserved 0
    buf.push_back(0x08);
    // UTF-8 coded frame number 0
    buf.push_back(0x00);
    // Frame header CRC-8
    buf.push_back(flac_crc8(buf.data() + frame_start, buf.size() - frame_start));

    // CONSTANT subframe header (0x00) + 16-bit big-endian sample value
    buf.push_back(0x00);
    const uint16_t raw = static_cast<uint16_t>(sample_value);
    buf.push_back(static_cast<uint8_t>((raw >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(raw & 0xFF));

    // Frame footer CRC-16 (big-endian)
    const uint16_t crc16 = flac_crc16(buf.data() + frame_start, buf.size() - frame_start);
    buf.push_back(static_cast<uint8_t>((crc16 >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(crc16 & 0xFF));
}

// Build a PCM16 WAV buffer. If declared_data_bytes != 0, overrides the "data" chunk header size.
static std::vector<uint8_t> make_pcm16_wav(
        const std::vector<int16_t> & interleaved_samples,
        uint16_t channels,
        uint32_t sample_rate = 16000,
        uint32_t declared_data_bytes = 0) {
    const uint32_t actual_data_bytes = static_cast<uint32_t>(interleaved_samples.size() * sizeof(int16_t));
    const uint32_t header_data_bytes = declared_data_bytes != 0 ? declared_data_bytes : actual_data_bytes;
    const uint32_t riff_size = header_data_bytes > (UINT32_MAX - 36) ? UINT32_MAX : (36 + header_data_bytes);

    std::vector<uint8_t> buf;
    buf.reserve(44 + actual_data_bytes);

    buf.insert(buf.end(), {'R', 'I', 'F', 'F'});
    append_u32_le(buf, riff_size);
    buf.insert(buf.end(), {'W', 'A', 'V', 'E'});

    buf.insert(buf.end(), {'f', 'm', 't', ' '});
    append_u32_le(buf, 16); // PCM fmt chunk size
    append_u16_le(buf, 1);  // PCM format
    append_u16_le(buf, channels);
    append_u32_le(buf, sample_rate);
    append_u32_le(buf, static_cast<uint32_t>(sample_rate * channels * sizeof(int16_t)));
    append_u16_le(buf, static_cast<uint16_t>(channels * sizeof(int16_t)));
    append_u16_le(buf, 16); // bits per sample

    buf.insert(buf.end(), {'d', 'a', 't', 'a'});
    append_u32_le(buf, header_data_bytes);

    for (int16_t s : interleaved_samples) {
        append_u16_le(buf, static_cast<uint16_t>(s));
    }

    return buf;
}

static void test_crafted_flac_huge_total_samples() {
    // Same total_samples value reported in #4272: 58,152,362,841 (~232 GB as float32)
    const auto flac = make_flac_streaminfo_only(58152362841ULL);

    for (bool stereo : {false, true}) {
        std::vector<float> pcmf32 = {1.0f, 2.0f};
        std::vector<std::vector<float>> pcmf32s = {{3.0f}};
        const bool ok = read_audio_data(
            reinterpret_cast<const char *>(flac.data()),
            flac.size(),
            pcmf32,
            pcmf32s,
            stereo);
        expect(!ok, "crafted FLAC with huge STREAMINFO total_samples and no frames must fail cleanly");
        expect(pcmf32.empty(), "pcmf32 must be cleared on decode failure");
        expect(pcmf32s.empty(), "pcmf32s must be cleared on decode failure");
    }

    // Valid 192-sample FLAC frame with either unknown length (0) or huge STREAMINFO total_samples:
    // both must decode only the 192 actual samples without huge allocation.
    for (uint64_t declared : {0ULL, 58152362841ULL}) {
        auto valid_flac = make_flac_streaminfo_only(declared, 16000, 1, 192);
        append_flac_constant_frame_192(valid_flac, 8192); // 8192 / 32768 = 0.25f

        std::vector<float> pcmf32;
        std::vector<std::vector<float>> pcmf32s;
        const bool ok = read_audio_data(
            reinterpret_cast<const char *>(valid_flac.data()),
            valid_flac.size(),
            pcmf32,
            pcmf32s,
            false);
        expect(ok, "FLAC with valid frame must decode regardless of STREAMINFO total_samples");
        expect(pcmf32.size() == 192, "FLAC must decode only actual frame count");
        expect(pcmf32s.empty(), "mono FLAC decode must leave pcmf32s empty");
        for (size_t i = 0; i < pcmf32.size(); i++) {
            expect(std::fabs(pcmf32[i] - 0.25f) < 1e-6f, "decoded FLAC sample mismatch");
        }
    }
}

static void test_crafted_wav_huge_data_header() {
    // WAV header claiming ~2 GB of PCM data with 0 actual payload bytes
    const auto empty_huge = make_pcm16_wav({}, 1, 16000, 0x7FFFFFF0U);
    for (bool stereo : {false, true}) {
        std::vector<float> pcmf32;
        std::vector<std::vector<float>> pcmf32s;
        const bool ok = read_audio_data(
            reinterpret_cast<const char *>(empty_huge.data()),
            empty_huge.size(),
            pcmf32,
            pcmf32s,
            stereo);
        expect(!ok, "WAV with huge declared data chunk and no payload must fail cleanly");
        expect(pcmf32.empty(), "pcmf32 must be empty when no frames are decoded");
        expect(pcmf32s.empty(), "pcmf32s must be empty when no frames are decoded");
    }

    // WAV header claiming ~2 GB of PCM data with only 64 actual samples:
    // must decode only the 64 real samples without huge allocation or trailing zero padding.
    std::vector<int16_t> samples(64);
    for (size_t i = 0; i < samples.size(); i++) {
        samples[i] = static_cast<int16_t>((static_cast<int>(i) - 32) * 512);
    }
    const auto partial_huge = make_pcm16_wav(samples, 1, 16000, 0x7FFFFFF0U);
    std::vector<float> pcmf32;
    std::vector<std::vector<float>> pcmf32s;
    const bool ok = read_audio_data(
        reinterpret_cast<const char *>(partial_huge.data()),
        partial_huge.size(),
        pcmf32,
        pcmf32s,
        false);
    expect(ok, "truncated WAV with actual PCM frames should decode available frames");
    expect(pcmf32.size() == samples.size(), "truncated WAV must not pad to declared header length");
    expect(pcmf32s.empty(), "mono decode must leave pcmf32s empty");
    for (size_t i = 0; i < samples.size(); i++) {
        const float expected = static_cast<float>(samples[i]) / 32768.0f;
        expect(std::fabs(pcmf32[i] - expected) < 1e-6f, "decoded mono sample mismatch");
    }
}

static void test_valid_multichunk_mono_wav() {
    // Test exact chunk-boundary lengths (16384, 32768) as well as non-multiple (40000)
    for (size_t n_frames : {size_t(16384), size_t(32768), size_t(40000)}) {
        std::vector<int16_t> samples(n_frames);
        for (size_t i = 0; i < n_frames; i++) {
            samples[i] = static_cast<int16_t>(static_cast<int>((i * 131) % 65535) - 32768);
        }

        const auto wav = make_pcm16_wav(samples, 1, 16000);
        std::vector<float> pcmf32 = {42.0f};
        std::vector<std::vector<float>> pcmf32s = {{99.0f}};

        const bool ok = read_audio_data(
            reinterpret_cast<const char *>(wav.data()),
            wav.size(),
            pcmf32,
            pcmf32s,
            false);
        expect(ok, "valid multi-chunk mono WAV must decode");
        expect(pcmf32.size() == n_frames, "mono WAV sample count mismatch");
        expect(pcmf32s.empty(), "mono WAV decode must clear stale pcmf32s");

        for (size_t i = 0; i < n_frames; i++) {
            const float expected = static_cast<float>(samples[i]) / 32768.0f;
            expect(std::fabs(pcmf32[i] - expected) < 1e-6f, "mono WAV sample value mismatch");
        }
    }
}

static void test_valid_multichunk_stereo_wav() {
    for (size_t n_frames : {size_t(16384), size_t(35000)}) {
        std::vector<int16_t> interleaved(n_frames * 2);
        for (size_t i = 0; i < n_frames; i++) {
            const int16_t left  = static_cast<int16_t>(static_cast<int>((i * 97) % 60000) - 30000);
            const int16_t right = static_cast<int16_t>(static_cast<int>((i * 211) % 60000) - 30000);
            interleaved[2 * i]     = left;
            interleaved[2 * i + 1] = right;
        }

        const auto wav = make_pcm16_wav(interleaved, 2, 16000);
        std::vector<float> pcmf32;
        std::vector<std::vector<float>> pcmf32s;

        const bool ok = read_audio_data(
            reinterpret_cast<const char *>(wav.data()),
            wav.size(),
            pcmf32,
            pcmf32s,
            true);
        expect(ok, "valid multi-chunk stereo WAV must decode");
        expect(pcmf32.size() == n_frames, "stereo downmix frame count mismatch");
        expect(pcmf32s.size() == 2, "stereo decode must produce 2 channels");
        expect(pcmf32s[0].size() == n_frames && pcmf32s[1].size() == n_frames, "stereo channel size mismatch");

        for (size_t i = 0; i < n_frames; i++) {
            const float exp_l = static_cast<float>(interleaved[2 * i]) / 32768.0f;
            const float exp_r = static_cast<float>(interleaved[2 * i + 1]) / 32768.0f;
            expect(std::fabs(pcmf32s[0][i] - exp_l) < 1e-6f, "stereo left sample mismatch");
            expect(std::fabs(pcmf32s[1][i] - exp_r) < 1e-6f, "stereo right sample mismatch");
            expect(std::fabs(pcmf32[i] - (pcmf32s[0][i] + pcmf32s[1][i]) / 2.0f) < 1e-6f, "stereo mono-downmix mismatch");
        }
    }
}

static void test_resampled_multichunk_wav() {
    // 48 kHz -> 16 kHz (3:1 resampling) across > 16384 output frames exercises miniaudio's
    // stateful resampler across chunk boundaries and tail draining at EOF.
    const size_t in_frames = 48000 * 2; // 2.0 seconds -> ~32000 output frames at 16 kHz
    std::vector<int16_t> interleaved(in_frames * 2);
    for (size_t i = 0; i < in_frames; i++) {
        interleaved[2 * i]     = 8192;  // +0.25f left
        interleaved[2 * i + 1] = -4096; // -0.125f right
    }

    const auto wav = make_pcm16_wav(interleaved, 2, 48000);

    // Mono downmix + resample
    {
        std::vector<float> pcmf32;
        std::vector<std::vector<float>> pcmf32s;
        const bool ok = read_audio_data(
            reinterpret_cast<const char *>(wav.data()),
            wav.size(),
            pcmf32,
            pcmf32s,
            false);
        expect(ok, "48 kHz resampled mono WAV must decode");
        expect(pcmf32.size() > 31900 && pcmf32.size() <= 32100, "48 kHz -> 16 kHz mono frame count out of range");
        expect(pcmf32s.empty(), "mono resampled decode must leave pcmf32s empty");
        // Verify steady-state region spanning the 16384 chunk boundary has no discontinuity
        for (size_t i = 1000; i + 1000 < pcmf32.size(); i++) {
            expect(std::fabs(pcmf32[i] - 0.0625f) < 1e-3f, "resampled mono steady-state value mismatch");
        }
    }

    // Stereo + resample
    {
        std::vector<float> pcmf32;
        std::vector<std::vector<float>> pcmf32s;
        const bool ok = read_audio_data(
            reinterpret_cast<const char *>(wav.data()),
            wav.size(),
            pcmf32,
            pcmf32s,
            true);
        expect(ok, "48 kHz resampled stereo WAV must decode");
        expect(pcmf32.size() > 31900 && pcmf32.size() <= 32100, "48 kHz -> 16 kHz stereo frame count out of range");
        expect(pcmf32s.size() == 2 && pcmf32s[0].size() == pcmf32.size() && pcmf32s[1].size() == pcmf32.size(),
               "resampled stereo channel sizes mismatch");
        for (size_t i = 1000; i + 1000 < pcmf32.size(); i++) {
            expect(std::fabs(pcmf32s[0][i] - 0.25f) < 1e-3f, "resampled stereo left mismatch");
            expect(std::fabs(pcmf32s[1][i] - (-0.125f)) < 1e-3f, "resampled stereo right mismatch");
            expect(std::fabs(pcmf32[i] - (pcmf32s[0][i] + pcmf32s[1][i]) / 2.0f) < 1e-6f,
                   "resampled stereo downmix mismatch");
        }
    }
}

static void test_corrupt_and_zero_frame_inputs() {
    const char garbage[] = "not an audio file";
    std::vector<float> pcmf32;
    std::vector<std::vector<float>> pcmf32s;
    expect(!read_audio_data(garbage, sizeof(garbage), pcmf32, pcmf32s, false), "corrupt input must fail");

    const auto empty_wav = make_pcm16_wav({}, 1, 16000);
    expect(!read_audio_data(reinterpret_cast<const char *>(empty_wav.data()), empty_wav.size(), pcmf32, pcmf32s, false),
           "zero-frame WAV must fail cleanly");
}

int main() {
    test_valid_multichunk_mono_wav();
    test_valid_multichunk_stereo_wav();
    test_resampled_multichunk_wav();
    test_corrupt_and_zero_frame_inputs();
    test_crafted_wav_huge_data_header();
    test_crafted_flac_huge_total_samples();

    printf("test-common-audio: OK\n");
    return 0;
}
