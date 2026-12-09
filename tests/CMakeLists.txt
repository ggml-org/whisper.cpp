set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (EMSCRIPTEN)
    #
    # test-whisper-js

    set(TEST_TARGET test-whisper-js)

    add_test(NAME ${TEST_TARGET}
        COMMAND node test-whisper.js --experimental-wasm-threads
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        )

    return()
endif()

set(TEST_TARGET test-whisper-cli-tiny)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-tiny.bin -l fr
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "tiny;gh")

# whisper-cli must exit with non-zero status when an input cannot be decoded (#4011)
set(TEST_TARGET test-whisper-cli-bad-audio)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-tiny.bin
    -f ${PROJECT_SOURCE_DIR}/README.md)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "tiny;gh" WILL_FAIL TRUE)

# whisper-cli must exit with non-zero status when an output file cannot be written (#4011)
set(TEST_TARGET test-whisper-cli-bad-output)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-tiny.bin
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav
    -otxt -of ${CMAKE_CURRENT_BINARY_DIR}/non-existent-dir/out)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "tiny;gh" WILL_FAIL TRUE)

set(TEST_TARGET test-whisper-cli-tiny.en)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-tiny.en.bin
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "tiny;en")

set(TEST_TARGET test-whisper-cli-base)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-base.bin -l fr
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "base")

set(TEST_TARGET test-whisper-cli-base.en)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-base.en.bin
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "base;en")

set(TEST_TARGET test-whisper-cli-small)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-small.bin -l fr
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "small")

set(TEST_TARGET test-whisper-cli-small.en)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-small.en.bin
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "small;en")

set(TEST_TARGET test-whisper-cli-medium)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-medium.bin -l fr
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "medium")

set(TEST_TARGET test-whisper-cli-medium.en)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-medium.en.bin
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "medium;en")

set(TEST_TARGET test-whisper-cli-large)
add_test(NAME ${TEST_TARGET}
    COMMAND $<TARGET_FILE:whisper-cli>
    -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-large.bin
    -f ${PROJECT_SOURCE_DIR}/samples/jfk.wav)
set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "large")

if (WHISPER_COMMON_FFMPEG)
    set(TEST_TARGET test-whisper-cli-tiny-mp3)
    # Check with reviewers: any way to check the output transcription via ctest (diff, ...)?
    add_test(NAME ${TEST_TARGET}
      COMMAND $<TARGET_FILE:whisper-cli>
      -m ${PROJECT_SOURCE_DIR}/models/for-tests-ggml-tiny.en.bin
      -f ${PROJECT_SOURCE_DIR}/samples/jfk.mp3)
    set_tests_properties(${TEST_TARGET} PROPERTIES LABELS "tiny;mp3")
endif()

# UTF-8 helper unit test
set(UTF8_TEST test-common-utf8)
add_executable(${UTF8_TEST} ${UTF8_TEST}.cpp)
target_include_directories(${UTF8_TEST} PRIVATE ../examples)
target_link_libraries(${UTF8_TEST} PRIVATE common)
add_test(NAME ${UTF8_TEST} COMMAND ${UTF8_TEST})
set_tests_properties(${UTF8_TEST} PROPERTIES LABELS "unit")

set(BUFFER_LOADER_TEST test-whisper-buffer-loader)
add_executable(${BUFFER_LOADER_TEST} ${BUFFER_LOADER_TEST}.cpp)
target_include_directories(${BUFFER_LOADER_TEST} PRIVATE ../include ../ggml/include ../examples)
target_link_libraries(${BUFFER_LOADER_TEST} PRIVATE common)
add_test(NAME ${BUFFER_LOADER_TEST} COMMAND ${BUFFER_LOADER_TEST})
set_tests_properties(${BUFFER_LOADER_TEST} PROPERTIES LABELS "unit;gh")

# whisper_full() with n_samples == 0 must not read an uninitialized mel (#3978)
set(ZERO_SAMPLES_TEST test-whisper-zero-samples)
add_executable(${ZERO_SAMPLES_TEST} ${ZERO_SAMPLES_TEST}.cpp)
target_include_directories(${ZERO_SAMPLES_TEST} PRIVATE ../include ../ggml/include ../examples)
target_link_libraries(${ZERO_SAMPLES_TEST} PRIVATE common)
target_compile_definitions(${ZERO_SAMPLES_TEST} PRIVATE
    WHISPER_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/for-tests-ggml-tiny.bin")
add_test(NAME ${ZERO_SAMPLES_TEST} COMMAND ${ZERO_SAMPLES_TEST})
set_tests_properties(${ZERO_SAMPLES_TEST} PROPERTIES LABELS "tiny;gh")

# abort_callback must be honored during language auto-detection (#3888)
set(LANG_DETECT_ABORT_TEST test-whisper-lang-detect-abort)
add_executable(${LANG_DETECT_ABORT_TEST} ${LANG_DETECT_ABORT_TEST}.cpp)
target_include_directories(${LANG_DETECT_ABORT_TEST} PRIVATE ../include ../ggml/include ../examples)
target_link_libraries(${LANG_DETECT_ABORT_TEST} PRIVATE common)
target_compile_definitions(${LANG_DETECT_ABORT_TEST} PRIVATE
    WHISPER_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/for-tests-ggml-tiny.bin")
add_test(NAME ${LANG_DETECT_ABORT_TEST} COMMAND ${LANG_DETECT_ABORT_TEST})
set_tests_properties(${LANG_DETECT_ABORT_TEST} PROPERTIES LABELS "tiny;gh")

# Probability runner for tests/compare-vad-probs.py (not an actual test).
add_executable(test-vad-probs test-vad-probs.cpp)
target_include_directories(test-vad-probs PRIVATE ../include ../ggml/include ../examples)
target_link_libraries(test-vad-probs PRIVATE common)

add_executable(test-vad-segments test-vad-segments.cpp)
target_include_directories(test-vad-segments PRIVATE ../include ../ggml/include)
target_link_libraries(test-vad-segments PRIVATE whisper)

# Optional reference checks: dependencies are installed only when a check is run.
find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND AND Python3_VERSION VERSION_LESS "3.13" AND NOT CMAKE_CROSSCOMPILING)
    function(add_silero_probability_check VERSION PACKAGE_VERSION)
        add_custom_target(check-vad-probs-${VERSION}
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/run-vad-probs.py"
                --venv "${CMAKE_CURRENT_BINARY_DIR}/venvs/silero-${VERSION}"
                --version "${PACKAGE_VERSION}"
                --runner $<TARGET_FILE:test-vad-probs>
                --model "${PROJECT_SOURCE_DIR}/models/for-tests-silero-v${VERSION}-ggml.bin"
                --atol 0.005
                "${PROJECT_SOURCE_DIR}/samples/jfk.wav"
            DEPENDS test-vad-probs
            USES_TERMINAL
            VERBATIM)
    endfunction()

    add_silero_probability_check(6.2.0 6.2.0)
    add_silero_probability_check(6.3.0 6.3)

    add_custom_target(check-vad-segments
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/run-vad-probs.py"
            --venv "${CMAKE_CURRENT_BINARY_DIR}/venvs/silero-6.3.0"
            --version "6.3"
            --check segments
            --runner $<TARGET_FILE:test-vad-segments>
            --model "${PROJECT_SOURCE_DIR}/models/for-tests-silero-v6.3.0-ggml.bin"
        DEPENDS test-vad-segments
        USES_TERMINAL
        VERBATIM)
elseif (NOT CMAKE_CROSSCOMPILING)
    message(STATUS "Silero probability checks require Python 3.9-3.12. Set with Python3_EXECUTABLE")
endif()

# Build both model versions through the existing target names.
add_custom_target(test-vad)
add_custom_target(test-vad-full)

function(add_silero_tests VERSION)
    foreach(TEST_SOURCE test-vad test-vad-full)
        set(TEST_TARGET ${TEST_SOURCE}-${VERSION})
        add_executable(${TEST_TARGET} ${TEST_SOURCE}.cpp)
        target_include_directories(${TEST_TARGET} PRIVATE ../include ../ggml/include ../examples)
        target_link_libraries(${TEST_TARGET} PRIVATE common)
        target_compile_definitions(${TEST_TARGET} PRIVATE
            VAD_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/for-tests-silero-v${VERSION}-ggml.bin"
            SAMPLE_PATH="${PROJECT_SOURCE_DIR}/samples/jfk.wav")
        add_test(NAME ${TEST_TARGET} COMMAND ${TEST_TARGET})
        add_dependencies(${TEST_SOURCE} ${TEST_TARGET})
    endforeach()

    set_tests_properties(test-vad-${VERSION} PROPERTIES LABELS "unit")

    target_compile_definitions(test-vad-full-${VERSION} PRIVATE
        WHISPER_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/ggml-base.en.bin")
    set_tests_properties(test-vad-full-${VERSION} PROPERTIES LABELS "base;en")

    set(TIMESTAMPS_TARGET test-vad-timestamps-${VERSION})
    add_executable(${TIMESTAMPS_TARGET} test-vad-timestamps.cpp)
    target_include_directories(${TIMESTAMPS_TARGET} PRIVATE ../include ../ggml/include ../examples)
    target_link_libraries(${TIMESTAMPS_TARGET} PRIVATE common)
    target_compile_definitions(${TIMESTAMPS_TARGET} PRIVATE
        VAD_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/for-tests-silero-v${VERSION}-ggml.bin"
        WHISPER_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/ggml-base.en.bin")
endfunction()

add_silero_tests(6.2.0)
add_silero_tests(6.3.0)

# Parakeet model loading test
set(PARAKEET_TEST test-parakeet)
add_executable(${PARAKEET_TEST} ${PARAKEET_TEST}.cpp)
target_include_directories(${PARAKEET_TEST} PRIVATE ../include ../ggml/include ../examples)
target_link_libraries(${PARAKEET_TEST} PRIVATE parakeet common)
target_compile_definitions(${PARAKEET_TEST} PRIVATE
    PARAKEET_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/for-tests-ggml-parakeet-tdt.bin"
    PARAKEET_BAD_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/for-tests-ggml-parakeet-tdt-bad-nfft0.bin"
    SAMPLE_PATH="${PROJECT_SOURCE_DIR}/samples/jfk.wav")
add_test(NAME ${PARAKEET_TEST} COMMAND ${PARAKEET_TEST})
set_tests_properties(${PARAKEET_TEST} PROPERTIES LABELS "parakeet;gh")

# The following parakeet test require a real ggml-parakeet-tdt model to have
# been converted or downloaded:
# $ hf download ggml-org/parakeet-GGUF ggml-parakeet-tdt-0.6b-v3-f32.bin --local-dir models
#
# And also requires more audio samples that are shipped by default. These can
# downloaded by running:
# $ make samples
function(add_parakeet_transcription_test TEST_TARGET TEST_SOURCE SAMPLE_PATH EXPECTED_TRANSCRIPTION_PATH)
    set(TRANSCRIPTION_SIMILARITY_THRESHOLD "1.0")
    if (ARGC GREATER 4)
        set(TRANSCRIPTION_SIMILARITY_THRESHOLD "${ARGV4}")
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCE})
    target_include_directories(${TEST_TARGET} PRIVATE ../include ../ggml/include ../examples)
    target_link_libraries(${TEST_TARGET} PRIVATE parakeet common)
    target_compile_definitions(${TEST_TARGET} PRIVATE
        PARAKEET_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/ggml-parakeet-tdt-0.6b-v3-f32.bin"
        SAMPLE_PATH="${PROJECT_SOURCE_DIR}/${SAMPLE_PATH}"
        EXPECTED_TRANSCRIPTION_PATH="${PROJECT_SOURCE_DIR}/${EXPECTED_TRANSCRIPTION_PATH}"
        TRANSCRIPTION_SIMILARITY_THRESHOLD=${TRANSCRIPTION_SIMILARITY_THRESHOLD})

    add_custom_target(run-${TEST_TARGET}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        DEPENDS ${TEST_TARGET}
        WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
endfunction()

add_parakeet_transcription_test(
    test-parakeet-full-jfk
    test-parakeet-full.cpp
    samples/jfk.wav
    tests/parakeet-expected-jfk-output.txt)

add_parakeet_transcription_test(
    test-parakeet-full-gb1
    test-parakeet-full.cpp
    samples/gb1.wav
    tests/parakeet-expected-gb1-output.txt)

add_parakeet_transcription_test(
    test-parakeet-full-diffusion
    test-parakeet-full.cpp
    samples/diffusion2023-07-03.flac
    tests/parakeet-expected-diffusion-output.txt
    0.95)
