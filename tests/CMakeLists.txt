find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

# the vocabs toks serves (src/llama-toks.cpp) keep their native path covered too
foreach (vocab falcon gemma-4 gpt-2)
    llama_test(test-tokenizer-0 NAME test-tokenizer-0-${vocab}-native ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-${vocab}.gguf)
    set_property(TEST test-tokenizer-0-${vocab}-native PROPERTY ENVIRONMENT ACI_TOKS=0)
endforeach()

# llama_tokenize against the frozen toks challenges (tests/toks-fixtures/v1 and tests/toks-fixtures/families); pinned roots
if (TARGET toks)
    llama_build(test-tokenizer-toks.cpp)
    llama_build(test-tokenizer-toks-embed.cpp)

    # the speed class: a target toks has asm kernels for must bind them (cmake/toks.cmake decides what is compiled)
    llama_build(test-tokenizer-toks-tier.cpp)
    set(TOKS_TIER_ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    if (TOKS_PORTABLE STREQUAL "ON")
        list(APPEND TOKS_TIER_ARGS --portable-asked)
    endif()
    add_test(NAME test-tokenizer-toks-tier COMMAND test-tokenizer-toks-tier ${TOKS_TIER_ARGS})
    set_property(TEST test-tokenizer-toks-tier PROPERTY LABELS main)

    set(TOKS_CHALLENGE      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/v1)
    set(TOKS_CHALLENGE_ROOT d3d02618f83ce31afb0a9ceb48f8ad5f9bca9d8a5619413c08efd6bbf31eb37f)

    # an extra argument is a chunk size: the same expectations with every text over it encoded in parts
    function(llama_test_toks family vocab vocab_sha256 expect)
        set(TEST_NAME test-tokenizer-toks-${family}-${expect})
        if (ARGC GREATER 4)
            set(TEST_NAME ${TEST_NAME}-chunked)
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_CHALLENGE} -DROOT=${TOKS_CHALLENGE_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DEXPECT=${expect} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -P ${TOKS_CHALLENGE}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
        if (ARGC GREATER 4)
            set_property(TEST ${TEST_NAME} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${ARGV4})
        endif()
    endfunction()

    llama_test_toks(qwen38 ggml-vocab-qwen38.gguf  76ab603a179fb2851b3748fe822d3a999f862814b9790f653682806a480df667 toks)
    llama_test_toks(gemma4 ggml-vocab-gemma-4.gguf 58b1ba0b57f3b4d7c468ba4ffd91ad85190346a3d7ad7e71d1cabaae8a14bb65 toks)
    llama_test_toks(gpt2   ggml-vocab-gpt-2.gguf   cedc56ca6e2e89f63e781696d1fd76b4b1d49e6720dee86463e915f6e90016ac toks)
    llama_test_toks(falcon ggml-vocab-falcon.gguf  9f0bf8b0733680398b72e652e90f260f43782f326e75545fc0e49611a5ba35ad toks)
    # the native tokenizer misses Qwen 3.8's NFC texts: the challenge has to reject it
    llama_test_toks(qwen38 ggml-vocab-qwen38.gguf  76ab603a179fb2851b3748fe822d3a999f862814b9790f653682806a480df667 native-fails)

    # long texts are encoded in parts at toks's certified cut points; force that path on every text over 1 KiB
    llama_test_toks(qwen38 ggml-vocab-qwen38.gguf  76ab603a179fb2851b3748fe822d3a999f862814b9790f653682806a480df667 toks 1024)
    llama_test_toks(gemma4 ggml-vocab-gemma-4.gguf 58b1ba0b57f3b4d7c468ba4ffd91ad85190346a3d7ad7e71d1cabaae8a14bb65 toks 1024)
    llama_test_toks(gpt2   ggml-vocab-gpt-2.gguf   cedc56ca6e2e89f63e781696d1fd76b4b1d49e6720dee86463e915f6e90016ac toks 1024)
    llama_test_toks(falcon ggml-vocab-falcon.gguf  9f0bf8b0733680398b72e652e90f260f43782f326e75545fc0e49611a5ba35ad toks 1024)

    # the families added after the v1 challenge was frozen (tests/toks-fixtures/families/README.md)
    set(TOKS_CHALLENGE_NEW   ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/families)
    set(TOKS_CHALLENGE_NEW_ROOT e2afc263aaac5484ecd03179b07423924a948294c3a3929d5c73e1c5c7b6892c)

    # an extra argument is a mode other than toks (native-fails) or a chunk size: the same expectations with every text
    # over it encoded in parts
    function(llama_test_toks_new family vocab vocab_sha256)
        set(TEST_NAME test-tokenizer-toks-${family})
        set(EXPECT toks)
        set(CHUNK "")
        if (ARGC GREATER 3)
            if (ARGV3 STREQUAL "native-fails")
                set(EXPECT native-fails)
                set(TEST_NAME ${TEST_NAME}-native-fails)
            else()
                set(CHUNK ${ARGV3})
                set(TEST_NAME ${TEST_NAME}-chunked)
            endif()
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_CHALLENGE_NEW} -DROOT=${TOKS_CHALLENGE_NEW_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DEXPECT=${EXPECT} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -P ${TOKS_CHALLENGE_NEW}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
        if (CHUNK)
            set_property(TEST ${TEST_NAME} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${CHUNK})
        endif()
    endfunction()

    foreach (chunk "" 1024)
        llama_test_toks_new(llama3        ggml-vocab-llama-bpe.gguf       97272e430d53bc7688f52d5e0ad8ea8f163ede9f1bbd1694feaa504797d5d96e ${chunk})
        llama_test_toks_new(deepseek-llm   ggml-vocab-deepseek-llm.gguf   867f77537b54565f0d81d508c04edc41aa1d4ffc1a92745f225b4c1b02755f76 ${chunk})
        llama_test_toks_new(deepseek-coder ggml-vocab-deepseek-coder.gguf 91cb1379f2e33af1c4866b194622b7a0e12e8f0c9dba7ba2f10d55978730bec1 ${chunk})
        llama_test_toks_new(starcoder     ggml-vocab-starcoder.gguf       fedb892b4e1bd3c1f2fcdae356440b14fb458f4264d586e5c987ed93df4e174d ${chunk})
        llama_test_toks_new(refact        ggml-vocab-refact.gguf          ac3ceda902fed91ccf74312b305d9b86c37e4f8e35fa9cc6ef3ce34fca7d4678 ${chunk})
        llama_test_toks_new(mpt           ggml-vocab-mpt.gguf             59dc382612866d1fc6c11ea531318d327598f3412d9c8f8600607cdf3030898f ${chunk})
        llama_test_toks_new(command-r     ggml-vocab-command-r.gguf       a2f8cfea952ef7c391a6d92a1c309d0bd32e36384d9b9230569a7425732f27d9 ${chunk})
    endforeach()
    # both normalize to NFC, which the native tokenizer skips: the challenge has to reject native
    llama_test_toks_new(mpt           ggml-vocab-mpt.gguf             59dc382612866d1fc6c11ea531318d327598f3412d9c8f8600607cdf3030898f native-fails)
    llama_test_toks_new(command-r     ggml-vocab-command-r.gguf       a2f8cfea952ef7c391a6d92a1c309d0bd32e36384d9b9230569a7425732f27d9 native-fails)

    # the vocabs added by the families-2 challenge (tests/toks-fixtures/families-2/README.md)
    set(TOKS_CHALLENGE_NEW2      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/families-2)
    set(TOKS_CHALLENGE_NEW2_ROOT 25de18959c3fe80ece018be5b215bbed3b1303c3cdfd96292a561c3c36a00611)

    function(llama_test_toks_new2 family vocab vocab_sha256)
        set(TEST_NAME test-tokenizer-toks-${family})
        set(EXPECT toks)
        set(CHUNK "")
        if (ARGC GREATER 3)
            if (ARGV3 STREQUAL "native-fails")
                set(EXPECT native-fails)
                set(TEST_NAME ${TEST_NAME}-native-fails)
            else()
                set(CHUNK ${ARGV3})
                set(TEST_NAME ${TEST_NAME}-chunked)
            endif()
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_CHALLENGE_NEW2} -DROOT=${TOKS_CHALLENGE_NEW2_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DEXPECT=${EXPECT} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -P ${TOKS_CHALLENGE_NEW2}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
        if (CHUNK)
            set_property(TEST ${TEST_NAME} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${CHUNK})
        endif()
    endfunction()

    # no native-fails mode here: the native tokenizer now passes this challenge on all four vocabs
    foreach (mode "" 1024)
        llama_test_toks_new2(nemotron-super-vl  ggml-vocab-nemotron-3.5-super-vl.gguf  bfd46c2a175e7d997350fce01e9071fb9a3836f3c9568c978e23dc4b3a8d806d ${mode})
        llama_test_toks_new2(nemotron-lightning ggml-vocab-nemotron-3.5-lightning.gguf ac28da3756f5efb793bbedbdf3570cf65ef2bab33a6d64712553be99fdf8ce58 ${mode})
        llama_test_toks_new2(muse-glimmer       ggml-vocab-muse-glimmer.gguf           e46ff7608ef5cdc374bd1d6a3bcda28cc45371f8996e2e89997c2d48a5194f4c ${mode})
        llama_test_toks_new2(deepseek-v4        ggml-vocab-deepseek-v4-flash.gguf      dfe6c64c96fa64003876567f281960420d02447c6d8059560eb97e21ef283a3a ${mode})
    endforeach()

    # Laya (modern-bert): its native tokenizer disagrees with hf, so its canary uses golden ids (tests/toks-fixtures/laya)
    set(TOKS_CHALLENGE_LAYA ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/laya)
    foreach (expect toks chunked native-fails golden-rejects)
        set(LAYA_EXPECT ${expect})
        if (expect STREQUAL "chunked")
            set(LAYA_EXPECT toks)
        endif()
        add_test(NAME test-tokenizer-toks-laya-${expect} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_CHALLENGE_LAYA} -DROOT=22d5c6dd34dc1e0467af143e36f493253e25aeb0c9676ccfd0111131d4c0a9c6
            -DGGUF=${PROJECT_SOURCE_DIR}/models/ggml-vocab-laya-multilingual.gguf -DGGUF_SHA256=4ee171ade2cc590dfb6c8a65beec5f7c0a425a730568ac08a01e8300bdc22fab
            -DFAMILY=laya -DEXPECT=${LAYA_EXPECT} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -P ${TOKS_CHALLENGE_LAYA}/check.cmake)
        set_property(TEST test-tokenizer-toks-laya-${expect} PROPERTY LABELS main)
        if (expect STREQUAL "chunked")
            set_property(TEST test-tokenizer-toks-laya-${expect} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=1024)
        endif()
    endforeach()

    # the embedded route: vocab-only GGUFs built here that carry their model's tokenizer.json
    # (tests/toks-fixtures/embedded/README.md). Arguments after the base vocab: the expected ids to judge by, the
    # tokenizer.json to embed, the recorded canary to add (or none), the edits that make a variant (or none), the
    # expectation, and for embedded-refused the text the refusal must contain and where the vocab must fall back to.
    set(TOKS_EMBEDDED      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/embedded)
    set(TOKS_EMBEDDED_ROOT eddd2ed5cb4f28dba364e3a7868dcad7670a2055d64c47cff3e160de7a1d1aea)
    set(TOKS_VOCAB_GPT2 ggml-vocab-gpt-2.gguf    cedc56ca6e2e89f63e781696d1fd76b4b1d49e6720dee86463e915f6e90016ac)
    set(TOKS_VOCAB_BERT ggml-vocab-bert-bge.gguf fbcbe22278fb302694d5f4a41bfe48c5f90e8e3554eab1c0435387dff654a854)
    set(TOKS_VOCAB_T5   ggml-vocab-t5-small.gguf c92b375b715e6a81c16edc91295c45d73e45f22070faddec10cf5f399ef6ca7f)
    set(TOKS_VOCAB_SPM  ggml-vocab-llama-spm.gguf 16c3724582d59aa8bf84711894e833f916ee46a31d80e21312759c48bf8d0e69)

    function(llama_test_toks_embedded name vocab vocab_sha256 family tokenizer canary edits expect)
        set(TEST_NAME test-tokenizer-toks-embedded-${name})
        set(REASON "")
        set(FALLBACK native)
        if (ARGC GREATER 8)
            set(REASON ${ARGV8})
        endif()
        if (ARGC GREATER 9)
            set(FALLBACK ${ARGV9})
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_EMBEDDED} -DROOT=${TOKS_EMBEDDED_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DTOKENIZER=${tokenizer} -DCANARY=${canary} -DEDITS=${edits}
            -DEXPECT=${expect} "-DREASON=${REASON}" -DFALLBACK=${FALLBACK}
            -DEMBED=$<TARGET_FILE:test-tokenizer-toks-embed> -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/toks-embedded/${name}
            -P ${TOKS_EMBEDDED}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
    endfunction()

    # served from the embedded file, every id exact: byte-level BPE, WordPiece, Unigram
    llama_test_toks_embedded(gpt2     ${TOKS_VOCAB_GPT2} gpt2     gpt2              gpt2              none embedded)
    llama_test_toks_embedded(bert-bge ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 none embedded)
    llama_test_toks_embedded(t5-small ${TOKS_VOCAB_T5}   t5-small t5-small          t5-small          none embedded)
    # the same with every text over 1 KiB encoded in parts at toks's certified cut points
    llama_test_toks_embedded(gpt2-chunked     ${TOKS_VOCAB_GPT2} gpt2     gpt2              gpt2              none embedded)
    llama_test_toks_embedded(bert-bge-chunked ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 none embedded)
    llama_test_toks_embedded(t5-small-chunked ${TOKS_VOCAB_T5}   t5-small t5-small          t5-small          none embedded)
    set_property(TEST test-tokenizer-toks-embedded-gpt2-chunked test-tokenizer-toks-embedded-bert-bge-chunked
        test-tokenizer-toks-embedded-t5-small-chunked PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=1024)

    # parse_special == false follows the GGUF token types, not the file's special flags, in both directions:
    # [MASK] user-defined in the GGUF and special in the file must be matched in user text (its own expected ids);
    # [MASK] control in the GGUF and non-special in the file must not be (the unedited vocab's expected ids)
    llama_test_toks_embedded(bert-bge-retyped   ${TOKS_VOCAB_BERT} bert-bge-retyped bge-small-en-v1.5 bge-small-en-v1.5 retype:103:4 embedded)
    llama_test_toks_embedded(bert-bge-unflagged ${TOKS_VOCAB_BERT} bert-bge         bge-small-en-v1.5 bge-small-en-v1.5 unspecial:103: embedded)

    # a GGUF that records no hf ids is served only if toks agrees with the native tokenizer on the probes: gpt2's
    # does, t5-small's native tokenizer differs from hf on them, and nothing says which is right
    llama_test_toks_embedded(gpt2-no-canary     ${TOKS_VOCAB_GPT2} gpt2     gpt2     none none embedded)
    llama_test_toks_embedded(t5-small-no-canary ${TOKS_VOCAB_T5}   t5-small t5-small none none embedded-refused "the native tokenizer on probe")

    # negative controls: an embedded file that does not describe the GGUF's vocab, or that fails its canary, is not
    # used. gpt2 then falls back to the rebuilt route (still exact) unless the vocab itself changed.
    llama_test_toks_embedded(gpt2-token-edited ${TOKS_VOCAB_GPT2} gpt2     gpt2              gpt2 rename:1000:zzzz embedded-refused "token 1000 is" native)
    llama_test_toks_embedded(gpt2-token-retyped ${TOKS_VOCAB_GPT2} gpt2    gpt2              gpt2 retype:1000:3    embedded-refused "is not an added token" native)
    llama_test_toks_embedded(gpt2-wrong-file   ${TOKS_VOCAB_GPT2} gpt2     bge-small-en-v1.5 gpt2 none             embedded-refused "in the embedded tokenizer" family)
    llama_test_toks_embedded(gpt2-canary-wrong ${TOKS_VOCAB_GPT2} gpt2     gpt2              gpt2 canary-flip      embedded-refused "the hf ids recorded in the GGUF on probe 0" family)
    llama_test_toks_embedded(bert-bge-token-edited ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 rename:2000:zzzz embedded-refused "token 2000 is" native)
    # another vocab type's file on a sentencepiece vocab
    llama_test_toks_embedded(spm-wrong-file ${TOKS_VOCAB_SPM} gpt2 gpt2 none none embedded-refused "is beyond the GGUF's 32000 tokens" native)
    # ACI_TOKS=0 keeps an embedding GGUF native, and the native tokenizers miss the challenge, so it tells them apart
    llama_test_toks_embedded(bert-bge-aci-toks-0   ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 none native)
    llama_test_toks_embedded(bert-bge-native-fails ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 none native-fails)
    llama_test_toks_embedded(t5-small-native-fails ${TOKS_VOCAB_T5}   t5-small t5-small          t5-small          none native-fails)

    # the embedded route for sentencepiece BPE vocabs (tests/toks-fixtures/embedded-spm/README.md): the same harness
    # on its own frozen challenge
    set(TOKS_EMBEDDED_SPM      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/embedded-spm)
    set(TOKS_EMBEDDED_SPM_ROOT 0712c9c8a414e7e3d2d9425e0529972176a19b73e39fd74562b62e8497d8fcfe)
    set(TOKS_VOCAB_PHI3    ggml-vocab-phi-3.gguf      967d7190d11c4842eab697079d98d56c2116e10eb617be355a2733bfc132e326)
    set(TOKS_VOCAB_MISTRAL ggml-vocab-mistral-7b.gguf b9bdca3e10f378355480c12212259141e1ee364e11ded6ae82d5e72e44cbbde8)

    function(llama_test_toks_embedded_spm name vocab vocab_sha256 family tokenizer canary edits expect)
        set(TEST_NAME test-tokenizer-toks-embedded-spm-${name})
        set(REASON "")
        set(FALLBACK native)
        if (ARGC GREATER 8)
            set(REASON ${ARGV8})
        endif()
        if (ARGC GREATER 9)
            set(FALLBACK ${ARGV9})
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_EMBEDDED_SPM} -DROOT=${TOKS_EMBEDDED_SPM_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DTOKENIZER=${tokenizer} -DCANARY=${canary} -DEDITS=${edits}
            -DEXPECT=${expect} "-DREASON=${REASON}" -DFALLBACK=${FALLBACK}
            -DEMBED=$<TARGET_FILE:test-tokenizer-toks-embed> -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/toks-embedded-spm/${name}
            -P ${TOKS_EMBEDDED}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
    endfunction()

    # served from the embedded file, every id exact: the Prepend + Replace pipeline with stripping added tokens
    # (Phi-3), the same pipeline as Llama 2 derivatives carry it, and the Metaspace pipeline (Mistral)
    llama_test_toks_embedded_spm(phi-3      ${TOKS_VOCAB_PHI3}    phi-3      phi-3-mini-4k-instruct phi-3-mini-4k-instruct none embedded)
    llama_test_toks_embedded_spm(llama-spm  ${TOKS_VOCAB_SPM}     llama-spm  elyza-japanese-llama-2-7b    elyza-japanese-llama-2-7b    none embedded)
    llama_test_toks_embedded_spm(mistral-7b ${TOKS_VOCAB_MISTRAL} mistral-7b mistral-7b-v0.1        mistral-7b-v0.1        none embedded)
    llama_test_toks_embedded_spm(phi-3-chunked      ${TOKS_VOCAB_PHI3}    phi-3      phi-3-mini-4k-instruct phi-3-mini-4k-instruct none embedded)
    llama_test_toks_embedded_spm(llama-spm-chunked  ${TOKS_VOCAB_SPM}     llama-spm  elyza-japanese-llama-2-7b    elyza-japanese-llama-2-7b    none embedded)
    llama_test_toks_embedded_spm(mistral-7b-chunked ${TOKS_VOCAB_MISTRAL} mistral-7b mistral-7b-v0.1        mistral-7b-v0.1        none embedded)
    set_property(TEST test-tokenizer-toks-embedded-spm-phi-3-chunked test-tokenizer-toks-embedded-spm-llama-spm-chunked
        test-tokenizer-toks-embedded-spm-mistral-7b-chunked PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=1024)
    # parse_special == false follows the GGUF token types: <unk> user-defined in the GGUF is matched in user text
    llama_test_toks_embedded_spm(llama-spm-retyped ${TOKS_VOCAB_SPM} llama-spm-retyped elyza-japanese-llama-2-7b elyza-japanese-llama-2-7b retype:0:4 embedded)
    # no recorded hf ids: served only if toks agrees with the native tokenizer on the probes
    llama_test_toks_embedded_spm(mistral-7b-no-canary ${TOKS_VOCAB_MISTRAL} mistral-7b mistral-7b-v0.1        none none embedded)
    llama_test_toks_embedded_spm(phi-3-no-canary      ${TOKS_VOCAB_PHI3}    phi-3      phi-3-mini-4k-instruct none none embedded-refused "the native tokenizer on probe")
    # negative controls, each of which must log the refusal and leave the vocab native
    llama_test_toks_embedded_spm(phi-3-token-edited ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct rename:1000:zzzz embedded-refused "token 1000 is")
    llama_test_toks_embedded_spm(phi-3-token-retyped ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct retype:1000:3 embedded-refused "is not an added token")
    llama_test_toks_embedded_spm(phi-3-wrong-file   ${TOKS_VOCAB_PHI3} phi-3 mistral-7b-v0.1        phi-3-mini-4k-instruct none             embedded-refused "in the embedded tokenizer")
    llama_test_toks_embedded_spm(phi-3-canary-wrong ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct canary-flip      embedded-refused "the hf ids recorded in the GGUF on probe 0")
    # Llama 2's own tokenizer.json never matches <s> and </s> inside text (they are normalized added tokens): a file
    # that would turn a chat template's control tokens into pieces is not served, whatever its recorded ids say
    llama_test_toks_embedded_spm(llama-2-file-loses-control-tokens ${TOKS_VOCAB_SPM} llama-2-file llama-2-7b llama-2-7b none embedded-refused "does not find control token")
    # a file may spell a byte token as the byte itself (Gemma's has a tab where the GGUF has <0x09>): the same token,
    # the same ids. Any other spelling of it is another token.
    llama_test_toks_embedded_spm(llama-spm-byte-spelled-raw   ${TOKS_VOCAB_SPM} llama-spm elyza-japanese-llama-2-7b elyza-japanese-llama-2-7b "tab-token=\\t" embedded)
    llama_test_toks_embedded_spm(llama-spm-byte-spelled-wrong ${TOKS_VOCAB_SPM} llama-spm elyza-japanese-llama-2-7b elyza-japanese-llama-2-7b "tab-token=\\u000b" embedded-refused "token 12 is")
    # a GGUF whose own sentencepiece settings contradict its embedded file keeps the tokenization it had
    llama_test_toks_embedded_spm(llama-spm-other-settings ${TOKS_VOCAB_SPM} llama-spm elyza-japanese-llama-2-7b elyza-japanese-llama-2-7b no-space-prefix embedded-refused "disagree on plain text")
    # ACI_TOKS=0 keeps the GGUF native, and the native tokenizer misses the Phi-3 challenge, so it tells them apart
    llama_test_toks_embedded_spm(phi-3-aci-toks-0   ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct none native)
    llama_test_toks_embedded_spm(phi-3-native-fails ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct none native-fails)

    # a text toks does not encode takes the native path: counted and reported (tests/test-tokenizer-toks-fallback.cpp).
    # The test reads the counter through src/llama-toks.h, which a Windows DLL does not export.
    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        llama_build(test-tokenizer-toks-fallback.cpp)
        add_test(NAME test-tokenizer-toks-fallback-bpe COMMAND test-tokenizer-toks-fallback
            ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf same)
        add_test(NAME test-tokenizer-toks-fallback-wordpiece COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_EMBEDDED} -DGGUF=${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf
            -DTOKENIZER=bge-small-en-v1.5 -DEMBED=$<TARGET_FILE:test-tokenizer-toks-embed>
            -DBIN=$<TARGET_FILE:test-tokenizer-toks-fallback> -DEXPECT=differs
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/toks-embedded/fallback-wordpiece
            -P ${CMAKE_CURRENT_SOURCE_DIR}/toks-fallback.cmake)
        set_property(TEST test-tokenizer-toks-fallback-bpe test-tokenizer-toks-fallback-wordpiece
            PROPERTY ENVIRONMENT ACI_TOKS_FALLBACK_OVER_BYTES=96)
        set_property(TEST test-tokenizer-toks-fallback-bpe test-tokenizer-toks-fallback-wordpiece PROPERTY LABELS main)
    endif()

    # challenges written by tests/toks-fixtures/tools/toks_family.py. Each has a families.cmake that lists its families
    # with toks_challenge_family(); the root is pinned here. A family whose vocab is in models/ always runs. A family
    # whose vocab is not in the tree (10-15 MB each) runs when ACI_TOKS_VOCAB_DIR names a directory holding the vocab
    # with the pinned sha256, and is reported as skipped otherwise.
    set(ACI_TOKS_VOCAB_DIR "" CACHE PATH "aci: directory with the vocab GGUFs of the toks challenge families that are not in models/")
    set(TOKS_COVERED qwen35 gemma4 gpt-2 falcon llama-bpe deepseek-llm deepseek-coder starcoder refact mpt command-r pixtral llama4 joyai-llm modern-bert)
    set(TOKS_COVERED_EXTERNAL "")

    function(toks_challenge_family family pre vocab vocab_sha256 where native)
        if (pre STREQUAL "")
            set(pre no-pre)
        endif()
        if (where STREQUAL "models")
            set(gguf ${PROJECT_SOURCE_DIR}/models/${vocab})
            set(TOKS_COVERED ${TOKS_COVERED} ${pre} PARENT_SCOPE)
        else()
            set(gguf ${ACI_TOKS_VOCAB_DIR}/${vocab})
            set(TOKS_COVERED_EXTERNAL ${TOKS_COVERED_EXTERNAL} ${pre} PARENT_SCOPE)
        endif()
        set(modes toks chunked)
        if (native STREQUAL "native-fails")
            list(APPEND modes native-fails)
        endif()
        foreach (mode IN LISTS modes)
            set(TEST_NAME test-tokenizer-toks-${family})
            set(EXPECT toks)
            if (NOT mode STREQUAL "toks")
                set(TEST_NAME ${TEST_NAME}-${mode})
            endif()
            if (mode STREQUAL "native-fails")
                set(EXPECT native-fails)
            endif()
            if (where STREQUAL "external" AND NOT ACI_TOKS_VOCAB_DIR)
                add_test(NAME ${TEST_NAME} COMMAND test-tokenizer-toks --skip
                    "${vocab} is not in the tree; configure with -DACI_TOKS_VOCAB_DIR=<dir> to run this test")
                set_property(TEST ${TEST_NAME} PROPERTY SKIP_RETURN_CODE 77)
            else()
                add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
                    -DDIR=${TOKS_CHALLENGE_GENERATED} -DROOT=${TOKS_CHALLENGE_GENERATED_ROOT}
                    -DGGUF=${gguf} -DGGUF_SHA256=${vocab_sha256}
                    -DFAMILY=${family} -DEXPECT=${EXPECT} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
                    -P ${TOKS_CHALLENGE_GENERATED}/check.cmake)
                if (mode STREQUAL "chunked")
                    set_property(TEST ${TEST_NAME} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=1024)
                endif()
            endif()
            set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
        endforeach()
    endfunction()

    macro(toks_generated_challenge name root)
        set(TOKS_CHALLENGE_GENERATED      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/${name})
        set(TOKS_CHALLENGE_GENERATED_ROOT ${root})
        include(${TOKS_CHALLENGE_GENERATED}/families.cmake)
    endmacro()

    toks_generated_challenge(families-3 cefc112b365d8d3f6a040c2f6f985db21341876cd981dd4fdeda329540d8daeb)
    toks_generated_challenge(families-4 5c3581d7e1b4411791d3ed64aaa7beeb3d06841db7c7b35ad4f4e0ef8e2dc4c0)
    toks_generated_challenge(families-special-tokens f92f649617d73f1dd4dc2ed8532fb97c298b5ae51985a5d360b3f4fe50dd2348)
    toks_generated_challenge(families-5 db64444fd585b6edc87dfc868ce2a331ecf6da4a6145232eb97212097b889d68)
    toks_generated_challenge(families-6 e46d653f60687db60e5c2a815029ea0cc5198efa1d061ef96db65b56b4399ced)

    # every pre-tokenizer in src/llama-toks.cpp's k_verified must be judged by one of the challenge tests above, so a
    # family cannot be switched on without a test. The test also says which pre-tokenizers were not judged in this
    # build because their vocab is outside the tree.
    add_test(NAME test-tokenizer-toks-coverage COMMAND ${CMAKE_COMMAND}
        -DSRC=${PROJECT_SOURCE_DIR}/src/llama-toks.cpp
        "-DCOVERED=${TOKS_COVERED}" "-DCOVERED_EXTERNAL=${TOKS_COVERED_EXTERNAL}" "-DVOCAB_DIR=${ACI_TOKS_VOCAB_DIR}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/toks-coverage.cmake)
    set_property(TEST test-tokenizer-toks-coverage PROPERTY LABELS main)

    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        # toks's internal headers are C17 (_Static_assert); cl compiles C as C89 plus extensions unless told
        if (MSVC)
            set_source_files_properties(toks-scr-inspect.c PROPERTIES COMPILE_OPTIONS "/std:c17")
        endif()
        # the benchmark reads clocks and resident memory through POSIX and Mach interfaces: not built on Windows
        if (NOT WIN32)
            llama_build(test-tokenizer-toks-bench.cpp toks-scr-inspect.c)
            target_include_directories(test-tokenizer-toks-bench PRIVATE
                ${PROJECT_SOURCE_DIR}/src
                ${PROJECT_SOURCE_DIR}/vendor/toks/include
                ${PROJECT_SOURCE_DIR}/vendor/toks/src/core
                ${PROJECT_SOURCE_DIR}/vendor/toks/src/platform)
            if (TARGET cpp-httplib)
                target_link_libraries(test-tokenizer-toks-bench PRIVATE cpp-httplib)
                target_compile_definitions(test-tokenizer-toks-bench PRIVATE LLAMA_TOKS_BENCH_HTTPLIB=1)
            endif()
        endif()

        llama_build(test-tokenizer-toks-warm.cpp toks-scr-inspect.c)
        target_include_directories(test-tokenizer-toks-warm PRIVATE
            ${PROJECT_SOURCE_DIR}/src
            ${PROJECT_SOURCE_DIR}/vendor/toks/include
            ${PROJECT_SOURCE_DIR}/vendor/toks/src/core
            ${PROJECT_SOURCE_DIR}/vendor/toks/src/platform)
        llama_test(test-tokenizer-toks-warm NAME test-tokenizer-toks-warm-qwen38 LABEL main
            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen38.gguf)
        llama_test(test-tokenizer-toks-warm NAME test-tokenizer-toks-warm-llama3 LABEL main
            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)

        # long texts are encoded in parts and on a thread pool: the ids must be those of one toks call over the whole
        # text (tests/test-tokenizer-toks-chunk.cpp). Run at the part size in use and at small ones, where a text
        # crosses many cuts, for each kind of tokenizer toks serves.
        llama_build(test-tokenizer-toks-chunk.cpp)
        target_include_directories(test-tokenizer-toks-chunk PRIVATE ${PROJECT_SOURCE_DIR}/vendor/toks/include)
        function(llama_test_toks_chunk name vocab chunk_bytes)
            llama_test(test-tokenizer-toks-chunk NAME test-tokenizer-toks-chunk-${name} LABEL main
                ARGS ${PROJECT_SOURCE_DIR}/models/${vocab})
            if (chunk_bytes)
                set_property(TEST test-tokenizer-toks-chunk-${name} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${chunk_bytes})
            endif()
        endfunction()
        function(llama_test_toks_chunk_embedded name dir vocab tokenizer chunk_bytes)
            add_test(NAME test-tokenizer-toks-chunk-${name} COMMAND ${CMAKE_COMMAND}
                -DDIR=${dir} -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab}
                -DTOKENIZER=${tokenizer} -DEMBED=$<TARGET_FILE:test-tokenizer-toks-embed>
                -DBIN=$<TARGET_FILE:test-tokenizer-toks-chunk> -DEXPECT=check
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/toks-embedded/chunk-${name}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/toks-fallback.cmake)
            set_property(TEST test-tokenizer-toks-chunk-${name} PROPERTY LABELS main)
            if (chunk_bytes)
                set_property(TEST test-tokenizer-toks-chunk-${name} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${chunk_bytes})
            endif()
        endfunction()
        llama_test_toks_chunk(qwen38         ggml-vocab-qwen38.gguf            "")
        llama_test_toks_chunk(qwen38-4k      ggml-vocab-qwen38.gguf            4096)
        llama_test_toks_chunk(qwen38-20k     ggml-vocab-qwen38.gguf            20000)
        llama_test_toks_chunk(gemma4-4k      ggml-vocab-gemma-4.gguf           4096)
        llama_test_toks_chunk(dsv4-flash     ggml-vocab-deepseek-v4-flash.gguf "")
        llama_test_toks_chunk(dsv4-flash-4k  ggml-vocab-deepseek-v4-flash.gguf 4096)
        llama_test_toks_chunk(llama-bpe-4k   ggml-vocab-llama-bpe.gguf         4096)
        llama_test_toks_chunk_embedded(wordpiece        ${TOKS_EMBEDDED}     ggml-vocab-bert-bge.gguf bge-small-en-v1.5      "")
        llama_test_toks_chunk_embedded(wordpiece-4k     ${TOKS_EMBEDDED}     ggml-vocab-bert-bge.gguf bge-small-en-v1.5      4096)
        llama_test_toks_chunk_embedded(unigram          ${TOKS_EMBEDDED}     ggml-vocab-t5-small.gguf t5-small               "")
        llama_test_toks_chunk_embedded(unigram-4k       ${TOKS_EMBEDDED}     ggml-vocab-t5-small.gguf t5-small               4096)
        llama_test_toks_chunk_embedded(sentencepiece    ${TOKS_EMBEDDED_SPM} ggml-vocab-phi-3.gguf    phi-3-mini-4k-instruct "")
        llama_test_toks_chunk_embedded(sentencepiece-4k ${TOKS_EMBEDDED_SPM} ggml-vocab-phi-3.gguf    phi-3-mini-4k-instruct 4096)
        llama_test_toks_chunk_embedded(mistral-4k       ${TOKS_EMBEDDED_SPM} ggml-vocab-mistral-7b.gguf mistral-7b-v0.1      4096)
    endif()
endif()

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    # the batch form of the rerank prompt against the per-document form: a toks vocab and two native ones with [SEP]
    llama_build_and_test(test-server-rerank-batch.cpp  LABEL behavior
        ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen38.gguf ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf
             ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    target_include_directories(test-server-rerank-batch PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-rerank-batch PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

# fork: test-llama-archs sub-tests and the tests built on its synthetic models
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # DFlash layer-input extraction consistency (M1/M2) and the backend-sampling
    # multi-output guard (B1 regression); both CPU-only, no fixtures needed.
    llama_test(test-llama-archs NAME test-layer-inp-extraction
        ARGS --extract-test -s 1068021971)
    llama_test(test-llama-archs NAME test-backend-sampling-multi-output
        ARGS --backend-sampling-test -s 1068021971)
    llama_test(test-llama-archs NAME test-ssm-beta-alpha-cat-model
        ARGS --ssm-ab-test -s 1068021971)
    llama_test(test-llama-archs NAME test-multi-seq-weight-mm
        ARGS --multi-seq-mm-test -s 1068021971)
    llama_test(test-llama-archs NAME test-scattered-seq
        ARGS --scattered-seq-test -s 1068021971)

    if (GGML_METAL)
        llama_test(test-llama-archs NAME test-qwen4exp-mtp-metal
            ARGS -a qwen4exp -s 1068021971)
        set_tests_properties(test-qwen4exp-mtp-metal PROPERTIES
            ENVIRONMENT "GGML_METAL_TENSOR_DISABLE=1")
    endif()

    # fork: standalone recurrent rollback test, kept for the checkpoint buffer check (upstream folded the rest into test-llama-context)
    llama_build(test-recurrent-state-rollback.cpp)
    llama_test(
        test-recurrent-state-rollback
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-nemotron-h
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-nemotron-h PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # byte-exact partial-accept recurrent-state rollback for every arch on the
    # RS rollback allow-list (llm_arch_supports_rs_rollback); builds its own
    # synthetic fixtures in-process via the test-llama-archs machinery
    llama_build_and_test(test-rs-rollback-exact.cpp)
    llama_build_and_test(test-rs-window-ngram.cpp)

    # byte-exact state save/load through the batched async io path and the
    # pinned host-buffer prompt-cache destinations; builds its
    # own synthetic qwen35, llama and gemma3 fixtures in-process
    llama_build_and_test(test-state-save-load-exact.cpp)

    # the parallel KQ mask fill of a unified multi-sequence KV cache gives the logits of the serial fill
    llama_build_and_test(test-kq-mask-parallel.cpp)

    # per-sequence block placement in a KV cache shared by several sequences: block purity, off switch, tail removal,
    # release and refill, capacity (CPU, forced); "auto" runs the default-on gate on the build's own devices
    llama_build_and_test(test-kv-seq-blocks.cpp)
    llama_test(test-kv-seq-blocks NAME test-kv-seq-blocks-auto ARGS auto)
endif()

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-ssm-beta-alpha-cat.cpp)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_test_cmd(
    ${CMAKE_COMMAND}
    NAME test-convert-hf-to-gguf-options
    ARGS
        "-DCONVERTER=${PROJECT_SOURCE_DIR}/convert_hf_to_gguf.py"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test-convert-hf-to-gguf-options.cmake
)
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)

# CPU end-to-end draft -> verify -> accept loop for the DFlash1 / DSpark block
# drafters on tiny synthetic models (greedy losslessness vs plain decoding,
# both DSpark anchor formats, backend sampling on and off)
llama_build_and_test(test-dflash-e2e.cpp)
llama_build_and_test(test-actual-reasoning-effort-clamp.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kv-occupancy.cpp)
llama_build_and_test(test-common-state-alloc.cpp)
add_executable(test-server-task test-server-task.cpp)
target_include_directories(test-server-task PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_link_libraries(test-server-task PRIVATE server-context cpp-httplib)
if (LLAMA_TESTS_INSTALL)
    install(TARGETS test-server-task RUNTIME)
endif()
llama_test(test-server-task)

add_executable(test-server-prefill-budget test-server-prefill-budget.cpp)
target_include_directories(test-server-prefill-budget PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
llama_test(test-server-prefill-budget)

add_executable(test-server-spec-policy test-server-spec-policy.cpp)
target_include_directories(test-server-spec-policy PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
llama_test(test-server-spec-policy)

add_executable(test-server-mem-guard test-server-mem-guard.cpp)
target_include_directories(test-server-mem-guard PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR})
target_link_libraries(test-server-mem-guard PRIVATE ggml)
llama_test(test-server-mem-guard)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

# host-only: per-arch thresholds of the int8 prefill GEMMs' mbarrier-ring gate (ggml-cuda/gemm-ring-gate.h), no GPU
llama_build_and_test(test-cuda-gemm-ring-gate.cpp)
target_include_directories(test-cuda-gemm-ring-gate PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)

# Actual fork: unit tests for the actual-server engine modules; synthetic
# GGUFs and pure JSON, no model download
llama_build_and_test(test-actual-policy.cpp)
target_include_directories(test-actual-policy PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_link_libraries(test-actual-policy PRIVATE server-context)

llama_build_and_test(test-actual-responses.cpp)
target_include_directories(test-actual-responses PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_link_libraries(test-actual-responses PRIVATE server-context)

# Actual fork: model-backed actual-server HTTP tests; the actual-server binary path and
# the model files are passed explicitly (see the usage line in each file).
# They spawn the server with fork/exec, so they build on POSIX hosts only.
if (NOT WIN32)
    llama_build(test-actual-server-dspark.cpp)
    target_include_directories(test-actual-server-dspark PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-actual-server-dspark PRIVATE server-context cpp-httplib)

    llama_build(test-actual-server-laya.cpp)
    target_include_directories(test-actual-server-laya PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-actual-server-laya PRIVATE server-context cpp-httplib)
endif()

# runs on the generated llama-dense model (fixture speculative-model) instead of a downloaded one
llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"
    ARGS -m "${SPEC_TARGET_DIR}/llama-dense.gguf" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED speculative-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL quantize  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the rollback-window load check must use the clamped ubatch
llama_build_and_test(test-effective-ubatch.cpp)
# malformed d2t is refused at load, not GGML_ABORT at graph build
llama_build_and_test(test-dflash-d2t-load.cpp)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)
llama_test(test-backend-ops)
# the K-quant MUL_MAT cases again with the fused Q4_K/Q6_K -> f16 GEMM forced on (the default on sm_120 and GB10)
# and forced off (GB10's MMQ route, sm_120's dequant + f16 cuBLAS route); the env is read once per process, hence separate tests. The kernel only
# runs on sm_120 and GB10; elsewhere both repeat the default route.
if (GGML_CUDA)
    llama_test(test-backend-ops NAME test-backend-ops-cuda-kqf16
               ARGS test -b CUDA0 -o MUL_MAT -p "type_a=q[46]_K")
    set_tests_properties(test-backend-ops-cuda-kqf16 PROPERTIES ENVIRONMENT "GGML_CUDA_Q4K_F16_FUSED=1;GGML_CUDA_Q4K_SOA=0")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-kqf16-off
               ARGS test -b CUDA0 -o MUL_MAT -p "type_a=q[46]_K")
    set_tests_properties(test-backend-ops-cuda-kqf16-off PROPERTIES ENVIRONMENT "GGML_CUDA_Q4K_F16_FUSED=0;GGML_CUDA_Q4K_SOA=0")
    # the int8 Q4_K GEMM cases (plain, ragged, sliced, FFN arms, views) at the default environment, its default route
    # on GB10 and sm_120; the two kqf16 tests above force it off so kqf16 and MMQ stay covered there.
    # GGML_TEST_Q4K_REQUIRED turns a disabled GEMM on GB10 or sm_120 into a failure instead of "not supported". On
    # sm_120 the cases assert the slice cap both ways: batches of whole 2048-token slices must run the GEMM, every
    # other batch (512, 2044, 2100, 3000 tokens) must not.
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q4ksoa
               ARGS test -b CUDA0 -o MUL_MAT -p "q4k|one_hot")
    set_tests_properties(test-backend-ops-cuda-q4ksoa PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=unset:;GGML_TEST_Q4K_REQUIRED=set:1")
    # the same GEMM cases with sm_120's slice cap lifted (GGML_CUDA_Q4K_SOA_MIN_SLICE=0), so the GEMM's sub-2048 and
    # ragged launches stay covered there; and with a value that is not a decimal integer, which must keep the cap
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q4ksoa-uncapped
               ARGS test -b CUDA0 -o MUL_MAT -p "q4k_(gemm|ffn)")
    set_tests_properties(test-backend-ops-cuda-q4ksoa-uncapped PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=set:0;GGML_TEST_Q4K_REQUIRED=set:1")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q4ksoa-min-slice-text
               ARGS test -b CUDA0 -o MUL_MAT -p "q4k_gemm,n=2048,k=5120")
    set_tests_properties(test-backend-ops-cuda-q4ksoa-min-slice-text PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=set:off;GGML_TEST_Q4K_REQUIRED=set:1")
    # the Q6_K MUL_MAT cases at the default environment: on GB10 the fused f16 GEMM takes Q6_K from 256 tokens (1536 for
    # weights under 2048 rows), and the route cases fail if a Q6_K op below 2048 tokens lands on the wrong kernel
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q6k
               ARGS test -b CUDA0 -o MUL_MAT -p "type_a=q6_K")
    set_tests_properties(test-backend-ops-cuda-q6k PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_KQF16_Q6K_MIN_NE11=unset:;GGML_CUDA_Q4K_F16_FUSED=unset:")
    # the GB10 prefill activation-format fusion cases (shared images, norm emission, fused gate/up GEMMs, cache keys) at
    # the default environment and with the int8 Q4_K GEMM off, where the fused Q4_K f16 GEMM takes the Q4_K blocks
    llama_test(test-backend-ops NAME test-backend-ops-cuda-pf
               ARGS test -b CUDA0 -o MUL_MAT -p "pf_|kqf16_ffn,|rms_silu_projection")
    set_tests_properties(test-backend-ops-cuda-pf PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=unset:")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-pf-q4k-off
               ARGS test -b CUDA0 -o MUL_MAT -p "pf_|kqf16_ffn,|rms_silu_projection")
    set_tests_properties(test-backend-ops-cuda-pf-q4k-off PROPERTIES ENVIRONMENT GGML_CUDA_Q4K_SOA=0)
    # the few-row MMQ cases (ggml-cuda/mmq-few.cu) at the default environment (the measured routes of the device, none
    # off GB10; the plain test-backend-ops ctest is excluded on GB10), with every mat-mul the kernel supports routed to
    # it, so each type and column-group count stays covered on devices whose routes skip it, with upstream's ranges
    # (GGML_CUDA_MMQ_FEW=upstream), and the quantized MUL_MAT cases with the
    # kernel off (the weight types it reads), where it must never launch and MMVQ / MMQ keep their coverage
    llama_test(test-backend-ops NAME test-backend-ops-cuda-mmq-few
               ARGS test -b CUDA0 -o MUL_MAT -p "mmq_few|^type_w=.*,t=(4|13|21)$")
    set_tests_properties(test-backend-ops-cuda-mmq-few PROPERTIES ENVIRONMENT_MODIFICATION "GGML_CUDA_MMQ_FEW=unset:")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-mmq-few-all
               ARGS test -b CUDA0 -o MUL_MAT -p "mmq_few|^type_w=.*,t=(4|13|21)$")
    set_tests_properties(test-backend-ops-cuda-mmq-few-all PROPERTIES ENVIRONMENT GGML_CUDA_MMQ_FEW=all)
    llama_test(test-backend-ops NAME test-backend-ops-cuda-mmq-few-upstream
               ARGS test -b CUDA0 -o MUL_MAT -p "mmq_few|^type_w=.*,t=(4|13|21)$")
    set_tests_properties(test-backend-ops-cuda-mmq-few-upstream PROPERTIES ENVIRONMENT GGML_CUDA_MMQ_FEW=upstream)
    llama_test(test-backend-ops NAME test-backend-ops-cuda-mmq-few-off
               ARGS test -b CUDA0 -o MUL_MAT -p "mmq_few|type_a=(q8_0|q3_K|q4_K|q5_K|q6_K|iq3_s|iq4_nl|iq4_xs),|^type_w=.*,t=(4|13|21)$")
    set_tests_properties(test-backend-ops-cuda-mmq-few-off PROPERTIES ENVIRONMENT GGML_CUDA_MMQ_FEW=0)
    # the Q8_0 MUL_MAT cases with the Q8_0 SoA layout forced off, so the GGUF-layout MMQ/MMVQ readers stay covered
    # on sm_120 and GB10, where the layout is the default
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q8soa-off
               ARGS test -b CUDA0 -o MUL_MAT -p "type_a=q8_0")
    set_tests_properties(test-backend-ops-cuda-q8soa-off PROPERTIES ENVIRONMENT GGML_CUDA_Q8_0_SOA=0)
    # the Q8_0 MUL_MAT and SoA cases (padded GEMM, shared X cache, fusion arms, GET_ROWS) at the default
    # environment, the SoA layout's default route on sm_120 and GB10 (the plain test-backend-ops ctest is excluded on GB10)
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q8soa
               ARGS test -b CUDA0 -o MUL_MAT,GET_ROWS -p "type_a=q8_0|^(n=|n_embd=)")
    set_tests_properties(test-backend-ops-cuda-q8soa PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q8_0_SOA=unset:;GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11=unset:;GGML_CUDA_Q8_0_SOA_GEMM_MAX_NE11=unset:")
    # the GB10 mbarrier-ring GEMM cases (Q8_0 SoA plain and FFN arms, int8 Q4_K plain, view and FFN arms) with the ring
    # kernels' debug stall: one warp per CTA sleeps before issuing each refill and after each stage's full wait, so a
    # full barrier that passes readers before every copy landed, or a slot released before its last fragment load, is
    # caught on every run instead of at rare timings. On sm_120 the cases the GEMMs take there run the same way; elsewhere
    # they repeat the default route (gemm_ring reports "needs GB10, or sm_120 ...").
    llama_test(test-backend-ops NAME test-backend-ops-cuda-gemm-ring-stall
               ARGS test -b CUDA0 -o MUL_MAT -p "gemm_ring|q4k_(gemm|ffn|view)|soa_ffn_exact|^n_embd=2048,n_ff=4096,t=(2044|2048|3072|4096)")
    set_tests_properties(test-backend-ops-cuda-gemm-ring-stall PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_RING_DEBUG_STALL=set:1;GGML_CUDA_GEMM_RING=unset:;GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=unset:;GGML_CUDA_Q8_0_SOA=unset:;GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11=unset:;GGML_CUDA_Q8_0_SOA_GEMM_MAX_NE11=unset:;GGML_TEST_Q4K_REQUIRED=set:1")
    # a GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11 override below one token tile still keeps a 64-token batch off the GEMM
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q8soa-min-ne11
               ARGS test -b CUDA0 -o MUL_MAT -p "^n=5120,k=5120,t=(64|300)$")
    set_tests_properties(test-backend-ops-cuda-q8soa-min-ne11 PROPERTIES ENVIRONMENT GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11=1)
    # the GDN and conv-state cases; the plain test-backend-ops ctest is excluded on GB10
    llama_test(test-backend-ops NAME test-backend-ops-cuda-gdn
               ARGS test -b CUDA0 -o GATED_DELTA_NET,SSM_CONV_STATE,CONV_CHAIN_EXACT,SSM_CONV)
    set_tests_properties(test-backend-ops-cuda-gdn PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_DISABLE_FUSION=unset:")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-rms-silu
               ARGS test -b CUDA0 -o MUL,ADD -p "^rms_silu_projection,")
    set_tests_properties(test-backend-ops-cuda-rms-silu PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_DISABLE_FUSION=unset:")
endif()

# the K-quant MUL_MAT cases with the Metal Q4_K/Q6_K tensor GEMM explicitly enabled (env read once per process).
# The kq_exact/kq_paths cases read the path's encode counter and fail when the device has the tensor API but the
# path did not run (a failed self-test included). Without the tensor API they repeat the default route.
if (GGML_METAL)
    llama_test(test-backend-ops NAME test-backend-ops-metal-q4kt
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q[46]_K")
    set_tests_properties(test-backend-ops-metal-q4kt PROPERTIES ENVIRONMENT GGML_METAL_Q4K_TENSOR=1)
    # the same for the Q8_0 variant (GGML_METAL_Q8_0_TENSOR)
    llama_test(test-backend-ops NAME test-backend-ops-metal-q8t
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q8_0")
    set_tests_properties(test-backend-ops-metal-q8t PROPERTIES ENVIRONMENT GGML_METAL_Q8_0_TENSOR=1)
    # the tensor GEMM is on by default; keep kernel_mul_mm covered for these types on tensor-API devices
    llama_test(test-backend-ops NAME test-backend-ops-metal-kq-off
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q(4_K|6_K|8_0)")
    set_tests_properties(test-backend-ops-metal-kq-off PROPERTIES ENVIRONMENT "GGML_METAL_Q4K_TENSOR=0;GGML_METAL_Q8_0_TENSOR=0")
    # the tensor GEMM's bitwise mode (every row the half operand cannot hold exactly takes the f32 operand)
    llama_test(test-backend-ops NAME test-backend-ops-metal-kq-exact
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q(4_K|6_K|8_0)")
    set_tests_properties(test-backend-ops-metal-kq-exact PROPERTIES ENVIRONMENT GGML_METAL_Q4KT_EXACT=1)
    # ops of 17..63 tokens take the tensor GEMM by default; keep kernel_mul_mm covered for them on tensor-API devices
    llama_test(test-backend-ops NAME test-backend-ops-metal-kq-min64
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q(4_K|6_K|8_0)")
    set_tests_properties(test-backend-ops-metal-kq-min64 PROPERTIES ENVIRONMENT GGML_METAL_Q4KT_MIN_NE11=64)
    # the int8 Q8_0 GEMM and its fused FFN are opt-in (GGML_METAL_Q8_0_INT8); on a GPU without the tensor API the
    # cases that require them report "not supported"
    llama_test(test-backend-ops NAME test-backend-ops-metal-q8i
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q8_0|q8_ffn")
    set_tests_properties(test-backend-ops-metal-q8i PROPERTIES ENVIRONMENT GGML_METAL_Q8_0_INT8=1)
    # prefill flash attention runs on the tensor API by default; keep the simdgroup kernel covered for f16 K/V
    # (GGML_METAL_TENSOR_DISABLE turns every tensor-API kernel off, there is no switch for flash attention alone)
    llama_test(test-backend-ops NAME test-backend-ops-metal-fa-off
               ARGS test -b MTL0 -o FLASH_ATTN_EXT -p "type_K=f16")
    set_tests_properties(test-backend-ops-metal-fa-off PROPERTIES ENVIRONMENT GGML_METAL_TENSOR_DISABLE=1)
endif()

# the tensor API kernels come from a separate metallib - check they produce correct results
# ref: https://github.com/ggml-org/llama.cpp/issues/27473
if (GGML_METAL AND NOT GGML_METAL_EMBED_LIBRARY)
    llama_test(test-backend-ops NAME test-backend-ops-metallib-tensor
               ARGS test -b MTL0 -o MUL_MAT,FLASH_ATTN_EXT -p "type_a=q6_K|type_K=f16")
    # the tensor GEMM's lazily compiled sources (METALLIB_KERNEL_SOURCES_LAZY) are not next to the build tree's binaries
    set_tests_properties(test-backend-ops-metallib-tensor PROPERTIES ENVIRONMENT
        "GGML_METAL_TENSOR_ENABLE=1;GGML_METAL_PATH_RESOURCES=${CMAKE_SOURCE_DIR}/ggml/src/ggml-metal")
endif()

llama_build(test-backend-allreduce.cpp LINK ggml)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp)

llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")
# parallel slot sampling against the serial path, on the generated llama-dense model (fixture speculative-model)
llama_build_and_test(test-sampler-multi.cpp     LABEL "main behavior"  ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-sampler-multi PROPERTIES FIXTURES_REQUIRED speculative-model)

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # an async copy behind several seconds of queued work, within one Metal backend and between two
    llama_build_and_test(test-metal-cpy-async.cpp)
    # a failed command buffer is reported once and the backend then works again
    llama_build_and_test(test-metal-recover.cpp)
    # the block map of a partial query tile keeps the flash attention output bitwise
    llama_build_and_test(test-metal-fa-partial.cpp)
    # the two K/V read forms of the one-row flash attention kernels give the same bits
    llama_build_and_test(test-metal-fa-vec-row-list.cpp)
endif()

if (APPLE AND GGML_METAL AND NOT GGML_BACKEND_DL)
    llama_build(test-metal-mma-rows.cpp)
    llama_test(test-metal-mma-rows NAME test-metal-mma-rows-32)
    set_tests_properties(test-metal-mma-rows-32 PROPERTIES ENVIRONMENT GGML_METAL_MMA_ROWS_MAX=32)
    llama_test(test-metal-mma-rows NAME test-metal-mma-rows-64)
    set_tests_properties(test-metal-mma-rows-64 PROPERTIES ENVIRONMENT GGML_METAL_MMA_ROWS_MAX=64)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Need non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

if (GGML_CUDA)
    llama_build_and_test(test-cuda-weight-lifecycle.cpp)
    set_tests_properties(test-cuda-weight-lifecycle PROPERTIES SKIP_RETURN_CODE 77)
    # masked-chunk skip of the mma flash attention kernel: bit-identical to GGML_CUDA_FA_SKIP_MASKED=0
    llama_build_and_test(test-cuda-fattn-skip.cpp)
    set_tests_properties(test-cuda-fattn-skip PROPERTIES SKIP_RETURN_CODE 77)
    # Stream-K block count of the mma flash attention kernel on DGX Spark: aligned launches, declined launches bit-identical
    llama_build_and_test(test-cuda-fattn-align.cpp)
    set_tests_properties(test-cuda-fattn-align PROPERTIES SKIP_RETURN_CODE 77)
endif()
