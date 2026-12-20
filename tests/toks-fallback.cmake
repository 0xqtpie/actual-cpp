# Builds a GGUF that embeds a tokenizer.json of the embedded challenge and runs a test on it: test-tokenizer-toks-fallback
# or test-tokenizer-toks-chunk.
#   cmake -DDIR=<challenge> -DGGUF=<base vocab> -DTOKENIZER=<name> -DEMBED=<test-tokenizer-toks-embed>
#         -DBIN=<the test> -DEXPECT=<its second argument: same|differs for the fallback test> -DWORK=<scratch dir>
#         -P toks-fallback.cmake

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E tar xf "${DIR}/tokenizers/${TOKENIZER}.tar.xz"
    WORKING_DIRECTORY "${WORK}" RESULT_VARIABLE rc)
if (NOT rc EQUAL 0 OR NOT EXISTS "${WORK}/tokenizer.json")
    message(FATAL_ERROR "cannot extract tokenizers/${TOKENIZER}.tar.xz (${rc})")
endif()
execute_process(COMMAND "${EMBED}" "${GGUF}" "${WORK}/tokenizer.json" "${DIR}/canary/${TOKENIZER}.gguf" "${WORK}/vocab.gguf"
    RESULT_VARIABLE rc)
if (NOT rc EQUAL 0)
    message(FATAL_ERROR "test-tokenizer-toks-embed failed (${rc})")
endif()
execute_process(COMMAND "${BIN}" "${WORK}/vocab.gguf" "${EXPECT}" RESULT_VARIABLE rc)
file(REMOVE_RECURSE "${WORK}")
if (NOT rc EQUAL 0)
    message(FATAL_ERROR "${BIN} ${EXPECT}: failed (${rc})")
endif()
