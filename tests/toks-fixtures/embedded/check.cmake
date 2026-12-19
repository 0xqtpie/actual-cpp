# Verifies the frozen embedded-route challenge, builds the test GGUF and runs test-tokenizer-toks on it.
#   cmake -DDIR=<challenge> -DROOT=<pinned sha256 of SHA256SUMS> -DGGUF=<base vocab> -DGGUF_SHA256=<pinned>
#         -DFAMILY=<expected ids to judge by> -DTOKENIZER=<tokenizers/<name>.tar.xz to embed>
#         -DCANARY=<canary/<name>.gguf to add, or none> -DEDITS=<comma-separated test-tokenizer-toks-embed edits, or none>
#         -DEXPECT=<embedded|embedded-refused|native|native-fails> -DREASON=<text the refusal must contain>
#         -DFALLBACK=<native|family> -DEMBED=<test-tokenizer-toks-embed> -DBIN=<test-tokenizer-toks> -DWORK=<scratch dir>
#         -P check.cmake

file(SHA256 "${DIR}/SHA256SUMS" root)
if (NOT root STREQUAL ROOT)
    message(FATAL_ERROR "challenge root ${root} is not the pinned ${ROOT}: the challenge changed")
endif()

file(STRINGS "${DIR}/SHA256SUMS" lines)
foreach (line IN LISTS lines)
    if (NOT line MATCHES "^([0-9a-f]+)  (.+)$")
        message(FATAL_ERROR "malformed SHA256SUMS line: ${line}")
    endif()
    set(want "${CMAKE_MATCH_1}")
    set(rel  "${CMAKE_MATCH_2}")
    file(SHA256 "${DIR}/${rel}" got)
    if (NOT got STREQUAL want)
        message(FATAL_ERROR "challenge file ${rel} changed")
    endif()
endforeach()

file(SHA256 "${GGUF}" gguf_sha)
if (NOT gguf_sha STREQUAL GGUF_SHA256)
    message(FATAL_ERROR "${GGUF} is not the vocab the challenge was built from")
endif()

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E tar xf "${DIR}/tokenizers/${TOKENIZER}.tar.xz"
    WORKING_DIRECTORY "${WORK}" RESULT_VARIABLE rc)
if (NOT rc EQUAL 0 OR NOT EXISTS "${WORK}/tokenizer.json")
    message(FATAL_ERROR "cannot extract tokenizers/${TOKENIZER}.tar.xz (${rc})")
endif()

set(canary "-")
if (NOT CANARY STREQUAL "none")
    set(canary "${DIR}/canary/${CANARY}.gguf")
endif()
set(edits "")
if (NOT EDITS STREQUAL "none")
    string(REPLACE "," ";" edits "${EDITS}")
endif()
execute_process(COMMAND "${EMBED}" "${GGUF}" "${WORK}/tokenizer.json" "${canary}" "${WORK}/vocab.gguf" ${edits}
    RESULT_VARIABLE rc)
if (NOT rc EQUAL 0)
    message(FATAL_ERROR "test-tokenizer-toks-embed failed (${rc})")
endif()

execute_process(COMMAND "${BIN}" "${DIR}" "${FAMILY}" "${WORK}/vocab.gguf" "${EXPECT}" "${REASON}" "${FALLBACK}"
    RESULT_VARIABLE rc)
file(REMOVE_RECURSE "${WORK}")
if (NOT rc EQUAL 0)
    message(FATAL_ERROR "test-tokenizer-toks ${FAMILY} ${EXPECT}: failed (${rc})")
endif()
