# Verifies a frozen toks challenge, then runs test-tokenizer-toks on it.
#   cmake -DDIR=<challenge> -DROOT=<pinned sha256 of SHA256SUMS> -DGGUF=<vocab> -DGGUF_SHA256=<pinned>
#         -DFAMILY=<name> -DEXPECT=<toks|native-fails> -DBIN=<test-tokenizer-toks> -P check.cmake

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

execute_process(COMMAND "${BIN}" "${DIR}" "${FAMILY}" "${GGUF}" "${EXPECT}" RESULT_VARIABLE rc)
if (NOT rc EQUAL 0)
    message(FATAL_ERROR "test-tokenizer-toks ${FAMILY} ${EXPECT}: failed (${rc})")
endif()
