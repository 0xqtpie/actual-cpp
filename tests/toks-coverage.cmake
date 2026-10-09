# Fails when src/llama-toks.cpp's k_verified lists a pre-tokenizer that no toks challenge test judges.
# usage: cmake -DSRC=<llama-toks.cpp> "-DCOVERED=<pre;pre;...>" -P toks-coverage.cmake

cmake_minimum_required(VERSION 3.14)

file(READ ${SRC} src)
string(FIND "${src}" "k_verified[] = {" begin)
if (begin EQUAL -1)
    message(FATAL_ERROR "k_verified table not found in ${SRC}")
endif()
string(SUBSTRING "${src}" ${begin} -1 table)
string(FIND "${table}" "};" end)
string(SUBSTRING "${table}" 0 ${end} table)

string(REGEX MATCHALL "{ \"[^\"]+\", +0x[0-9a-f]+ull" entries "${table}")
list(LENGTH entries n)
if (n EQUAL 0)
    message(FATAL_ERROR "no k_verified entries parsed from ${SRC}")
endif()

set(missing "")
foreach (e IN LISTS entries)
    string(REGEX REPLACE "^{ \"([^\"]+)\".*" "\\1" pre "${e}")
    if (NOT pre IN_LIST COVERED)
        list(APPEND missing ${pre})
    endif()
endforeach()

if (missing)
    message(FATAL_ERROR "k_verified pre-tokenizers without a toks challenge test: ${missing}. Add the family to a frozen "
                        "challenge, register its test in tests/CMakeLists.txt and list it in COVERED.")
endif()
message(STATUS "all ${n} verified toks families have a challenge test")
