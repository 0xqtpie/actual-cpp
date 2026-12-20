# Fails when src/llama-toks.cpp's k_verified lists a pre-tokenizer that no toks challenge test judges.
# usage: cmake -DSRC=<llama-toks.cpp> "-DCOVERED=<pre;pre;...>" ["-DCOVERED_EXTERNAL=<pre;pre;...>"]
#              [-DVOCAB_DIR=<dir>] -P toks-coverage.cmake
#
# COVERED           pre-tokenizers judged on a vocab in models/: their tests always run
# COVERED_EXTERNAL  pre-tokenizers judged on a vocab that is not in the tree: their tests run only when the build was
#                   configured with ACI_TOKS_VOCAB_DIR (passed here as VOCAB_DIR) and are reported as skipped otherwise
# A vocab without tokenizer.ggml.pre has the empty pre-tokenizer name; it is listed as no-pre.

cmake_minimum_required(VERSION 3.14)

file(READ ${SRC} src)
string(FIND "${src}" "k_verified[] = {" begin)
if (begin EQUAL -1)
    message(FATAL_ERROR "k_verified table not found in ${SRC}")
endif()
string(SUBSTRING "${src}" ${begin} -1 table)
string(FIND "${table}" "};" end)
string(SUBSTRING "${table}" 0 ${end} table)

string(REGEX MATCHALL "{ \"[^\"]*\", +0x[0-9a-f]+ull" entries "${table}")
string(REGEX MATCHALL "0x[0-9a-f]+ull" fingerprints "${table}")
list(LENGTH entries n)
list(LENGTH fingerprints n_fingerprints)
if (n EQUAL 0)
    message(FATAL_ERROR "no k_verified entries parsed from ${SRC}")
endif()
if (NOT n EQUAL n_fingerprints)
    message(FATAL_ERROR "k_verified has ${n_fingerprints} fingerprints but ${n} entries were parsed from ${SRC}")
endif()

set(missing "")
set(external "")
foreach (e IN LISTS entries)
    string(REGEX REPLACE "^{ \"([^\"]*)\".*" "\\1" pre "${e}")
    if (pre STREQUAL "")
        set(pre no-pre)
    endif()
    if (pre IN_LIST COVERED)
        continue()
    endif()
    if (pre IN_LIST COVERED_EXTERNAL)
        list(APPEND external ${pre})
    else()
        list(APPEND missing ${pre})
    endif()
endforeach()
list(REMOVE_DUPLICATES external)

if (missing)
    message(FATAL_ERROR "k_verified pre-tokenizers without a toks challenge test: ${missing}. Add the family to a frozen "
                        "challenge, register its test in tests/CMakeLists.txt and list it in COVERED.")
endif()
message(STATUS "all ${n} verified toks vocabs have a challenge test for their pre-tokenizer")
list(LENGTH external n_external)
if (n_external GREATER 0)
    if (VOCAB_DIR)
        message(STATUS "${n_external} pre-tokenizers are judged on vocabs from ${VOCAB_DIR}: ${external}")
    else()
        message(STATUS "NOT JUDGED IN THIS RUN: ${n_external} pre-tokenizers have their vocab outside the tree and their "
                       "tests were skipped (configure with -DACI_TOKS_VOCAB_DIR=<dir>): ${external}")
    endif()
endif()
