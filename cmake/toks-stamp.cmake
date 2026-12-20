# Run at build time (cmake -P) by the toks_source_stamp target of cmake/toks.cmake:
#   -DSRC=<vendor/toks> -DOUT=<stamp file> [-DSTALE=<objects to delete when the sources changed>]
# Writes the sha256 of every vendored toks source to OUT, and touches OUT only when that changed. Every toks object
# depends on OUT, so the library is rebuilt when the content of vendor/toks changes, whatever the files' timestamps
# say: a re-vendor with tar can leave sources older than the objects built from the previous ones.
file(GLOB_RECURSE FILES LIST_DIRECTORIES false "${SRC}/include/*" "${SRC}/src/*" "${SRC}/CMakeLists.txt")
list(SORT FILES)
set(TEXT "")
foreach (F ${FILES})
    file(SHA256 "${F}" H)
    file(RELATIVE_PATH R "${SRC}" "${F}")
    string(APPEND TEXT "${H}  ${R}\n")
endforeach()
set(OLD "")
if (EXISTS "${OUT}")
    file(READ "${OUT}" OLD)
endif()
if (NOT OLD STREQUAL TEXT)
    if (OLD AND STALE)
        file(REMOVE ${STALE})
    endif()
    file(WRITE "${OUT}" "${TEXT}")
    if (OLD)
        message(STATUS "toks: the vendored sources changed, rebuilding all of toks")
    endif()
endif()
