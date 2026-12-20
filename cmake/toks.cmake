# toks (vendor/toks) for libllama: toks's own CMakeLists.txt, built as an object library whose objects go into
# libllama (src/CMakeLists.txt), so static and shared consumers link nothing extra.
#
# toks picks a speed class per target (vendor/toks/CMakeLists.txt has the rules): its asm kernels (neon on arm64,
# avx2 on x86-64) or the portable C-only build, which returns the same ids at about half the speed. This file's job
# is that the portable build is never taken where the kernels exist, and never silently:
#   - cl has no assembler for the kernels; a clang-cl beside it has. One is looked up here and handed to toks
#     (TOKS_ASM_COMPILER), so an MSVC x64 build gets the avx2 kernels when clang-cl is installed.
#   - the configure log ends with one "toks:" line naming what was compiled, and a warning when a target that has
#     kernels got the portable build. -DTOKS_PORTABLE=OFF turns that case into a configure error.
#   - ACI_TOKS_BUILD ("asm" or "portable") is compiled into libllama for the load log, and
#     test-tokenizer-toks-tier fails when a target that has kernels binds the scalar tier.

set(TOKS_LIBRARY_TYPE OBJECT CACHE STRING "toks: built into libllama" FORCE)
set(TOKS_BUILD_TESTS  OFF    CACHE BOOL   "toks: its own tests are run in its own repository" FORCE)

# the architecture the C compiler targets, the way vendor/toks/CMakeLists.txt reads it
set(ACI_TOKS_PROCS "")
if (CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_OSX_ARCHITECTURES)
    set(ACI_TOKS_PROCS ${CMAKE_OSX_ARCHITECTURES})
elseif (CMAKE_C_COMPILER_ARCHITECTURE_ID)
    set(ACI_TOKS_PROCS "${CMAKE_C_COMPILER_ARCHITECTURE_ID}")
elseif (CMAKE_GENERATOR_PLATFORM)
    set(ACI_TOKS_PROCS "${CMAKE_GENERATOR_PLATFORM}")
else()
    set(ACI_TOKS_PROCS "${CMAKE_SYSTEM_PROCESSOR}")
endif()
string(TOLOWER "${ACI_TOKS_PROCS}" ACI_TOKS_PROCS)

# does toks have asm kernels for this target? (Windows arm64: the neon kernels have never run there)
set(ACI_TOKS_HAS_KERNELS ON)
if (NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin|Windows)$" OR NOT ACI_TOKS_PROCS)
    set(ACI_TOKS_HAS_KERNELS OFF)
endif()
foreach (P ${ACI_TOKS_PROCS})
    if (NOT P MATCHES "^(x86_64|amd64|x64|aarch64|arm64)$" OR (WIN32 AND P MATCHES "^(aarch64|arm64)$"))
        set(ACI_TOKS_HAS_KERNELS OFF)
    endif()
endforeach()

# cl on x86-64: find a clang-cl to assemble the kernels with. Visual Studio's own ("C++ Clang tools for Windows"
# component) is on PATH inside a developer prompt and under VCINSTALLDIR; a standalone LLVM is under Program Files.
set(ACI_TOKS_CLANG_CL_NOTE "")
if (CMAKE_C_COMPILER_ID STREQUAL "MSVC" AND ACI_TOKS_HAS_KERNELS AND NOT TOKS_PORTABLE STREQUAL "ON")
    if (NOT TOKS_ASM_COMPILER)
        find_program(ACI_TOKS_CLANG_CL clang-cl
                     HINTS "$ENV{VCINSTALLDIR}/Tools/Llvm/x64/bin" "$ENV{ProgramFiles}/LLVM/bin" "$ENV{LLVM_PATH}/bin"
                     DOC "clang-cl, to assemble the toks kernels in an MSVC build")
        if (ACI_TOKS_CLANG_CL)
            set(TOKS_ASM_COMPILER "${ACI_TOKS_CLANG_CL}" CACHE STRING "toks: clang-cl that assembles its kernels" FORCE)
        endif()
    endif()
    if (TOKS_ASM_COMPILER)
        set(ACI_TOKS_CLANG_CL_NOTE ", kernels assembled by ${TOKS_ASM_COMPILER}")
    endif()
endif()

add_subdirectory(vendor/toks)

if (NOT TARGET toks)
    message(STATUS "toks: NOT BUILT for this target (reason above); tokenization stays native")
    return()
endif()

# Rebuild toks when the content of vendor/toks changes, not only when a timestamp does. A re-vendor that unpacks an
# archive can leave sources with the archive's dates, older than the objects of the previous snapshot; the build
# tool then keeps the old kernel objects and links them with the new C, which returns wrong ids. The stamp is the
# sha256 of every vendored file, checked on every build; every toks object depends on it.
set(ACI_TOKS_STAMP ${CMAKE_CURRENT_BINARY_DIR}/vendor/toks/toks_sources.sha256)
get_target_property(ACI_TOKS_ASM_OBJECTS toks TOKS_ASM_OBJECTS)   # clang-cl's kernel objects: custom commands
if (NOT ACI_TOKS_ASM_OBJECTS)
    set(ACI_TOKS_ASM_OBJECTS "")
endif()
add_custom_target(toks_source_stamp
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/vendor/toks -DOUT=${ACI_TOKS_STAMP}
            "-DSTALE=${ACI_TOKS_ASM_OBJECTS}" -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/toks-stamp.cmake
    BYPRODUCTS ${ACI_TOKS_STAMP}
    VERBATIM)
add_dependencies(toks toks_source_stamp)
if (TARGET toks_asm_objects)
    add_dependencies(toks_asm_objects toks_source_stamp)
endif()
get_target_property(ACI_TOKS_SOURCES toks SOURCES)
if (CMAKE_VERSION VERSION_LESS 3.18)
    message(STATUS "toks: CMake ${CMAKE_VERSION} cannot tie the objects to the source stamp (3.18 can): after changing vendor/toks, build from a clean directory")
else()
    set_source_files_properties(${ACI_TOKS_SOURCES} TARGET_DIRECTORY toks PROPERTIES OBJECT_DEPENDS ${ACI_TOKS_STAMP})
endif()

license_add_file("toks" "vendor/toks/LICENSE")
license_add_file("toks third-party data (Unicode Character Database)" "vendor/toks/THIRD_PARTY_NOTICES.md")

# toks marks its portable configuration with the definition TOKS_PORTABLE on every source it compiles
get_target_property(ACI_TOKS_DEFS toks COMPILE_DEFINITIONS)
if ("TOKS_PORTABLE=1" IN_LIST ACI_TOKS_DEFS)
    set(ACI_TOKS_BUILD portable)
else()
    set(ACI_TOKS_BUILD asm)
endif()

if (ACI_TOKS_BUILD STREQUAL "asm")
    message(STATUS "toks: compiled tier = asm kernels (${ACI_TOKS_PROCS}${ACI_TOKS_CLANG_CL_NOTE})")
elseif (NOT ACI_TOKS_HAS_KERNELS)
    message(STATUS "toks: compiled tier = PORTABLE C, scalar only: toks has no asm kernels for ${CMAKE_SYSTEM_NAME} ${ACI_TOKS_PROCS}")
elseif (TOKS_PORTABLE STREQUAL "ON")
    message(STATUS "toks: compiled tier = PORTABLE C, scalar only: asked for with TOKS_PORTABLE=ON (about half the speed of the asm kernels)")
else()
    if (CMAKE_C_COMPILER_ID STREQUAL "MSVC")
        set(ACI_TOKS_FIX "cl cannot assemble them and no clang-cl was found: install Visual Studio's \"C++ Clang tools for Windows\" component or LLVM, or pass -DTOKS_ASM_COMPILER=<path to clang-cl>")
    else()
        set(ACI_TOKS_FIX "the reason is in the 'toks <version>:' line above")
    endif()
    message(STATUS "toks: compiled tier = PORTABLE C, scalar only: SLOW, ${CMAKE_SYSTEM_NAME} ${ACI_TOKS_PROCS} has asm kernels and this build left them out")
    message(WARNING "toks is built WITHOUT its asm kernels on a target that has them (${CMAKE_SYSTEM_NAME} ${ACI_TOKS_PROCS}): "
                    "tokenization returns the same ids at about half the speed, and test-tokenizer-toks-tier fails. "
                    "${ACI_TOKS_FIX}. -DTOKS_PORTABLE=OFF makes this a configure error.")
endif()
