# toks: exact hf tokenizers ids from C + asm kernels. Vendored library sources; see VENDOR.md.
# Built as an object library whose objects go into libllama, so static and shared consumers need no extra link step.

if (NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin|Windows)$")
    message(STATUS "toks: disabled on ${CMAKE_SYSTEM_NAME}; tokenization stays native")
    return()
endif()

if (CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES TOKS_N_ARCH)
    if (NOT TOKS_N_ARCH EQUAL 1)
        message(STATUS "toks: disabled for multi-arch build '${CMAKE_OSX_ARCHITECTURES}'; tokenization stays native")
        return()
    endif()
    set(TOKS_PROC "${CMAKE_OSX_ARCHITECTURES}")
else()
    set(TOKS_PROC "${CMAKE_SYSTEM_PROCESSOR}")
endif()
string(TOLOWER "${TOKS_PROC}" TOKS_PROC)

if (TOKS_PROC MATCHES "^(aarch64|arm64)$")
    set(TOKS_ISA arm64)
elseif (TOKS_PROC MATCHES "^(x86_64|amd64)$")
    set(TOKS_ISA x86_64)
else()
    message(STATUS "toks: disabled on '${TOKS_PROC}' (arm64 and x86-64 only); tokenization stays native")
    return()
endif()

# the asm kernels are GNU-syntax .S files: gcc or clang with the GNU driver (clang-cl and MSVC cannot assemble them)
if (NOT CMAKE_C_COMPILER_ID MATCHES "Clang|GNU" OR CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    message(STATUS "toks: disabled for ${CMAKE_C_COMPILER_ID} (needs gcc or clang); tokenization stays native")
    return()
endif()

enable_language(ASM)

file(GLOB TOKS_C ${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.c
                 ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/*.c
                 ${CMAKE_CURRENT_SOURCE_DIR}/src/gen/*.c
                 ${CMAKE_CURRENT_SOURCE_DIR}/src/par/*.c)
file(GLOB TOKS_S ${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${TOKS_ISA}/*.S)

# every kernel source joins the runtime dispatch as TOKS_HAVE_<NAME>=1 (toks' Makefile rule: k5_avx2.S -> TOKS_HAVE_K5_AVX2)
set(TOKS_HAVE "")
foreach (S ${TOKS_S})
    get_filename_component(N ${S} NAME_WE)
    if (N MATCHES "^k")
        string(TOUPPER ${N} N)
        list(APPEND TOKS_HAVE TOKS_HAVE_${N}=1)
    endif()
endforeach()

add_library(toks OBJECT ${TOKS_C} ${TOKS_S})

target_include_directories(toks PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
                                PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core
                                        ${CMAKE_CURRENT_SOURCE_DIR}/src/platform
                                        ${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${TOKS_ISA})
target_compile_definitions(toks PRIVATE ${TOKS_HAVE})
if (WIN32)
    target_compile_definitions(toks PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

set_target_properties(toks PROPERTIES
    C_STANDARD 17
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    C_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON)

# toks' own library flags without its warning set: the code relies on wrapping arithmetic and no strict aliasing
target_compile_options(toks PRIVATE
    $<$<COMPILE_LANGUAGE:C>:-O3 -fno-strict-aliasing -fwrapv -fno-builtin-strlen -fno-builtin-bcmp -w>)

# toks' Makefile hardening on linux (the asm already carries endbr64 / bti c landing pads) and -pthread for src/par
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if (TOKS_ISA STREQUAL "x86_64")
        target_compile_options(toks PRIVATE $<$<COMPILE_LANGUAGE:C>:-fcf-protection=full>)
    else()
        target_compile_options(toks PRIVATE $<$<COMPILE_LANGUAGE:C>:-mbranch-protection=bti>)
    endif()
endif()
if (NOT WIN32)
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/par/par.c PROPERTIES COMPILE_OPTIONS -pthread)
endif()

license_add_file("toks" "LICENSE")
license_add_file("toks third-party data (Unicode Character Database)" "THIRD_PARTY_NOTICES.md")

message(STATUS "toks: enabled (${TOKS_ISA}, ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION})")
