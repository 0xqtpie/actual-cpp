include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    actual-engine.cpp
    actual-engine.h
    actual-laya.cpp
    actual-laya.h
    actual-policy.cpp
    actual-policy.h
    actual-responses.cpp
    actual-responses.h
    ../laya/laya.cpp
    ../laya/laya-decision.cpp
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ../laya)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash)

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    actual-http.cpp
    actual-http.h
    actual-parent.cpp
    actual-parent.h
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
    server-service.cpp
    server-service.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ../laya ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# actual-server executable (fork-renamed from llama-server)

set(TARGET actual-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# llama-server: upstream's name for the same executable, next to actual-server, so that upstream's docs,
# scripts and server tests work unchanged. A symlink, or a copy on Windows.
set(LLAMA_SERVER_ALIAS "$<TARGET_FILE_DIR:actual-server>/llama-server${CMAKE_EXECUTABLE_SUFFIX}")
if (WIN32)
    set(LLAMA_SERVER_ALIAS_CMD copy_if_different "$<TARGET_FILE:actual-server>" "${LLAMA_SERVER_ALIAS}")
else()
    set(LLAMA_SERVER_ALIAS_CMD create_symlink "$<TARGET_FILE_NAME:actual-server>" "${LLAMA_SERVER_ALIAS}")
endif()
add_custom_target(llama-server ALL
    COMMAND ${CMAKE_COMMAND} -E ${LLAMA_SERVER_ALIAS_CMD}
    VERBATIM)
add_dependencies(llama-server actual-server)
install(PROGRAMS "${LLAMA_SERVER_ALIAS}" TYPE BIN)

# Actual fork: portable Linux engine bundles (set by the Actual client's SDK
# build). The bundle is built on a newer distro than the
# oldest one the Actual client supports (Ubuntu 22.04, glibc 2.35), so the
# executable carries its own libstdc++/libgcc and the glibc compatibility
# shim (actual-glibc-compat.c). Static builds only: a shared-library build would
# need the shim and a private libstdc++ in every library.
option(ACI_PORTABLE_LINUX "actual-server: run on an older glibc than the build host (static Linux builds)" OFF)
if (ACI_PORTABLE_LINUX)
    if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "ACI_PORTABLE_LINUX applies to Linux builds only")
    endif()
    if (BUILD_SHARED_LIBS)
        message(FATAL_ERROR "ACI_PORTABLE_LINUX requires BUILD_SHARED_LIBS=OFF")
    endif()
    target_sources(actual-server PRIVATE actual-glibc-compat.c)
    set_source_files_properties(actual-glibc-compat.c PROPERTIES COMPILE_OPTIONS "-std=gnu17;-U_GNU_SOURCE")
    target_link_options(actual-server PRIVATE -static-libstdc++ -static-libgcc)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64|arm64)$")
        target_link_options(actual-server PRIVATE "LINKER:--wrap=fmod" "LINKER:--wrap=fmodf")
    endif()
endif()
