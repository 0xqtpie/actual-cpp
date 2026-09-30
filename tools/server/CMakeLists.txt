include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    aci-batcher.cpp
    aci-laya.cpp
    ../laya/laya.cpp
    ../laya/laya-decision.cpp
    aci-batcher.h
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-context.cpp
    server-context.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ../laya)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})

if (ACI_SERVER_CONTEXT_ONLY)
    return()
endif()

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${CMAKE_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# aci-server executable (fork-renamed from llama-server)

set(TARGET aci-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# aci-batcher-teardown-stress: UAF drain stress harness (off by default).
# Enable with -DACI_BUILD_BATCHER_STRESS=ON to build a small program that
# races aci_batcher_free against N in-flight aci_batcher_chat threads.
if(ACI_BUILD_BATCHER_STRESS)
    set(TARGET aci-batcher-teardown-stress)
    add_executable(${TARGET} aci-batcher-teardown-stress.cpp)
    target_link_libraries(${TARGET} PRIVATE server-context llama-common)
    target_compile_features(${TARGET} PRIVATE cxx_std_17)
    install(TARGETS ${TARGET} RUNTIME)
endif()
