message(STATUS "Using RPC backend")

ggml_add_backend_library(ggml-rpc
                         ggml-rpc.cpp
                        )

# ACI ring topology extension (pipeline parallelism across ring of workers)
# PUBLIC so that consumers of ggml-rpc (server, rpc-server, tests) also get the define
# and can see the ring API declarations in ggml-rpc.h
option(ACI_RPC_RING "Enable ACI RPC ring topology support" ON)
if (ACI_RPC_RING)
    target_compile_definitions(ggml-rpc PUBLIC ACI_RPC_RING)
    message(STATUS "ACI RPC ring topology: enabled")
endif()

if (WIN32)
    target_link_libraries(ggml-rpc PRIVATE ws2_32)
endif()
