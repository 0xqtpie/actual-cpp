// Actual fork: actual-server pieces that depend on the HTTP layer
// (llama-server-impl): the /v1/responses/compact route and the laya
// decision-model serving mode. See tools/server/README-actual.md.

#pragma once

#include "actual-responses.h"
#include "server-http.h"

struct common_params;

// POST /v1/responses/compact (and /responses/compact) handler factory.
server_http_context::handler_t aci_server_compact_handler(std::shared_ptr<aci_responses_store> store);

// Serve a laya decision model (general.architecture == laya) over HTTP
// without a llama model load. Binds the listener, serves /health with 503
// while the model loads, registers the laya route table, blocks until
// SIGTERM/SIGINT and shuts down cleanly. Returns the process exit code.
int aci_server_run_laya(common_params & params, server_http_context & ctx_http);
