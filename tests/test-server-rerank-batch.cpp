// The server formats every document of a rerank request in one call (format_prompts_rerank), which tokenizes the
// query once and the documents as a batch. Each result must be the sequence format_prompt_rerank builds for that
// document by itself.
//
// usage: test-server-rerank-batch <vocab gguf>...

#include "server-common.h"

#include "llama.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab gguf>...\n", argv[0]);
        return 2;
    }
    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    const std::vector<std::string> queries = {
        "what is a panda?",
        "",
        "caf\xc3\xa9 na\xc3\xafve \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e <s> </s> [SEP] <|im_start|>",
    };
    std::vector<std::string> documents = {
        "hi",
        "",
        "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, is a bear species endemic to China.",
        "it is a bear",
        "what is a panda?",
        " leading and trailing spaces ",
        "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x81\xae\xe3\x83\x86\xe3\x82\xad\xe3\x82\xb9\xe3\x83\x88 with [SEP] and <s> and <|im_end|> inside",
    };
    // enough documents, and bytes, for the batch to reach the tokenizer's thread pool
    for (int i = 0; i < 40; ++i) {
        std::string doc;
        for (int k = 0; k < 60 + 7 * i; ++k) {
            doc += "document " + std::to_string(i) + " sentence " + std::to_string(k) + ": pandas eat bamboo. ";
        }
        documents.push_back(doc);
    }

    for (int a = 1; a < argc; ++a) {
        auto mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(argv[a], mparams);
        if (!model) {
            fprintf(stderr, "FAIL: failed to load %s\n", argv[a]);
            return 1;
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const mtmd_helper_init_opt init_opt = {};
        const std::vector<raw_buffer> no_files;
        const std::vector<std::vector<raw_buffer>> no_doc_files(documents.size());

        // one document, three (under the batch path's minimum) and all of them
        for (const size_t n_docs : { (size_t) 1, (size_t) 3, documents.size() }) {
            const std::vector<std::string> docs(documents.begin(), documents.begin() + n_docs);
            const std::vector<std::vector<raw_buffer>> doc_files(no_doc_files.begin(), no_doc_files.begin() + n_docs);
            for (const std::string & query : queries) {
                const std::vector<server_tokens> batch = format_prompts_rerank(model, vocab, nullptr, query, docs, no_files, doc_files, init_opt);
                if (batch.size() != n_docs) {
                    fprintf(stderr, "FAIL: %s: %zu results for %zu documents\n", argv[a], batch.size(), n_docs);
                    return 1;
                }
                for (size_t i = 0; i < n_docs; ++i) {
                    const server_tokens single = format_prompt_rerank(model, vocab, nullptr, query, docs[i], no_files, no_files, init_opt);
                    if (single.get_tokens() != batch[i].get_tokens()) {
                        fprintf(stderr, "FAIL: %s: document %zu of %zu: the batch built %zu tokens, format_prompt_rerank %zu\n", argv[a], i,
                                n_docs, batch[i].get_tokens().size(), single.get_tokens().size());
                        return 1;
                    }
                }
            }
        }
        printf("%s: %zu documents x %zu queries: the batch builds format_prompt_rerank's sequences\n", argv[a], documents.size(), queries.size());
        llama_model_free(model);
    }
    llama_backend_free();
    return 0;
}
