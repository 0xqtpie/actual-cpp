#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

struct fixture {
    ggml_context * weights_ctx;
    ggml_context * compute_ctx;
    ggml_tensor * weights;
    ggml_tensor * alias;
    ggml_tensor * input;
    ggml_tensor * output;
    ggml_cgraph * graph;
    ggml_backend_buffer_t weights_buffer;
    ggml_backend_buffer_t compute_buffer;

    fixture(ggml_backend_t backend, int rows, int cols, int width, bool weight_usage) {
        weights_ctx = ggml_init({ggml_tensor_overhead()*4, nullptr, true});
        compute_ctx = ggml_init({ggml_tensor_overhead()*8 + 2*ggml_graph_overhead(), nullptr, true});
        weights = ggml_new_tensor_2d(weights_ctx, GGML_TYPE_Q8_0, cols, rows);
        alias = ggml_view_1d(weights_ctx, weights, rows*cols, 0);
        weights_buffer = ggml_backend_alloc_ctx_tensors(weights_ctx, backend);
        GGML_ASSERT(weights_buffer);
        ggml_backend_buffer_set_usage(weights_buffer, weight_usage ? GGML_BACKEND_BUFFER_USAGE_WEIGHTS : GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        input = ggml_new_tensor_2d(compute_ctx, GGML_TYPE_F32, cols, width);
        output = ggml_mul_mat(compute_ctx, weights, input);
        graph = ggml_new_graph(compute_ctx);
        ggml_build_forward_expand(graph, output);
        compute_buffer = ggml_backend_alloc_ctx_tensors(compute_ctx, backend);
        GGML_ASSERT(compute_buffer);
        std::vector<float> data(cols*width);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = std::sin(float(i%193)*0.031f);
        }
        ggml_backend_tensor_set(input, data.data(), 0, data.size()*sizeof(float));
    }
    ~fixture() {
        ggml_backend_buffer_free(compute_buffer);
        ggml_backend_buffer_free(weights_buffer);
        ggml_free(compute_ctx);
        ggml_free(weights_ctx);
    }
    std::vector<float> run(ggml_backend_t backend) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        std::vector<float> data(ggml_nelements(output));
        ggml_backend_tensor_get(output, data.data(), 0, ggml_nbytes(output));
        return data;
    }
};

static std::vector<uint8_t> weights(int rows, int cols, int phase) {
    std::vector<float> data(size_t(rows)*cols);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::cos(float((i + phase*31)%251)*0.023f)*(phase + 1);
    }
    std::vector<uint8_t> packed(ggml_row_size(GGML_TYPE_Q8_0, cols)*rows);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, data.data(), packed.data(), 0, rows, cols, nullptr);
    return packed;
}

static void compare(fixture & candidate, fixture & reference, ggml_backend_t a, ggml_backend_t b, const char * name) {
    const auto expected = reference.run(a);
    for (int i = 0; i < 4; ++i) {
        const auto actual = candidate.run(i%2 ? b : a);
        double error = 0, scale = 0;
        for (size_t j = 0; j < actual.size(); ++j) {
            GGML_ASSERT(std::isfinite(actual[j]) && std::isfinite(expected[j]));
            error += double(actual[j] - expected[j])*(actual[j] - expected[j]);
            scale += double(expected[j])*expected[j];
        }
        if (error > 1e-10*std::max(1.0, scale)) {
            fprintf(stderr, "%s: normalized squared error %.9g\n", name, error/std::max(1.0, scale));
            GGML_ABORT("weight buffer output differs from reference");
        }
    }
    printf("PASS %s\n", name);
}

int main(int argc, char ** argv) {
    const bool pressure = argc == 2 && std::strcmp(argv[1], "--pressure") == 0;
    ggml_backend_load_all();
    ggml_backend_dev_t device = ggml_backend_dev_by_name("CUDA0");
    if (!device) {
        fprintf(stderr, "SKIP: CUDA0 unavailable\n");
        return 77;
    }
    ggml_backend_t a = ggml_backend_dev_init(device, nullptr);
    ggml_backend_t b = ggml_backend_dev_init(device, nullptr);
    GGML_ASSERT(a && b);
    for (int cycle = 0; cycle < 3; ++cycle) {
        constexpr int rows = 128, cols = 256;
        fixture candidate(a, rows, cols, 512, true);
        fixture reference(a, rows, cols, 512, false);
        fixture source(a, rows, cols, 512, false);
        for (int mode = 0; mode < 9; ++mode) {
            auto data = weights(rows, cols, mode + cycle);
            const size_t row = ggml_row_size(GGML_TYPE_Q8_0, cols);
            switch (mode) {
                case 0: ggml_backend_tensor_set(candidate.weights, data.data(), 0, data.size()); break;
                case 1: ggml_backend_tensor_set_async(a, candidate.weights, data.data(), 0, data.size()); break;
                case 2: ggml_backend_tensor_set_2d(candidate.weights, data.data(), 0, row, rows, row, row); break;
                case 3: ggml_backend_tensor_set_2d_async(a, candidate.weights, data.data(), 0, row, rows, row, row); break;
                case 4: ggml_backend_tensor_set(candidate.alias, data.data(), 0, data.size()); break;
                case 5:
                    ggml_backend_tensor_set(source.weights, data.data(), 0, data.size());
                    ggml_backend_tensor_copy(source.weights, candidate.weights);
                    break;
                case 6:
                    ggml_backend_tensor_set(source.weights, data.data(), 0, data.size());
                    ggml_backend_tensor_copy_async(a, b, source.weights, candidate.weights);
                    break;
                case 7:
                    std::fill(data.begin(), data.end(), 0);
                    ggml_backend_tensor_memset(candidate.weights, 0, 0, data.size());
                    break;
                case 8:
                    std::fill(data.begin(), data.end(), 0);
                    ggml_backend_buffer_clear(candidate.weights_buffer, 0);
                    break;
            }
            ggml_backend_synchronize(a);
            ggml_backend_synchronize(b);
            ggml_backend_tensor_set(reference.weights, data.data(), 0, data.size());
            char name[80];
            snprintf(name, sizeof(name), "reload=%d mutation=%d shared-context/replay", cycle, mode);
            compare(candidate, reference, a, b, name);
        }
    }
    {
        fixture candidate(a, 128, 256, 512, true);
        fixture reference(a, 128, 256, 512, false);
        fixture source(a, 128, 256, 512, false);
        auto data = weights(128, 256, 1);
        ggml_backend_tensor_set(candidate.weights, data.data(), 0, data.size());
        ggml_backend_tensor_set(reference.weights, data.data(), 0, data.size());
        compare(candidate, reference, a, b, "before graph write");
        data = weights(128, 256, 2);
        ggml_backend_tensor_set(source.weights, data.data(), 0, data.size());
        ggml_backend_tensor_set(reference.weights, data.data(), 0, data.size());
        auto copy = ggml_cpy(candidate.compute_ctx, source.weights, candidate.weights);
        candidate.graph = ggml_new_graph(candidate.compute_ctx);
        ggml_build_forward_expand(candidate.graph, copy);
        ggml_build_forward_expand(candidate.graph, candidate.output);
        compare(candidate, reference, a, b, "graph writes weights");
    }
    {
        fixture candidate(a, 128, 256, 512, true);
        fixture reference(a, 128, 256, 512, false);
        fixture sink(a, 128, 256, 512, false);
        auto data = weights(128, 256, 4);
        ggml_backend_tensor_set(candidate.weights, data.data(), 0, data.size());
        ggml_backend_tensor_set(reference.weights, data.data(), 0, data.size());
        compare(candidate, reference, a, b, "before graph read");
        auto dequant = ggml_view_2d(candidate.compute_ctx, sink.input, 256, 128, sink.input->nb[1], 0);
        auto copy = ggml_cpy(candidate.compute_ctx, candidate.weights, dequant);
        candidate.graph = ggml_new_graph(candidate.compute_ctx);
        ggml_build_forward_expand(candidate.graph, copy);
        ggml_build_forward_expand(candidate.graph, candidate.output);
        compare(candidate, reference, a, b, "graph reads weights");
        std::vector<float> expected(128*256), actual(128*256);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(data.data(), expected.data(), expected.size());
        ggml_backend_tensor_get(dequant, actual.data(), 0, actual.size()*sizeof(float));
        GGML_ASSERT(actual == expected);
    }
    if (pressure) {
        fixture candidate(a, 128, 256, 512, true);
        fixture reference(a, 128, 256, 512, false);
        auto data = weights(128, 256, 3);
        ggml_backend_tensor_set(candidate.weights, data.data(), 0, data.size());
        ggml_backend_tensor_set(reference.weights, data.data(), 0, data.size());
        compare(candidate, reference, a, b, "before memory pressure");
        size_t available, total;
        ggml_backend_dev_memory(device, &available, &total);
        const size_t reserve = std::max(size_t(4) << 30, total/4);
        GGML_ASSERT(available > reserve && reserve > (size_t(1) << 30));
        auto pressure_buffer = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(a), available - reserve + (size_t(64) << 20));
        GGML_ASSERT(pressure_buffer);
        compare(candidate, reference, a, b, "during memory pressure");
        ggml_backend_buffer_free(pressure_buffer);
        compare(candidate, reference, a, b, "after memory pressure");
    }
    for (int width : {1, 511, 512, 513}) {
        fixture candidate(a, 128, 256, width, true);
        fixture reference(a, 128, 256, width, false);
        auto data = weights(128, 256, width);
        ggml_backend_tensor_set(candidate.weights, data.data(), 0, data.size());
        ggml_backend_tensor_set(reference.weights, data.data(), 0, data.size());
        compare(candidate, reference, a, b, "width transition");
    }
    {
        fixture candidate(a, 17408, 5120, 512, true);
        fixture reference(a, 17408, 5120, 512, false);
        for (int phase = 0; phase < 2; ++phase) {
            auto data = weights(17408, 5120, phase);
            ggml_backend_tensor_set(candidate.weights, data.data(), 0, data.size());
            ggml_backend_tensor_set(reference.weights, data.data(), 0, data.size());
            compare(candidate, reference, a, b, "gate/up weight mutation");
        }
    }
    ggml_backend_free(b);
    ggml_backend_free(a);
    printf("PASS: %d lifecycle/fallback cases\n", pressure ? 40 : 37);
}
