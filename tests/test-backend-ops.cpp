// This file defines tests for various GGML ops and backends.
// For the forward pass it asserts that the results of multiple backends computing the same GGML ops are consistent.
// For the backward pass it asserts that the gradients from backpropagation are consistent
// with the gradients obtained via the method of finite differences ("grad" mode, this is optional).
// It is also possible to check the performance ("perf" mode).
//
// this file has three sections: Section 1 does general setup, section 2 defines the GGML ops to be tested,
// and section 3 defines which tests to run.
// Quick start for adding a new GGML op: Go to section 2 and create a struct that inherits from test_case,
// then go to section 3 and add an instantiation of your struct.


// ##############################
// ## Section 1: General Setup ##
// ##############################


#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cfloat>
#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <future>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <cctype>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <unordered_map>

#ifdef __EMSCRIPTEN__
#   define N_THREADS 1
#else
#   define N_THREADS std::thread::hardware_concurrency()
#endif

static void init_tensor_uniform(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    size_t nels = ggml_nelements(tensor);
    std::vector<float> data(nels);
    {
        // parallel initialization
        static const size_t n_threads = N_THREADS;

        auto init_thread = [&](size_t start, size_t end) {
            thread_local std::default_random_engine gen(std::random_device{}());
            std::uniform_real_distribution<float> distribution(min, max);
            for (size_t i = start; i < end; i++) {
                data[i] = distribution(gen);
            }
        };

        if (n_threads == 1) {
            init_thread(0, nels);
        } else {
            std::vector<std::future<void>> tasks;
            tasks.reserve(n_threads);
            for (size_t i = 0; i < n_threads; i++) {
                size_t start =     i*nels/n_threads;
                size_t end   = (i+1)*nels/n_threads;
                tasks.push_back(std::async(std::launch::async, init_thread, start, end));
            }
            for (auto & t : tasks) {
                t.get();
            }
        }
    }

    if (tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_I32) {
        ggml_backend_tensor_set(tensor, data.data(), 0, nels * sizeof(float));
    } else if (ggml_is_quantized(tensor->type) || tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16) {
        GGML_ASSERT(nels % ggml_blck_size(tensor->type) == 0);

         // dummy importance matrix
        std::vector<float> imatrix(tensor->ne[0], 1.0f);
        const float * im = imatrix.data();
        if (!ggml_quantize_requires_imatrix(tensor->type)) {
            // when the imatrix is optional, we want to test both quantization with and without imatrix
            // use one of the random numbers to decide
            if (data[0] > 0.5f*(min + max)) {
                im = nullptr;
            }
        }

        std::vector<uint8_t> dataq(ggml_row_size(tensor->type, nels));
        {
            // parallel quantization by block
            size_t blck_size = ggml_blck_size(tensor->type);
            size_t n_blocks = nels / blck_size;

            auto quantize_thread = [&](size_t start, size_t end) {
                ggml_quantize_chunk(tensor->type, data.data(), dataq.data(),
                    start * blck_size, end - start, blck_size, im);
            };

            const size_t min_blocks_per_thread = 1;
            const size_t n_quant_threads = std::min<size_t>(std::max<size_t>(N_THREADS/2, 1),
                                                            std::max<size_t>(1, n_blocks / min_blocks_per_thread));

            if (n_quant_threads == 1) {
                // single-threaded quantization: do all blocks in the current thread
                quantize_thread(0, n_blocks);
            } else {
                std::vector<std::future<void>> tasks;
                tasks.reserve(n_quant_threads);
                for (size_t i = 0; i < n_quant_threads; i++) {
                    size_t start =     i*n_blocks/n_quant_threads;
                    size_t end   = (i+1)*n_blocks/n_quant_threads;
                    tasks.push_back(std::async(std::launch::async, quantize_thread, start, end));
                }
                for (auto & t : tasks) {
                    t.get();
                }
            }
        }
        ggml_backend_tensor_set(tensor, dataq.data(), 0, dataq.size());
    } else if (tensor->type == GGML_TYPE_I8 || tensor->type == GGML_TYPE_I16) {
        // This is going to create some weird integers though.
        ggml_backend_tensor_set(tensor, data.data(), 0, nels * ggml_type_size(tensor->type));
    } else if (tensor->type == GGML_TYPE_I64) {
        // Integers with a size of 8 bytes can be set by mirroring the float data, the specific values are again not really meaningful.
        const size_t nbytes_half = nels * sizeof(float);
        ggml_backend_tensor_set(tensor, data.data(), 0*nbytes_half, nbytes_half);
        ggml_backend_tensor_set(tensor, data.data(), 1*nbytes_half, nbytes_half);
    } else {
        GGML_ABORT("fatal error");
    }
}

// generate an F16 mask where certain blocks are randomly masked with -INF value
static void init_tensor_kq_mask(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS( int32_t, ne, tensor, ne);

    std::vector<float>       data_f32(ne0*ne1*ne2*ne3);
    std::vector<ggml_fp16_t> data_f16(ne0*ne1*ne2*ne3);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(min, max);

    for (size_t i = 0; i < data_f32.size(); i++) {
        data_f32[i] = dis(gen);
    }

    // block size
    const int blck0 = 128;
    const int blck1 = 64;

    // number of INF/zero blocks
    const int n_inf_zero_blocks = 0.2*(ne0*ne1*ne2*ne3)/(blck0*blck1);

    for (int b = 0; b < n_inf_zero_blocks; b++) {
        const int p3 = (rd() % ne3);
        const int p2 = (rd() % ne2);
        const int p1 = (rd() % ne1);
        const int p0 = (rd() % ne0);

        bool inf = rd() & 1;

        for (int i1 = 0; i1 < blck1 && p1 + i1 < ne1; i1++) {
            const int idx = p3*ne2*ne1*ne0 + p2*ne1*ne0 + (p1 + i1)*ne0 + p0;

            for (int i0 = 0; i0 < blck0 && p0 + i0 < ne0; i0++) {
                data_f32[idx + i0] = inf ? -INFINITY : 0.0f;
            }
        }
    }

    ggml_fp32_to_fp16_row(data_f32.data(), data_f16.data(), ne0*ne1*ne2*ne3);

    ggml_backend_tensor_set(tensor, data_f16.data(), 0, data_f16.size()*sizeof(ggml_fp16_t));
}

// generate a lower triangular matrix
static void init_tensor_tril(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(tensor->ne[0] == tensor->ne[1]);

    GGML_TENSOR_LOCALS(int32_t, ne, tensor, ne);
    GGML_TENSOR_LOCALS(size_t, nb, tensor, nb);

    std::vector<float> data_f32(ne0*ne1*ne2*ne3);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(min, max);

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = 0; i1 < ne1; i1++) {
                for (int64_t i0 = 0; i0 < ne0; i0++) {
                    int64_t idx = (i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3) / sizeof(float);
                    if (i0 <= i1) {
                        data_f32[idx] = dis(gen);
                    } else {
                        data_f32[idx] = 0.0f;
                    }
                }
            }
        }
    }

    ggml_backend_tensor_set(tensor, data_f32.data(), 0, ggml_nbytes(tensor));
}

static std::vector<float> tensor_to_float(const ggml_tensor * t) {
    std::vector<float> tv;
    tv.reserve(ggml_nelements(t));

    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));

    const auto * tt = ggml_get_type_traits(t->type);
    size_t bs = ggml_blck_size(t->type);
    std::vector<float> vq(ggml_blck_size(t->type));
    bool quantized = ggml_is_quantized(t->type);

    // access elements by index to avoid gaps in views
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0 += bs) {
                    size_t i = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0/bs*t->nb[0];
                    if (t->type == GGML_TYPE_F16) {
                        tv.push_back(ggml_fp16_to_fp32(*(ggml_fp16_t*)&buf[i]));
                    } else if (t->type == GGML_TYPE_BF16) {
                        tv.push_back(ggml_bf16_to_fp32(*(ggml_bf16_t*)&buf[i]));
                    } else if (t->type == GGML_TYPE_F32) {
                        tv.push_back(*(float *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I64) {
                        tv.push_back((float)*(int64_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I32) {
                        tv.push_back((float)*(int32_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I16) {
                        tv.push_back((float)*(int16_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I8) {
                        tv.push_back((float)*(int8_t *) &buf[i]);
                    } else if (quantized) {
                        tt->to_float(&buf[i], vq.data(), bs);
                        tv.insert(tv.end(), vq.begin(), vq.end());
                    } else {
                        GGML_ABORT("fatal error");
                    }
                }
            }
        }
    }

    return tv;
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const float * a, const float * b, size_t n) {
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < n; i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

// difference between 2 sets (Jaccard distance, 0 - no difference, 1 - no overlap)
template <typename T>
static double jdst(const T * a, const T * b, size_t n) {
    std::unordered_map<T, size_t> set_a;
    std::unordered_map<T, size_t> set_b;

    for (size_t i = 0; i < n; ++i) {
        set_a[a[i]]++;
        set_b[b[i]]++;
    }

    size_t diff = 0;

    for (const auto & p : set_a) {
        const int64_t na = p.second;
        const int64_t nb = set_b.find(p.first) != set_b.end() ? set_b.at(p.first) : 0;

        diff += std::abs(na - nb);
    }

    for (const auto & p : set_b) {
        if (set_a.find(p.first) == set_a.end()) {
            diff += p.second;
        }
    }

    return (double) diff / (2*n);
}

// maximum absolute asymmetry between a and b
// asymmetry: (a - b) / (a + b)
// This is more stable than relative error if one of the values fluctuates towards zero.
// n: number of values to compare.
// expected_vals: optional vector of expected values for a. If expected_vals is not empty, filter out all comparisons where
//     a does not match any of the expected values. Needed for noncontinuous gradients where the numerical calculation can fail.
static double mean_abs_asymm(const float * a, const float * b, const size_t n, const std::vector<float> & expected_vals) {
    double sum = 0.0f;

    size_t nvalid = 0;
    for (size_t i = 0; i < n; i++) {
        if (!expected_vals.empty()) {
            bool matches_any = false;
            for (const float & ev : expected_vals) {
                if (fabsf(a[i] - ev) < 1e-3f) {
                    matches_any = true;
                    break;
                }
            }
            if (!matches_any) {
                continue;
            }
        }

        const float asymm = (a[i] - b[i]) / (a[i] + b[i]);

        sum += fabsf(asymm);
        nvalid++;
    }

    return sum/nvalid;
}

// utils for printing the variables of the test cases

static std::string var_to_str(const std::string & x) {
    return x;
}

template<typename T>
static std::string var_to_str(const T & x) {
    return std::to_string(x);
}

template<typename T, size_t N>
static std::string var_to_str(const T (&x)[N]) {
    std::string s = "[";
    for (size_t i = 0; i < N; i++) {
        if (i > 0) {
            s += ",";
        }
        s += var_to_str(x[i]);
    }
    s += "]";
    return s;
}

template<typename T, size_t N>
static std::string var_to_str(const std::array<T, N> & x) {
    std::string s = "[";
    for (size_t i = 0; i < N; i++) {
        if (i > 0) {
            s += ",";
        }
        s += var_to_str(x[i]);
    }
    s += "]";
    return s;
}

static std::string var_to_str(ggml_type type) {
    return ggml_type_name(type);
}

static std::string var_to_str(ggml_prec prec) {
    return prec == GGML_PREC_F32 ? "f32" : "def";
}

static std::string var_to_str(ggml_op_pool pool) {
    switch (pool) {
        case GGML_OP_POOL_AVG:  return "avg";
        case GGML_OP_POOL_MAX:  return "max";
        default:                return std::to_string(pool);
    }
}

static std::string var_to_str(ggml_scale_mode mode) {
    std::string str;
    switch (mode & 0xFF) {
        case GGML_SCALE_MODE_NEAREST:  str = "nearest"; break;
        case GGML_SCALE_MODE_BILINEAR: str = "bilinear"; break;
        case GGML_SCALE_MODE_BICUBIC:  str = "bicubic"; break;
        default:                       str = std::to_string(mode); break;
    }
    if (mode & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        str += "|align_corners";
    }
    if (mode & GGML_SCALE_FLAG_ANTIALIAS) {
        str += "|antialias";
    }
    return str;
}

#define VAR_TO_STR(x) (#x "=" + var_to_str(x))

#define VARS_TO_STR1(a) VAR_TO_STR(a)
#define VARS_TO_STR2(a, b) VAR_TO_STR(a) + "," + VAR_TO_STR(b)
#define VARS_TO_STR3(a, b, c) VAR_TO_STR(a) + "," + VARS_TO_STR2(b, c)
#define VARS_TO_STR4(a, b, c, d) VAR_TO_STR(a) + "," + VARS_TO_STR3(b, c, d)
#define VARS_TO_STR5(a, b, c, d, e) VAR_TO_STR(a) + "," + VARS_TO_STR4(b, c, d, e)
#define VARS_TO_STR6(a, b, c, d, e, f) VAR_TO_STR(a) + "," + VARS_TO_STR5(b, c, d, e, f)
#define VARS_TO_STR7(a, b, c, d, e, f, g) VAR_TO_STR(a) + "," + VARS_TO_STR6(b, c, d, e, f, g)
#define VARS_TO_STR8(a, b, c, d, e, f, g, h) VAR_TO_STR(a) + "," + VARS_TO_STR7(b, c, d, e, f, g, h)
#define VARS_TO_STR9(a, b, c, d, e, f, g, h, i) VAR_TO_STR(a) + "," + VARS_TO_STR8(b, c, d, e, f, g, h, i)
#define VARS_TO_STR10(a, b, c, d, e, f, g, h, i, j) VAR_TO_STR(a) + "," + VARS_TO_STR9(b, c, d, e, f, g, h, i, j)
#define VARS_TO_STR11(a, b, c, d, e, f, g, h, i, j, k) VAR_TO_STR(a) + "," + VARS_TO_STR10(b, c, d, e, f, g, h, i, j, k)
#define VARS_TO_STR12(a, b, c, d, e, f, g, h, i, j, k, l) VAR_TO_STR(a) + "," + VARS_TO_STR11(b, c, d, e, f, g, h, i, j, k, l)
#define VARS_TO_STR13(a, b, c, d, e, f, g, h, i, j, k, l, m) VAR_TO_STR(a) + "," + VARS_TO_STR12(b, c, d, e, f, g, h, i, j, k, l, m)
#define VARS_TO_STR14(a, b, c, d, e, f, g, h, i, j, k, l, m, n) VAR_TO_STR(a) + "," + VARS_TO_STR13(b, c, d, e, f, g, h, i, j, k, l, m, n)
#define VARS_TO_STR15(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o) VAR_TO_STR(a) + "," + VARS_TO_STR14(b, c, d, e, f, g, h, i, j, k, l, m, n, o)
#define VARS_TO_STR16(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p) VAR_TO_STR(a) + "," + VARS_TO_STR15(b, c, d, e, f, g, h, i, j, k, l, m, n, o, p)

#ifdef GGML_USE_SYCL
static bool inline _isinf(float f) {
    return (*(uint32_t *)&f & 0x7fffffff) == 0x7f800000;
}
#else
static bool inline _isinf(float f) { return std::isinf(f); }
#endif

// accept FLT_MAX as infinity
static bool isinf_or_max(float f) {
    return _isinf(f) || f == FLT_MAX || f == -FLT_MAX;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static bool backend_has_feature(ggml_backend_t backend, const char * feature_name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    auto get_features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    if (!get_features) {
        return false;
    }

    const ggml_backend_feature * features = get_features(reg);
    if (!features) {
        return false;
    }

    for (const ggml_backend_feature * f = features; f->name; ++f) {
        if (strcmp(f->name, feature_name) == 0 && strcmp(f->value, "1") == 0) {
            return true;
        }
    }
    return false;
}

enum test_mode {
    MODE_TEST,
    MODE_PERF,
    MODE_GRAD,
    MODE_SUPPORT,
};

// Output format support similar to llama-bench
enum output_formats { CONSOLE, SQL, CSV };

static const char * output_format_str(output_formats format) {
    switch (format) {
        case CONSOLE:
            return "console";
        case SQL:
            return "sql";
        case CSV:
            return "csv";
        default:
            GGML_ABORT("invalid output format");
    }
}

static bool output_format_from_str(const std::string & s, output_formats & format) {
    if (s == "console") {
        format = CONSOLE;
    } else if (s == "sql") {
        format = SQL;
    } else if (s == "csv") {
        format = CSV;
    } else {
        return false;
    }
    return true;
}

static std::string test_time_now() {
    time_t t = time(NULL);
    struct tm tm_buf;
#ifdef _WIN32
    if (gmtime_s(&tm_buf, &t) != 0) {
        return "";
    }
#else
    if (gmtime_r(&t, &tm_buf) == nullptr) {
        return "";
    }
#endif
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%FT%TZ", &tm_buf) == 0) {
        return "";
    }
    return buf;
}

// Test result structure for SQL output
struct test_result {
    std::string test_time;
    std::string build_commit;
    std::string backend_name;
    std::string op_name;
    std::string op_params;
    std::string test_mode;
    bool        supported;
    bool        passed;
    std::string error_message;
    double      time_us;
    double      flops;
    double      bandwidth_gb_s;
    size_t      memory_kb;
    int         n_runs;
    std::string device_description;
    std::string backend_reg_name;

    test_result() {
        // Initialize with default values
        time_us        = 0.0;
        flops          = 0.0;
        bandwidth_gb_s = 0.0;
        memory_kb      = 0;
        n_runs         = 0;
        supported      = false;
        passed         = false;

        test_time = test_time_now();

        // Set build info
        build_commit = ggml_commit();
    }

    test_result(const std::string & backend_name, const std::string & op_name, const std::string & op_params,
                const std::string & test_mode, bool supported, bool passed, const std::string & error_message = "",
                double time_us = 0.0, double flops = 0.0, double bandwidth_gb_s = 0.0, size_t memory_kb = 0,
                int n_runs = 0, const std::string & device_description = "", const std::string & backend_reg_name = "") :
        backend_name(backend_name),
        op_name(op_name),
        op_params(op_params),
        test_mode(test_mode),
        supported(supported),
        passed(passed),
        error_message(error_message),
        time_us(time_us),
        flops(flops),
        bandwidth_gb_s(bandwidth_gb_s),
        memory_kb(memory_kb),
        n_runs(n_runs),
        device_description(device_description),
        backend_reg_name(backend_reg_name) {
        test_time = test_time_now();

        // Set build info
        build_commit = ggml_commit();
    }

    static const std::vector<std::string> & get_fields() {
        static const std::vector<std::string> fields = {
            "test_time", "build_commit",  "backend_name", "op_name", "op_params",      "test_mode", "supported",
            "passed",    "error_message", "time_us",      "flops",   "bandwidth_gb_s", "memory_kb", "n_runs",
            "device_description", "backend_reg_name"
        };
        return fields;
    }

    enum field_type { STRING, BOOL, INT, FLOAT };

    static field_type get_field_type(const std::string & field) {
        if (field == "supported" || field == "passed") {
            return BOOL;
        }
        if (field == "memory_kb" || field == "n_runs") {
            return INT;
        }
        if (field == "time_us" || field == "flops" || field == "bandwidth_gb_s") {
            return FLOAT;
        }
        return STRING;
    }

    std::vector<std::string> get_values() const {
        return { test_time,
                 build_commit,
                 backend_name,
                 op_name,
                 op_params,
                 test_mode,
                 std::to_string(supported),
                 std::to_string(passed),
                 error_message,
                 std::to_string(time_us),
                 std::to_string(flops),
                 std::to_string(bandwidth_gb_s),
                 std::to_string(memory_kb),
                 std::to_string(n_runs),
                 device_description,
                 backend_reg_name };
    }
};

// Printer classes for different output formats
enum class test_status_t { NOT_SUPPORTED, OK, FAIL, SKIPPED };

struct test_operation_info {
    std::string   op_name;
    std::string   op_params;
    std::string   backend_name;
    test_status_t status = test_status_t::OK;
    std::string   failure_reason;

    // Additional information fields that were previously in separate structs
    std::string error_component;
    std::string error_details;

    // Gradient info
    int64_t     gradient_index = -1;
    std::string gradient_param_name;
    float       gradient_value = 0.0f;

    // MAA error info
    double maa_error     = 0.0;
    double maa_threshold = 0.0;

    // Flags for different types of information
    bool has_error            = false;
    bool has_gradient_info    = false;
    bool has_maa_error        = false;
    bool is_compare_failure   = false;
    bool is_large_tensor_skip = false;

    test_operation_info() = default;

    test_operation_info(const std::string & op_name, const std::string & op_params, const std::string & backend_name,
                        test_status_t status = test_status_t::OK, const std::string & failure_reason = "") :
        op_name(op_name),
        op_params(op_params),
        backend_name(backend_name),
        status(status),
        failure_reason(failure_reason) {}

    // Set error information
    void set_error(const std::string & component, const std::string & details) {
        has_error       = true;
        error_component = component;
        error_details   = details;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set gradient information
    void set_gradient_info(int64_t index, const std::string & param_name, float value) {
        has_gradient_info   = true;
        gradient_index      = index;
        gradient_param_name = param_name;
        gradient_value      = value;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set MAA error information
    void set_maa_error(double error, double threshold) {
        has_maa_error = true;
        maa_error     = error;
        maa_threshold = threshold;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set compare failure
    void set_compare_failure() {
        is_compare_failure = true;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set large tensor skip
    void set_large_tensor_skip() { is_large_tensor_skip = true; }
};

struct test_summary_info {
    size_t tests_passed;
    size_t tests_total;
    bool   is_backend_summary = false;  // true for backend summary, false for test summary

    test_summary_info() = default;

    test_summary_info(size_t tests_passed, size_t tests_total, bool is_backend_summary = false) :
        tests_passed(tests_passed),
        tests_total(tests_total),
        is_backend_summary(is_backend_summary) {}
};

struct testing_start_info {
    size_t device_count;

    testing_start_info() = default;

    testing_start_info(size_t device_count) : device_count(device_count) {}
};

struct backend_init_info {
    size_t      device_index;
    size_t      total_devices;
    std::string device_name;
    bool        skipped = false;
    std::string skip_reason;
    std::string description;
    size_t      memory_total_mb = 0;
    size_t      memory_free_mb  = 0;
    bool        has_memory_info = false;

    backend_init_info() = default;

    backend_init_info(size_t device_index, size_t total_devices, const std::string & device_name, bool skipped = false,
                      const std::string & skip_reason = "", const std::string & description = "",
                      size_t memory_total_mb = 0, size_t memory_free_mb = 0, bool has_memory_info = false) :
        device_index(device_index),
        total_devices(total_devices),
        device_name(device_name),
        skipped(skipped),
        skip_reason(skip_reason),
        description(description),
        memory_total_mb(memory_total_mb),
        memory_free_mb(memory_free_mb),
        has_memory_info(has_memory_info) {}
};

struct backend_status_info {
    std::string   backend_name;
    test_status_t status;

    backend_status_info() = default;

    backend_status_info(const std::string & backend_name, test_status_t status) :
        backend_name(backend_name),
        status(status) {}
};

struct overall_summary_info {
    size_t backends_passed;
    size_t backends_total;
    bool   all_passed;

    overall_summary_info() = default;

    overall_summary_info(size_t backends_passed, size_t backends_total, bool all_passed) :
        backends_passed(backends_passed),
        backends_total(backends_total),
        all_passed(all_passed) {}
};

struct printer {
    virtual ~printer() {}

    FILE * fout = stdout;

    virtual void print_header() {}

    virtual void print_test_result(const test_result & result) = 0;

    virtual void print_footer() {}

    virtual void print_operation(const test_operation_info & info) { (void) info; }

    virtual void print_summary(const test_summary_info & info) { (void) info; }

    virtual void print_testing_start(const testing_start_info & info) { (void) info; }

    virtual void print_backend_init(const backend_init_info & info) { (void) info; }

    virtual void print_backend_status(const backend_status_info & info) { (void) info; }

    virtual void print_overall_summary(const overall_summary_info & info) { (void) info; }

    virtual void print_failed_tests(const std::vector<std::string> & failed_tests) { (void) failed_tests; }
};

struct console_printer : public printer {
    void print_test_result(const test_result & result) override {
        if (result.test_mode == "test") {
            print_test_console(result);
        } else if (result.test_mode == "perf") {
            print_perf_console(result);
        } else if (result.test_mode == "support") {
            print_support_console(result);
        }
    }

    void print_operation(const test_operation_info & info) override {
        printf("  %s(%s): ", info.op_name.c_str(), info.op_params.c_str());
        fflush(stdout);

        // Handle large tensor skip first
        if (info.is_large_tensor_skip) {
            printf("skipping large tensors for speed \n");
            return;
        }

        // Handle not supported status
        if (info.status == test_status_t::NOT_SUPPORTED) {
            if (!info.failure_reason.empty()) {
                printf("not supported [%s]\n", info.failure_reason.c_str());
            } else {
                printf("not supported [%s]\n", info.backend_name.c_str());
            }
            return;
        }

        // Handle errors and additional information
        if (info.has_error) {
            if (info.error_component == "allocation") {
                fprintf(stderr, "failed to allocate tensors [%s] ", info.backend_name.c_str());
            } else if (info.error_component == "backend") {
                fprintf(stderr, "  Failed to initialize %s backend\n", info.backend_name.c_str());
            } else {
                fprintf(stderr, "Error in %s: %s\n", info.error_component.c_str(), info.error_details.c_str());
            }
        }

        // Handle gradient info
        if (info.has_gradient_info) {
            printf("[%s] nonfinite gradient at index %" PRId64 " (%s=%f) ", info.op_name.c_str(), info.gradient_index,
                   info.gradient_param_name.c_str(), info.gradient_value);
        }

        // Handle MAA error
        if (info.has_maa_error) {
            printf("[%s] MAA = %.9f > %.9f ", info.op_name.c_str(), info.maa_error, info.maa_threshold);
        }

        // Handle compare failure
        if (info.is_compare_failure) {
            printf("compare failed ");
        }

        // Print final status
        if (info.status == test_status_t::OK) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_summary(const test_summary_info & info) override {
        if (info.is_backend_summary) {
            printf("%zu/%zu backends passed\n", info.tests_passed, info.tests_total);
        } else {
            printf("  %zu/%zu tests passed\n", info.tests_passed, info.tests_total);
        }
    }

    void print_backend_status(const backend_status_info & info) override {
        printf("  Backend %s: ", info.backend_name.c_str());
        if (info.status == test_status_t::OK) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_testing_start(const testing_start_info & info) override {
        printf("Testing %zu devices\n\n", info.device_count);
    }

    void print_backend_init(const backend_init_info & info) override {
        printf("Backend %zu/%zu: %s\n", info.device_index + 1, info.total_devices, info.device_name.c_str());

        if (info.skipped) {
            printf("  %s\n", info.skip_reason.c_str());
            return;
        }

        if (!info.description.empty()) {
            printf("  Device description: %s\n", info.description.c_str());
        }

        if (info.has_memory_info) {
            printf("  Device memory: %zu MB (%zu MB free)\n", info.memory_total_mb, info.memory_free_mb);
        }

        printf("\n");
    }

    void print_overall_summary(const overall_summary_info & info) override {
        printf("%zu/%zu backends passed\n", info.backends_passed, info.backends_total);
        if (info.all_passed) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_failed_tests(const std::vector<std::string> & failed_tests) override {
        if (failed_tests.empty()) {
            return;
        }

        printf("\nFailing tests:\n");
        for (const auto & test_name : failed_tests) {
            printf("  %s\n", test_name.c_str());
        }
    }

  private:
    void print_test_console(const test_result & result) {
        printf("  %s(%s): ", result.op_name.c_str(), result.op_params.c_str());
        fflush(stdout);

        if (!result.supported) {
            printf("not supported [%s] ", result.backend_name.c_str());
            printf("\n");
            return;
        }

        if (result.passed) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_perf_console(const test_result & result) {
        int len = printf("  %s(%s): ", result.op_name.c_str(), result.op_params.c_str());
        fflush(stdout);

        if (!result.supported) {
            printf("not supported\n");
            return;
        }

        // align while also leaving some margin for variations in parameters
        int align = 8;
        int last  = (len + align - 1) / align * align;
        if (last - len < 5) {
            last += align;
        }
        printf("%*s", last - len, "");

        printf("    %8d runs - %8.2f us/run - ", result.n_runs, result.time_us);

        if (result.flops > 0) {
            auto format_flops = [](double flops) -> std::string {
                char buf[256];
                if (flops >= 1e12) {
                    snprintf(buf, sizeof(buf), "%6.2f TFLOP", flops / 1e12);
                } else if (flops >= 1e9) {
                    snprintf(buf, sizeof(buf), "%6.2f GFLOP", flops / 1e9);
                } else if (flops >= 1e6) {
                    snprintf(buf, sizeof(buf), "%6.2f MFLOP", flops / 1e6);
                } else {
                    snprintf(buf, sizeof(buf), "%6.2f kFLOP", flops / 1e3);
                }
                return buf;
            };
            uint64_t op_flops_per_run = result.flops * result.time_us / 1e6;
            printf("%s/run - \033[1;34m%sS\033[0m", format_flops(op_flops_per_run).c_str(),
                   format_flops(result.flops).c_str());
        } else {
            printf("%8zu kB/run - \033[1;34m%7.2f GB/s\033[0m", result.memory_kb, result.bandwidth_gb_s);
        }
        printf("\n");
    }

    void print_support_console(const test_result & result) {
        printf("  %s(%s): ", result.op_name.c_str(), result.op_params.c_str());
        fflush(stdout);

        if (result.supported) {
            printf("\033[1;32mSUPPORTED\033[0m\n");
        } else {
            printf("\033[1;31mNOT SUPPORTED\033[0m\n");
        }
    }
};

struct sql_printer : public printer {
    static std::string get_sql_field_type(const std::string & field) {
        switch (test_result::get_field_type(field)) {
            case test_result::STRING:
                return "TEXT";
            case test_result::BOOL:
            case test_result::INT:
                return "INTEGER";
            case test_result::FLOAT:
                return "REAL";
            default:
                GGML_ABORT("invalid field type");
        }
    }

    void print_header() override {
        std::vector<std::string> fields = test_result::get_fields();
        fprintf(fout, "CREATE TABLE IF NOT EXISTS test_backend_ops (\n");
        for (size_t i = 0; i < fields.size(); i++) {
            fprintf(fout, "  %s %s%s\n", fields[i].c_str(), get_sql_field_type(fields[i]).c_str(),
                    i < fields.size() - 1 ? "," : "");
        }
        fprintf(fout, ");\n\n");
    }

    void print_test_result(const test_result & result) override {
        fprintf(fout, "INSERT INTO test_backend_ops (");
        std::vector<std::string> fields = test_result::get_fields();
        for (size_t i = 0; i < fields.size(); i++) {
            fprintf(fout, "%s%s", fields[i].c_str(), i < fields.size() - 1 ? ", " : "");
        }
        fprintf(fout, ") VALUES (");
        std::vector<std::string> values = result.get_values();
        for (size_t i = 0; i < values.size(); i++) {
            fprintf(fout, "'%s'%s", values[i].c_str(), i < values.size() - 1 ? ", " : "");
        }
        fprintf(fout, ");\n");
    }
};

struct csv_printer : public printer {
    void print_header() override {

        std::vector<std::string> fields     = test_result::get_fields();
        std::vector<std::string> fields_csv = get_fields_csv();
        for (size_t i = 0; i < fields.size(); i++) {
            if (std::find(std::begin(fields_csv), std::end(fields_csv), fields[i]) == std::end(fields_csv)) {
                continue;
            }
            printf("\"%s\"%s", fields[i].c_str(), i < fields.size() - 1 ? "," : "");
        }
        printf("\n");
    }

    void print_test_result(const test_result & result) override {

        std::vector<std::string> values     = result.get_values();
        std::vector<std::string> fields     = test_result::get_fields();
        std::vector<std::string> fields_csv = get_fields_csv();

        for (size_t i = 0; i < values.size(); i++) {

            if (std::find(std::begin(fields_csv), std::end(fields_csv), fields[i]) == std::end(fields_csv)) {
                continue;
            }

            // Escape quotes and wrap in quotes for CSV
            std::string escaped_value = values[i];
            size_t pos = 0;
            while ((pos = escaped_value.find("\"", pos)) != std::string::npos) {
                escaped_value.replace(pos, 1, "\"\"");
                pos += 2;
            }
            printf("\"%s\"%s", escaped_value.c_str(), i < values.size() - 1 ? "," : "");
        }
        printf("\n");
    }

    static std::vector<std::string> get_fields_csv() {
        return {
            "op_name",
            "op_params",
            "supported",
            "error_message",
            "test_mode",
            "backend_reg_name",
            "backend_name",
        };
    }

};

static std::unique_ptr<printer> create_printer(output_formats format) {
    switch (format) {
        case CONSOLE:
            return std::make_unique<console_printer>();
        case SQL:
            return std::make_unique<sql_printer>();
        case CSV:
            return std::make_unique<csv_printer>();
    }
    GGML_ABORT("invalid output format");
}

static std::mutex g_test_output_mutex;

static void print_test_result_locked(printer * output_printer, const test_result & result) {
    if (output_printer == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> guard(g_test_output_mutex);
    output_printer->print_test_result(result);
}

// Count of runs of the CUDA Q8_0 SoA path `name` on backend, or -1 when the backend has
// no enabled SoA path (not CUDA, GGML_CUDA_Q8_0_SOA=0, more than one CUDA device, devices other than sm_120 and GB10).
static int64_t soa_path_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using soa_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (soa_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_soa_counter");
    return fn ? fn(backend, name) : -1;
}

// Count of runs of the CUDA int8 Q4_K GEMM path `name` ("gemm", "ffn", "ffn_f16", "swiglu"), or -1 when the backend
// has no enabled int8 Q4_K GEMM (not CUDA, not GB10 or sm_120, or GGML_CUDA_Q4K_SOA=0).
static int64_t q4k_path_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using q4k_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (q4k_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q4k_counter");
    return fn ? fn(backend, name) : -1;
}

// The fused Q4_K/Q6_K f16 GEMM's minimum batch on GB10 (kqf16.cu ggml_cuda_kqf16_min_ne11), hard-coded so that a
// gate regression fails the route cases: Q6_K from 256 tokens for 2048+ weight rows and from 1536 below, Q4_K from 2048.
static int64_t kqf16_gb10_min_ne11(ggml_type type, int64_t rows) {
    return type == GGML_TYPE_Q6_K ? (rows >= 2048 ? 256 : 1536) : 2048;
}

// The int8 Q4_K GEMM's minimum batch (mmq-q4k-gemm.cu ggml_cuda_q4k_gemm_shape_ok).
static int64_t q4k_min_ne11() {
    const char * env = getenv("GGML_CUDA_Q4K_SOA_MIN_NE11");
    return env ? std::max<int64_t>(std::atoll(env), 128) : 256;
}

// 1 when a t-token batch on an n x k Q8_0 weight takes the CUDA SoA GEMM on backend (the minimum batch and the
// ragged-batch rule are per device), 0 when it does not, -1 when the backend has no enabled SoA path.
static int64_t soa_gemm_takes(ggml_backend_t backend, int64_t n, int64_t k, int64_t t) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using soa_takes_t = int64_t (*)(ggml_backend_t, int64_t, int64_t, int64_t);
    auto fn = (soa_takes_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_soa_gemm_takes");
    return fn ? fn(backend, n, k, t) : -1;
}

// CUDA K-quant MUL_MAT route counter `name` on backend (ggml_backend_cuda_kq_route_counter: "mmq", "kqf16", "dequant",
// "gb10", "sm120", "kqf16_on", "nsm", "q8soa_build", "kqf16_build"), or -1 when the backend is not CUDA.
static int64_t cuda_kq_route_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using kq_route_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (kq_route_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kq_route_counter");
    return fn ? fn(backend, name) : -1;
}

// Tiles the CUDA fused gate/up MMQ would launch for a t-token batch on an n-row weight of `type`
// (ggml_backend_cuda_mmq_fusion_tiles), 0 when no tile width fits, or -1 when the backend is not CUDA.
static int64_t cuda_mmq_fusion_tiles(ggml_backend_t backend, ggml_type type, int64_t n, int64_t t) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using mmq_fusion_tiles_t = int64_t (*)(ggml_backend_t, int, int64_t, int64_t);
    auto fn = (mmq_fusion_tiles_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_fusion_tiles");
    return fn ? fn(backend, (int) type, n, t) : -1;
}

// The fused gate/up MMQ runs one block per tile with no stream-k split, so the CUDA dispatch takes it only when its
// tiles fill whole waves of the device's SMs to at least 90% (ggml_cuda_mmq_fusion_is_efficient); otherwise gate and
// up run as two plain MMQs. Hard-coded so that a change of the rule fails the route checks.
static constexpr bool mmq_fusion_fills_waves(int64_t ntiles, int64_t nsm) {
    return ntiles > 0 && nsm > 0 && 100 * ntiles / (nsm * ((ntiles + nsm - 1) / nsm)) >= 90;
}
// The test_mul_mat_q8_0_soa_ffn cases on the sm_120 SKUs (RTX PRO 4000 70 SMs, RTX 5080 84, RTX 5090 170,
// RTX PRO 6000 188), with 64-row tiles: n_ff = 4096 at t = 2044 (128-token tiles) is 16 x 64 = 1024 tiles,
// n_ff = 12032 and 8960 at t = 64 (one token tile) are 188 and 140.
static_assert( mmq_fusion_fills_waves(1024,  70) &&  mmq_fusion_fills_waves(1024,  84) &&
              !mmq_fusion_fills_waves(1024, 170) &&  mmq_fusion_fills_waves(1024, 188), "1024 tiles: 97/93/86/90%");
static_assert(!mmq_fusion_fills_waves( 188,  70) && !mmq_fusion_fills_waves( 188,  84) &&
              !mmq_fusion_fills_waves( 188, 170) &&  mmq_fusion_fills_waves( 188, 188), "188 tiles: 89/74/55/100%");
static_assert( mmq_fusion_fills_waves( 140,  70) && !mmq_fusion_fills_waves( 140,  84) &&
              !mmq_fusion_fills_waves( 140, 170) && !mmq_fusion_fills_waves( 140, 188), "140 tiles: 100/83/82/74%");

// GGML_TEST_Q4K_REQUIRED set and backend on GB10 or sm_120 (the GEMM's default archs): a case that checks the int8
// Q4_K GEMM fails, instead of being not supported, when the GEMM is disabled, so a ctest that sets it cannot pass with
// the path off.
static bool q4k_required(ggml_backend_t backend) {
    return getenv("GGML_TEST_Q4K_REQUIRED") != nullptr &&
        (cuda_kq_route_counter(backend, "gb10") == 1 || cuda_kq_route_counter(backend, "sm120") == 1);
}

// Whether the int8 Q4_K GEMM takes a t-token batch on backend, weight shape aside: t >= q4k_min_ne11() and, on
// sm_120, every 2048-token launch whole (t a multiple of 2048), so a ragged tail such as the 952 tokens of a
// 3000-token batch keeps the batch on master's route. GGML_CUDA_Q4K_SOA_MIN_SLICE (a non-negative decimal integer)
// replaces the smallest launch allowed: 2048 on sm_120, 0 elsewhere. Hard-coded here (not read from
// gemm-ring-gate.h) so a gate regression fails the route cases.
static bool q4k_takes_batch(ggml_backend_t backend, int64_t t) {
    if (t < q4k_min_ne11()) {
        return false;
    }
    int64_t min_slice = cuda_kq_route_counter(backend, "sm120") == 1 ? 2048 : 0;
    if (const char * env = getenv("GGML_CUDA_Q4K_SOA_MIN_SLICE"); env != nullptr && env[0] != '\0') {
        char * end = nullptr;
        const long long v = std::strtoll(env, &end, 10);
        if (end != env && *end == '\0' && v >= 0) {
            min_slice = v;
        }
    }
    return (t % 2048 == 0 ? 2048 : t % 2048) >= min_slice;
}

// How often the CUDA graph fusion `name` ran on backend (ggml_backend_cuda_fusion_counter: "ssm_conv_state"; or
// "gdn_mma_enabled", 1 when the tensor-core GDN kernels are on), or -1 when the backend is not CUDA.
static int64_t cuda_fusion_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using fusion_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (fusion_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fusion_counter");
    return fn ? fn(backend, name) : -1;
}

// Whether a t-token batch on an n x k Q8_0 weight must take the CUDA SoA GEMM: -1 when the backend has no enabled SoA
// path, otherwise 0 below one 128-token tile on every device, and without a GGML_CUDA_Q8_0_SOA_GEMM_*_NE11 override
// the rule each default ships, hard-coded so that a gating regression fails the route checks instead of moving their
// expectation: on GB10 from 256 tokens on weights of 2048+ rows, from 2048 below, any t padded to whole tiles; on
// sm_120 from 2048 tokens in whole 128-token tiles. Elsewhere it is the device's gate.
static int64_t soa_gemm_expected(ggml_backend_t backend, int64_t n, int64_t k, int64_t t) {
    const int64_t takes = soa_gemm_takes(backend, n, k, t);
    if (takes < 0) {
        return takes;
    }
    if (t < 128) {
        return 0;
    }
    const bool gb10 = cuda_kq_route_counter(backend, "gb10") == 1;
    const bool sm120 = cuda_kq_route_counter(backend, "sm120") == 1;
    if ((!gb10 && !sm120) || getenv("GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11") != nullptr ||
            getenv("GGML_CUDA_Q8_0_SOA_GEMM_MAX_NE11") != nullptr) {
        return takes;
    }
    const bool shape_ok = k % 512 == 0 && n % 256 == 0 && k / 32 <= 1024;
    if (sm120) {
        return shape_ok && t >= 2048 && t % 128 == 0 ? 1 : 0;
    }
    return shape_ok && t >= (n >= 2048 ? 256 : 2048) ? 1 : 0;
}

// True when the backend is the only CUDA device and is sm_120 or GB10, the build can run the default-on path there
// (route counter `build`: no FORCE_CUBLAS, no FORCE_MMQ for the fused GEMM, an sm_80+ image) and the environment
// leaves the path at its default (`env` unset or empty): the path must then be enabled, and a case that needs it
// fails instead of being reported as not supported.
static bool cuda_default_on_expected(ggml_backend_t backend, const char * env, const char * build) {
    const char * v = getenv(env);
    if (v != nullptr && v[0] != '\0') {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) != 1) {
        return false;
    }
    if (cuda_kq_route_counter(backend, build) != 1) {
        return false;
    }
    return cuda_kq_route_counter(backend, "gb10") == 1 || cuda_kq_route_counter(backend, "sm120") == 1;
}

// Encode count of the Metal decode fusion `name` on backend (ggml_backend_metal_fusion_counter: "mm_add", "add_rms",
// "add_rms_mul"), or -1 when backend is not Metal or GGML_METAL_FUSION_DISABLE is set.
static int64_t metal_fusion_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using fusion_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (fusion_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_fusion_counter");
    return fn ? fn(backend, name) : -1;
}

// Encode count of the Metal int8 Q8_0 path `name` on backend (ggml_backend_metal_q8i_counter: "gemm", "glu",
// "glu_size", "glu_overlap"), or -1 when the path is disabled (not Metal, GGML_METAL_Q8_0_INT8 unset, self-test
// failed, or GGML_METAL_Q8_0_INT8_GLU=0 for the glu counters).
static int64_t metal_q8i_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using q8i_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (q8i_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_q8i_counter");
    return fn ? fn(backend, name) : -1;
}

// Encode count of the Metal Q4_K/Q6_K/Q8_0 tensor GEMM for weight type on backend (ggml_backend_metal_q4kt_counter),
// or -1 when that path is off (not Metal, no tensor API, or GGML_METAL_Q4K_TENSOR / GGML_METAL_Q8_0_TENSOR = 0).
static int64_t metal_q4kt_counter(ggml_backend_t backend, ggml_type type) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using q4kt_counter_t = int64_t (*)(ggml_backend_t, ggml_type);
    auto fn = (q4kt_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_q4kt_counter");
    return fn ? fn(backend, type) : -1;
}

struct test_case {
    virtual ~test_case() {}

    virtual std::string op_desc(ggml_tensor * t) {
        return ggml_op_desc(t);
    }

    virtual std::string vars() {
        return "";
    }

    virtual ggml_tensor * build_graph(ggml_context * ctx) = 0;
    virtual ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) {
        GGML_UNUSED(ctx_weights);
        return build_graph(ctx);
    }

    virtual double max_nmse_err() {
        return 1e-7;
    }

    virtual double max_nmse_err(ggml_backend_t backend) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        // See https://github.com/ggml-org/llama.cpp/pull/22976 for explanation.
        if (contains_f16 && strcmp(ggml_backend_reg_name(reg), "WebGPU") == 0) {
            return std::max(max_nmse_err(), 1e-6);
        }
        return max_nmse_err();
    }

    virtual double max_maa_err() {
        return 1e-4;
    }

    virtual double max_err() {
        return max_nmse_err();
    }

    virtual double max_err(ggml_backend_t backend) {
        return max_nmse_err(backend);
    }

    virtual double err(const float * a, const float * b, size_t n) {
        return nmse(a, b, n);
    }

    virtual float grad_eps() {
        return 1e-1f;
    }

    // If false, estimate gradient with 2 points, neglects 3rd order derivative and higher.
    // If true,  estimate gradient with 4 points, neglects 5th order derivative and higher.
    virtual bool grad_precise() {
        return false;
    }

    // Skip gradient checks if total number of gradients to be checked is larger than this (to speed up the tests).
    virtual int64_t grad_nmax() {
        return 10000;
    }

    // No effect if empty.
    // If not empty, skip all gradient checks where the numerical result does not match any of the values.
    // Needed for dealing with noncontinuous gradients (e.g. ReLU) where estimation using finite differences is unreliable.
    virtual std::vector<float> grad_expect() {
        return {};
    }

    virtual void initialize_tensors(ggml_context * ctx) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
        }
    }

    virtual size_t op_size(ggml_tensor * t) {
        size_t size = ggml_nbytes(t);
        // add source tensors
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (t->src[i] != NULL) {
                size += ggml_nbytes(t->src[i]);
            }
        }
        return size;
    }

    virtual uint64_t op_flops(ggml_tensor * t) {
        GGML_UNUSED(t);
        return 0;
    }

    virtual bool run_whole_graph() { return false; }
    virtual std::vector<ggml_tensor *> fusion_test_nodes() { return {}; }
    // Computes of the whole graph on backend1, each on fresh inputs, before the compared one. With 2, the
    // backend has warmed up and captured a CUDA graph, so the compared compute replays it on new inputs.
    virtual int graph_replay_reps() { return 0; }
    virtual bool use_weight_context() { return false; }
    // CUDA Q8_0 SoA paths (counter names of ggml_backend_cuda_soa_counter) that must run on
    // backend1 during this case. Without an enabled SoA path the case is not supported.
    virtual std::vector<std::string> soa_paths(ggml_backend_t backend) { GGML_UNUSED(backend); return {}; }

    // CUDA int8 Q4_K GEMM paths (q4k_path_counter names) that must run on backend1 during this case. Without an
    // enabled int8 Q4_K GEMM the case is not supported.
    virtual std::vector<std::string> q4k_paths(ggml_backend_t backend) { GGML_UNUSED(backend); return {}; }

    // CUDA int8 Q4_K GEMM paths and the exact number of runs each must make on backend1 during this case while the
    // GEMM is enabled (0: the path must not run). Not checked when it is disabled, unless q4k_required.
    virtual std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) { GGML_UNUSED(backend); return {}; }
    // GB10 K-quant MUL_MAT route (cuda_kq_route_counter) every MUL_MAT of this case must take on backend1 while the
    // fused GEMM is enabled: "kqf16" or "mmq"; with it disabled the route must be "mmq". No route ever dequantizes the
    // weight for cuBLAS. nullptr for none; the case is not supported on other devices.
    virtual const char * cuda_kq_route() { return nullptr; }
    // per-device expectation; the default is cuda_kq_route() on every device
    virtual const char * cuda_kq_route(ggml_backend_t backend) { GGML_UNUSED(backend); return cuda_kq_route(); }
    // CUDA graph fusion (cuda_fusion_counter) and how many times it must run on backend1 during this case; nullptr for
    // none. Not checked off CUDA or with GGML_CUDA_DISABLE_FUSION set.
    virtual std::pair<const char *, int64_t> cuda_fusion_runs() { return { nullptr, 0 }; }
    // Metal decode fusion (metal_fusion_counter) and how many times it must be encoded on backend1 during this case;
    // nullptr or a negative count for none. Not checked off Metal or with GGML_METAL_FUSION_DISABLE set.
    virtual std::pair<const char *, int64_t> metal_fusion_runs(ggml_backend_t backend) {
        GGML_UNUSED(backend);
        return { nullptr, 0 };
    }
    // why backend1 cannot run this case, or nullptr when it can
    virtual const char * unsupported_reason(ggml_backend_t backend) { GGML_UNUSED(backend); return nullptr; }
    // Metal int8 Q8_0 paths (metal_q8i_counter) that must run on backend1 during this case; not supported
    // when one of them is disabled.
    virtual std::vector<std::string> metal_q8i_paths() { return {}; }
    // Metal tensor GEMM weight type (metal_q4kt_counter) whose path this case must (second = true) or must not
    // (false) run on backend1 when that path is on; GGML_TYPE_COUNT for none. Waived for Q8_0 while the int8 GEMM,
    // which takes precedence, is on.
    virtual std::pair<ggml_type, bool> metal_tensor_gemm() { return { GGML_TYPE_COUNT, false }; }
    // Runs after the backend comparison with the backend1 tensors (and gf) still allocated.
    virtual bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) {
        GGML_UNUSED(backend);
        GGML_UNUSED(ctx);
        GGML_UNUSED(ctx_weights);
        return true;
    }

    ggml_cgraph * gf = nullptr;
    ggml_cgraph * gb = nullptr;

    static const int sentinel_size = 1024;

    test_mode mode;

    std::vector<ggml_tensor *> sentinels;

    std::string current_op_name;
    bool contains_f16 = false;

    // Used by the WebGPU backend to relax error thresholds on ops on f16 tensors
    void check_for_f16_tensor(ggml_context * ctx) {
        contains_f16 = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F16) {
                contains_f16 = true;
                break;
            }
        }
    }

    void add_sentinel(ggml_context * ctx) {
        if (mode == MODE_PERF || mode == MODE_GRAD || mode == MODE_SUPPORT) {
            return;
        }
        ggml_tensor * sentinel = ::ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sentinel_size);
        ggml_format_name(sentinel, "sent_%zu", sentinels.size());
        sentinels.push_back(sentinel);
    }

    // hijack ggml_new_tensor to add sentinels after each tensor to check for overflows in the backend

    ggml_tensor * ggml_new_tensor(ggml_context * ctx, ggml_type type, int n_dims, const int64_t * ne) {
        ggml_tensor * t = ::ggml_new_tensor(ctx, type, n_dims, ne);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_1d(ggml_context * ctx, ggml_type type, int64_t ne0) {
        ggml_tensor * t = ::ggml_new_tensor_1d(ctx, type, ne0);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_2d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ::ggml_new_tensor_2d(ctx, type, ne0, ne1);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_3d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
        ggml_tensor * t = ::ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_4d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
        ggml_tensor * t = ::ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
        add_sentinel(ctx);
        return t;
    }

    // Checks an op against the test filter, which is a comma separated list of OP names or specific variations
    bool matches_filter(ggml_tensor * op, const char * op_names_filter) {
        if (op_names_filter) {
            const auto op_name = op_desc(op);
            const auto op_full_name = op_name + "(" + vars() + ")";
            std::string_view filter(op_names_filter);
            while (!filter.empty()) {
                auto comma_pos = filter.find_first_of(',');
                const auto lparen_pos = filter.find_first_of('(');
                if (lparen_pos < comma_pos) {
                    auto rparen_pos = filter.find_first_of(')');
                    comma_pos = filter.find_first_of(',', rparen_pos);
                    const auto op_filter = filter.substr(0, comma_pos);
                    if (op_filter == op_full_name) {
                        return true;
                    }
                } else {
                    const auto op_filter = filter.substr(0, comma_pos);
                    if (op_filter == op_name) {
                        return true;
                    }
                }
                filter = comma_pos != std::string_view::npos ? filter.substr(comma_pos + 1) : "";
            }
            return false;
        } else {
            return true;
        }
    }

    test_status_t eval(ggml_backend_t backend1,
                       ggml_backend_t backend2,
                       const char *   op_names_filter,
                       printer *      output_printer) {
        mode = MODE_TEST;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead(),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        const bool use_weights = use_weight_context();

        ggml_context_ptr ctx(ggml_init(params));
        GGML_ASSERT(ctx);
        ggml_context_ptr ctx_weights(use_weights ? ggml_init(params) : nullptr);
        GGML_ASSERT(!use_weights || ctx_weights);

        gf = ggml_new_graph(ctx.get());

        // pre-graph sentinel
        add_sentinel(ctx.get());
        if (ctx_weights) {
            add_sentinel(ctx_weights.get());
        }

        ggml_tensor * out = build_graph(ctx.get(), ctx_weights.get());
        current_op_name   = op_desc(out);
        check_for_f16_tensor(ctx.get());

        if (!matches_filter(out, op_names_filter)) {
            //printf("  %s: skipping\n", op_desc(out).c_str());
            return test_status_t::SKIPPED;
        }

        // check if the backends support the ops
        bool supported = true;
        std::string unsupported_str;
        for (ggml_backend_t backend : {backend1, backend2}) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
                if (!ggml_backend_supports_op(backend, t)) {
                    supported = false;
                    if (unsupported_str.empty()) {
                        unsupported_str = std::string(ggml_backend_name(backend));
                    } else {
                        unsupported_str += ", " + std::string(ggml_backend_name(backend));
                    }
                }
            }
        }

        if (!supported) {
            test_result result(unsupported_str, current_op_name, vars(), "test",
                             false, false, "not supported");

            print_test_result_locked(output_printer, result);

            return test_status_t::NOT_SUPPORTED;
        }

        if (const char * reason = unsupported_reason(backend1)) {
            test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", false, false, reason);
            print_test_result_locked(output_printer, result);
            return test_status_t::NOT_SUPPORTED;
        }
        const std::vector<std::string> required_soa_paths = soa_paths(backend1);
        std::vector<int64_t> soa_before;
        for (const std::string & path : required_soa_paths) {
            const int64_t count = soa_path_counter(backend1, path.c_str());
            if (count < 0 && soa_path_counter(backend1, "repack") < 0 &&
                    cuda_default_on_expected(backend1, "GGML_CUDA_Q8_0_SOA", "q8soa_build")) {
                test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", false, false,
                                   "Q8_0 SoA path disabled although it is the default on this device");
                print_test_result_locked(output_printer, result);
                return test_status_t::FAIL;
            }
            if (count < 0) {
                test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", false, false,
                                   "Q8_0 SoA path disabled (needs one CUDA sm_120 or GB10 device and GGML_CUDA_Q8_0_SOA not 0) or shape not taken here");
                print_test_result_locked(output_printer, result);
                return test_status_t::NOT_SUPPORTED;
            }
            soa_before.push_back(count);
        }
        const std::vector<std::string> required_q4k_paths = q4k_paths(backend1);
        std::vector<int64_t> q4k_before;
        for (const std::string & path : required_q4k_paths) {
            const int64_t count = q4k_path_counter(backend1, path.c_str());
            if (count < 0) {
                // supported = required: a required path that is off prints and counts as FAIL, not "not supported"
                const bool required = q4k_required(backend1);
                if (required) {
                    printf("[int8 Q4_K GEMM disabled on GB10/sm_120 under GGML_TEST_Q4K_REQUIRED] ");
                }
                test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", required, false,
                                   required ? "int8 Q4_K GEMM disabled on GB10/sm_120 under GGML_TEST_Q4K_REQUIRED"
                                            : "int8 Q4_K GEMM disabled (needs CUDA GB10 or sm_120 without GGML_CUDA_Q4K_SOA=0)");
                print_test_result_locked(output_printer, result);
                return required ? test_status_t::FAIL : test_status_t::NOT_SUPPORTED;
            }
            q4k_before.push_back(count);
        }
        const std::vector<std::pair<std::string, int64_t>> exact_q4k_runs = q4k_runs(backend1);
        std::vector<int64_t> q4k_runs_before;
        for (const auto & run : exact_q4k_runs) {
            const int64_t count = q4k_path_counter(backend1, run.first.c_str());
            if (count < 0 && q4k_required(backend1)) {
                printf("[int8 Q4_K GEMM disabled on GB10/sm_120 under GGML_TEST_Q4K_REQUIRED] ");
                test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", true, false,
                                   "int8 Q4_K GEMM disabled on GB10/sm_120 under GGML_TEST_Q4K_REQUIRED");
                print_test_result_locked(output_printer, result);
                return test_status_t::FAIL;
            }
            q4k_runs_before.push_back(count);
        }
        const char * kq_route = cuda_kq_route(backend1);
        static const char * const kq_route_names[] = { "mmq", "kqf16", "dequant" };
        int64_t kq_route_before[3] = {};
        // sm_120 checks only the fused kernel's counter: ops it declines leave for dequant + cuBLAS or MMQ
        bool kq_route_kqf16_only = false;
        if (kq_route != nullptr) {
            kq_route_kqf16_only = cuda_kq_route_counter(backend1, "sm120") == 1;
            if (cuda_kq_route_counter(backend1, "gb10") != 1 && !kq_route_kqf16_only) {
                test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", false, false,
                                   "K-quant route check: needs CUDA on GB10 or sm_120");
                print_test_result_locked(output_printer, result);
                return test_status_t::NOT_SUPPORTED;
            }
            if (cuda_kq_route_counter(backend1, "kqf16_on") != 1) {
                if (cuda_default_on_expected(backend1, "GGML_CUDA_Q4K_F16_FUSED", "kqf16_build")) {
                    test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", false, false,
                                       "fused Q4_K/Q6_K GEMM disabled although it is the default on this device");
                    print_test_result_locked(output_printer, result);
                    return test_status_t::FAIL;
                }
                kq_route = "mmq";
            }
            for (int r = 0; r < 3; ++r) {
                kq_route_before[r] = cuda_kq_route_counter(backend1, kq_route_names[r]);
            }
        }
        std::pair<const char *, int64_t> fusion_runs = cuda_fusion_runs();
        int64_t fusion_before = -1;
        if (fusion_runs.first != nullptr && getenv("GGML_CUDA_DISABLE_FUSION") == nullptr) {
            fusion_before = cuda_fusion_counter(backend1, fusion_runs.first);
        }
        const std::pair<const char *, int64_t> mfusion_runs = metal_fusion_runs(backend1);
        const int64_t mfusion_before = mfusion_runs.first && mfusion_runs.second >= 0 ?
            metal_fusion_counter(backend1, mfusion_runs.first) : -1;
        const std::vector<std::string> required_q8i_paths = metal_q8i_paths();
        std::vector<int64_t> q8i_before;
        for (const std::string & path : required_q8i_paths) {
            const int64_t count = metal_q8i_counter(backend1, path.c_str());
            if (count < 0) {
                test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", false, false,
                                   "Metal int8 path '" + path + "' disabled: needs GGML_METAL_Q8_0_INT8 on a tensor-API device");
                print_test_result_locked(output_printer, result);
                return test_status_t::NOT_SUPPORTED;
            }
            q8i_before.push_back(count);
        }
        const std::pair<ggml_type, bool> tensor_gemm = metal_tensor_gemm();
        int64_t tensor_gemm_before = -1;
        if (tensor_gemm.first != GGML_TYPE_COUNT &&
                (tensor_gemm.first != GGML_TYPE_Q8_0 || metal_q8i_counter(backend1, "gemm") < 0)) {
            tensor_gemm_before = metal_q4kt_counter(backend1, tensor_gemm.first);
        }

        // post-graph sentinel
        add_sentinel(ctx.get());
        if (ctx_weights) {
            add_sentinel(ctx_weights.get());
        }

        ggml_backend_buffer_ptr buf_weights(nullptr);
        if (ctx_weights) {
            buf_weights.reset(ggml_backend_alloc_ctx_tensors(ctx_weights.get(), backend1));
            if (buf_weights == NULL) {
                printf("failed to allocate weight tensors [%s] ", ggml_backend_name(backend1));
                return test_status_t::FAIL;
            }
            ggml_backend_buffer_set_usage(buf_weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        // allocate
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend1));

        if (buf == NULL) {
            printf("failed to allocate tensors [%s] ", ggml_backend_name(backend1));
            return test_status_t::FAIL;
        }

        // build graph
        ggml_build_forward_expand(gf, out);

        // add sentinels as graph nodes so that they are checked in the callback
        for (ggml_tensor * sentinel : sentinels) {
            ggml_graph_add_node(gf, sentinel);
        }

        // randomize tensors
        initialize_tensors(ctx.get());
        if (ctx_weights) {
            initialize_tensors(ctx_weights.get());
        }

        // compare
        struct callback_userdata {
            bool   ok;
            test_case * tc;
            ggml_backend_t backend1;
            ggml_backend_t backend2;
        };

        callback_userdata ud {
            true,
            this,
            backend1,
            backend2,
        };

        auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const char * bn1 = ggml_backend_name(ud->backend1);
            const char * bn2 = ggml_backend_name(ud->backend2);

            if (t1->op == GGML_OP_NONE) {
                // sentinels must be unchanged
                std::vector<uint8_t> t1_data(ggml_nbytes(t1));
                std::vector<uint8_t> t2_data(ggml_nbytes(t2));
                ggml_backend_tensor_get(t1, t1_data.data(), 0, ggml_nbytes(t1));
                ggml_backend_tensor_get(t2, t2_data.data(), 0, ggml_nbytes(t2));

                if (memcmp(t1_data.data(), t2_data.data(), ggml_nbytes(t1)) != 0) {
                    printf("sentinel mismatch: %s ", t1->name);
                    ud->ok = false;
                    return true;
                }
            }

            std::vector<float> f1 = tensor_to_float(t1);
            std::vector<float> f2 = tensor_to_float(t2);

            for (size_t i = 0; i < f1.size(); i++) {
                // check for nans
                if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                    printf("[%s] NaN at index %zu (%s=%f %s=%f) ", ggml_op_desc(t1), i, bn1, f1[i], bn2, f2[i]);
                    ud->ok = false;
                    return true;
                }
                // check for infs: both must be inf of the same sign, or both must be finite
                if (isinf_or_max(f1[i]) || isinf_or_max(f2[i])) {
                    if (isinf_or_max(f1[i]) && isinf_or_max(f2[i])) {
                        if (std::signbit(f1[i]) != std::signbit(f2[i])) {
                            printf("[%s] inf sign mismatch: %s=%f %s=%f ", ggml_op_desc(t1), bn1, f1[i], bn2, f2[i]);
                            ud->ok = false;
                            return true;
                        }
                    } else {
                        printf("[%s] inf mismatch: %s=%f %s=%f ", ggml_op_desc(t1), bn1, f1[i], bn2, f2[i]);
                        ud->ok = false;
                        return true;
                    }
                }
            }

            double err = ud->tc->err(f1.data(), f2.data(), f1.size());
            static const bool print_err = getenv("GGML_TEST_PRINT_ERR") != nullptr;
            if (print_err) {
                printf("[%s] err = %.6e ", ggml_op_desc(t1), err);
            }
            if (err > ud->tc->max_err(ud->backend1)) {
                printf("[%s] ERR = %.9f > %.9f ", ggml_op_desc(t1), err, ud->tc->max_err(ud->backend1));
                //for (int i = 0; i < (int) f1.size(); i++) {
                //    printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
                //}
                //printf("\n");
                //exit(1);
                ud->ok = false;
            }
            return true;

            GGML_UNUSED(index);
        };

        for (int i = 0; i < graph_replay_reps(); i++) {
            if (ggml_backend_graph_compute(backend1, gf) != GGML_STATUS_SUCCESS) {
                printf("graph compute failed [%s] ", ggml_backend_name(backend1));
                return test_status_t::FAIL;
            }
            initialize_tensors(ctx.get());
            if (ctx_weights) {
                initialize_tensors(ctx_weights.get());
            }
        }

        std::vector<ggml_tensor *> fused_nodes_to_verify = fusion_test_nodes();
        if (fused_nodes_to_verify.size() == 0 && run_whole_graph()) {
            fused_nodes_to_verify.push_back(out);
        }
        const bool cmp_ok = ggml_backend_compare_graph_backend(backend1, backend2, gf, callback, &ud,
                                                               run_whole_graph() ? fused_nodes_to_verify.data() : nullptr,
                                                               fused_nodes_to_verify.size());

        bool soa_ok = true;
        for (size_t i = 0; i < required_soa_paths.size(); ++i) {
            if (soa_path_counter(backend1, required_soa_paths[i].c_str()) <= soa_before[i]) {
                printf("[Q8_0 SoA path '%s' did not run] ", required_soa_paths[i].c_str());
                soa_ok = false;
            }
        }
        for (size_t i = 0; i < required_q4k_paths.size(); ++i) {
            if (q4k_path_counter(backend1, required_q4k_paths[i].c_str()) <= q4k_before[i]) {
                printf("[int8 Q4_K path '%s' did not run] ", required_q4k_paths[i].c_str());
                soa_ok = false;
            }
        }
        for (size_t i = 0; i < exact_q4k_runs.size(); ++i) {
            if (q4k_runs_before[i] < 0) {
                continue;
            }
            const int64_t runs = q4k_path_counter(backend1, exact_q4k_runs[i].first.c_str()) - q4k_runs_before[i];
            if (runs != exact_q4k_runs[i].second) {
                printf("[int8 Q4_K path '%s' ran %lld times, expected %lld] ", exact_q4k_runs[i].first.c_str(),
                       (long long) runs, (long long) exact_q4k_runs[i].second);
                soa_ok = false;
            }
        }
        for (size_t i = 0; i < required_q8i_paths.size(); ++i) {
            if (metal_q8i_counter(backend1, required_q8i_paths[i].c_str()) <= q8i_before[i]) {
                printf("[Metal int8 path '%s' did not run] ", required_q8i_paths[i].c_str());
                soa_ok = false;
            }
        }
        if (kq_route != nullptr) {
            for (int r = 0; r < 3; ++r) {
                if (kq_route_kqf16_only && strcmp(kq_route_names[r], "kqf16") != 0) {
                    continue;
                }
                const bool ran = cuda_kq_route_counter(backend1, kq_route_names[r]) > kq_route_before[r];
                if (ran != (strcmp(kq_route, kq_route_names[r]) == 0)) {
                    printf("[K-quant route '%s' %s] ", kq_route_names[r], ran ? "ran" : "did not run");
                    soa_ok = false;
                }
            }
        }
        if (mfusion_before >= 0) {
            const int64_t runs = metal_fusion_counter(backend1, mfusion_runs.first) - mfusion_before;
            if (runs != mfusion_runs.second) {
                printf("[Metal fusion '%s' ran %lld times, expected %lld] ", mfusion_runs.first, (long long) runs,
                       (long long) mfusion_runs.second);
                soa_ok = false;
            }
        }
        if (fusion_before >= 0) {
            const int64_t runs = cuda_fusion_counter(backend1, fusion_runs.first) - fusion_before;
            if (runs != fusion_runs.second) {
                printf("[CUDA fusion '%s' ran %lld times, expected %lld] ", fusion_runs.first, (long long) runs,
                       (long long) fusion_runs.second);
                soa_ok = false;
            }
        }
        if (tensor_gemm_before >= 0 &&
                (metal_q4kt_counter(backend1, tensor_gemm.first) > tensor_gemm_before) != tensor_gemm.second) {
            printf("[Metal %s tensor GEMM %s] ", ggml_type_name(tensor_gemm.first),
                   tensor_gemm.second ? "did not run" : "ran where master does not take kernel_mul_mm");
            soa_ok = false;
        }
        const bool post_ok = post_compute_check(backend1, ctx.get(), ctx_weights.get());

        // Create test result
        bool        test_passed = ud.ok && cmp_ok && soa_ok && post_ok;
        std::string error_msg   = test_passed ? "" : (!cmp_ok ? "compare failed" : "test failed");
        test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", supported, test_passed,
                           error_msg);

        print_test_result_locked(output_printer, result);

        return test_passed ? test_status_t::OK : test_status_t::FAIL;
    }

    bool eval_perf(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {
        mode = MODE_PERF;

        static const size_t graph_nodes = 8192;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead_custom(graph_nodes, false),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        const bool use_weights = use_weight_context();

        ggml_context_ptr ctx(ggml_init(params)); // smart ptr
        GGML_ASSERT(ctx);
        ggml_context_ptr ctx_weights(use_weights ? ggml_init(params) : nullptr);
        GGML_ASSERT(!use_weights || ctx_weights);

        ggml_tensor * out             = build_graph(ctx.get(), ctx_weights.get());
        current_op_name               = op_desc(out);
        if (!matches_filter(out, op_names_filter)) {
            //printf("  %s: skipping\n", op_desc(out).c_str());
            return true;
        }

        if (!ggml_backend_supports_op(backend, out)) {
            // Create test result for unsupported performance test
            test_result result(ggml_backend_name(backend), current_op_name, vars(), "perf", false, false,
                               "not supported");

            output_printer->print_test_result(result);

            return true;
        }

        ggml_backend_buffer_ptr buf_weights(nullptr);
        if (ctx_weights) {
            buf_weights.reset(ggml_backend_alloc_ctx_tensors(ctx_weights.get(), backend));
            if (buf_weights == NULL) {
                printf("failed to allocate weight tensors\n");
                return false;
            }
            ggml_backend_buffer_set_usage(buf_weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        // allocate
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend)); // smart ptr

        if (buf == NULL) {
            printf("failed to allocate tensors\n");
            return false;
        }

        // randomize tensors
        initialize_tensors(ctx.get());
        if (ctx_weights) {
            initialize_tensors(ctx_weights.get());
        }

        // build graph
        ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), graph_nodes, false);
        ggml_build_forward_expand(gf, out);

        // warmup run
        ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
            return false;
        }

        // determine number of runs
        int n_runs;
        bool is_cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
        if (op_flops(out) > 0) {
            // based on flops
            const uint64_t GFLOP = 1000 * 1000 * 1000;
            const uint64_t target_flops_cpu =   8ULL * GFLOP;
            const uint64_t target_flops_gpu = 100ULL * GFLOP;
            uint64_t target_flops = is_cpu ? target_flops_cpu : target_flops_gpu;
            n_runs = (int)std::min<int64_t>(ggml_graph_size(gf) - ggml_graph_n_nodes(gf), target_flops / op_flops(out)) + 1;
        } else {
            // based on memory size
            const size_t GB = 1ULL << 30;
            const size_t target_size_cpu =  8 * GB;
            const size_t target_size_gpu = 32 * GB;
            size_t target_size = is_cpu ? target_size_cpu : target_size_gpu;
            n_runs = (int)std::min<int64_t>(ggml_graph_size(gf) - ggml_graph_n_nodes(gf), target_size / op_size(out)) + 1;
        }

        // duplicate the op
        for (int i = 1; i < n_runs; i++) {
            ggml_graph_add_node(gf, out);
        }

        // calculate memory
        size_t mem = n_runs * op_size(out);
        auto tensor_op_size = [](ggml_tensor * t) {
            size_t size = ggml_nbytes(t);
            // add source tensors
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (t->src[i] != NULL) {
                    size += ggml_nbytes(t->src[i]);
                }
            }
            return size;
        };
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            if (ggml_is_view_op(ggml_graph_node(gf, i)->op) || ggml_graph_node(gf, i) == out) {
                continue;
            }
            mem += tensor_op_size(ggml_graph_node(gf, i));
        }

        // run
        int64_t total_time_us = 0;
        int64_t total_mem = 0;
        int total_runs = 0;
        do {
            int64_t start_time = ggml_time_us();
            ggml_status status = ggml_backend_graph_compute(backend, gf);
            if (status != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                return false;
            }
            int64_t end_time = ggml_time_us();

            total_time_us += end_time - start_time;
            total_mem += mem;
            total_runs += n_runs;
        } while (total_time_us < 1000*1000); // run for at least 1 second

        // Create test result
        double avg_time_us      = (double) total_time_us / total_runs;
        double calculated_flops = (op_flops(out) > 0) ? (op_flops(out) * total_runs) / (total_time_us / 1e6) : 0.0;
        double calculated_bandwidth =
            (op_flops(out) == 0) ? total_mem / (total_time_us / 1e6) / 1024.0 / 1024.0 / 1024.0 : 0.0;
        size_t calculated_memory_kb = op_size(out) / 1024;

        test_result result(ggml_backend_name(backend), current_op_name, vars(), "perf", true, true, "", avg_time_us,
                           calculated_flops, calculated_bandwidth, calculated_memory_kb, total_runs);

        if (output_printer) {
            output_printer->print_test_result(result);
        }

        return true;
    }

    bool eval_support(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {
        mode = MODE_SUPPORT;

        static const size_t graph_nodes = 8192;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead_custom(graph_nodes, false),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        ggml_context_ptr ctx(ggml_init(params)); // smart ptr
        GGML_ASSERT(ctx);

        gf = ggml_new_graph_custom(ctx.get(), graph_nodes, false);

        ggml_tensor * out = build_graph(ctx.get());
        current_op_name   = op_desc(out);

        if (!matches_filter(out, op_names_filter)) {
            return true;
        }

        bool supported = ggml_backend_supports_op(backend, out);

        std::string device_desc = ggml_backend_dev_description(ggml_backend_get_device(backend));
        std::string backend_reg_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));

        test_result result(ggml_backend_name(backend), current_op_name, vars(), "support", supported, supported,
                           supported ? "yes" : "no", 0.0, 0.0, 0.0, 0, 0, device_desc, backend_reg_name);

        output_printer->print_test_result(result);

        return true;
    }

    bool eval_grad(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {
        mode = MODE_GRAD;
        const std::vector<float> expect = grad_expect();

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + 2*ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        ggml_context_ptr ctx(ggml_init(params)); // smart ptr
        GGML_ASSERT(ctx);

        gf = ggml_new_graph_custom(ctx.get(), GGML_DEFAULT_GRAPH_SIZE, true);
        gb = ggml_new_graph_custom(ctx.get(), GGML_DEFAULT_GRAPH_SIZE, true);

        ggml_tensor * out = build_graph(ctx.get());

        if (!matches_filter(out, op_names_filter) || out->op == GGML_OP_OPT_STEP_ADAMW) {
            return true;
        }

        if (out->type != GGML_TYPE_F32) {
            output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                test_status_t::NOT_SUPPORTED,
                                                                out->name + std::string("->type != FP32")));
            return true;
        }

        // Print operation info first
        output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend)));

        // check if the backend supports the ops
        bool        supported  = true;
        bool        any_params = false;
        std::string failure_reason;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (!ggml_backend_supports_op(backend, t)) {
                supported      = false;
                failure_reason = ggml_backend_name(backend);
                break;
            }
            if ((t->flags & GGML_TENSOR_FLAG_PARAM)) {
                any_params = true;
                if (t->type != GGML_TYPE_F32) {
                    supported      = false;
                    failure_reason = std::string(t->name) + "->type != FP32";
                    break;
                }
            }
        }
        if (!any_params) {
            supported      = false;
            failure_reason = op_desc(out);
        }

        if (!supported) {
            output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                test_status_t::NOT_SUPPORTED, failure_reason));
            return true;
        }

        int64_t ngrads = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (t->flags & GGML_TENSOR_FLAG_PARAM) {
                ngrads += ggml_nelements(t);
            }
        }
        if (ngrads > grad_nmax()) {
            test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
            info.set_large_tensor_skip();
            output_printer->print_operation(info);
            return true;
        }


        if (!ggml_is_scalar(out)) {
            out = ggml_sum(ctx.get(), out);
            ggml_set_name(out, "sum_of_out");
        }
        ggml_set_loss(out);

        ggml_build_forward_expand(gf, out);
        ggml_graph_cpy(gf, gb);
        ggml_build_backward_expand(ctx.get(), gb, nullptr);
        if (expect.size() != 1 || expect[0] != 0.0f) {
            GGML_ASSERT(ggml_graph_n_nodes(gb) > ggml_graph_n_nodes(gf));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
                GGML_ASSERT(!(t->flags & GGML_TENSOR_FLAG_PARAM) || ggml_graph_get_grad(gb, t)->op != GGML_OP_NONE);
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (!ggml_backend_supports_op(backend, t)) {
                output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                    test_status_t::NOT_SUPPORTED,
                                                                    ggml_backend_name(backend)));
                supported = false;
                break;
            }
            if ((t->flags & GGML_TENSOR_FLAG_PARAM) && t->type != GGML_TYPE_F32) {
                output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                    test_status_t::NOT_SUPPORTED,
                                                                    std::string(t->name) + "->type != FP32"));
                supported = false;
                break;
            }
        }
        if (!supported) {
            return true;
        }

        // allocate
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend)); // smart ptr
        if (buf == NULL) {
            test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
            info.set_error("allocation", "");
            output_printer->print_operation(info);
            return false;
        }

        initialize_tensors(ctx.get()); // Randomizes all tensors (including gradients).
        ggml_graph_reset(gb);    // Sets gradients to 1 if loss, 0 otherwise.

        ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
            return false;
        }
        status = ggml_backend_graph_compute(backend, gb);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
            return false;
        }

        bool ok = true;
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (!(t->flags & GGML_TENSOR_FLAG_PARAM)) {
                continue;
            }

            const char * bn = ggml_backend_name(backend);
            const int64_t ne = ggml_nelements(t);

            std::vector<float> ga;
            struct ggml_tensor * grad = ggml_graph_get_grad(gb, t);
            if (grad) {
                ga = tensor_to_float(grad);
            } else {
                ga.resize(ne); // default value is 0.0f
            }

            for (int64_t i = 0; i < ne; ++i) { // gradient algebraic
                // check for nans
                if (!std::isfinite(ga[i])) {
                    test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
                    info.set_gradient_info(i, bn, ga[i]);
                    output_printer->print_operation(info);
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                break;
            }

            std::vector<float> gn(ne); // gradient numeric
            GGML_ASSERT(ga.size() == gn.size());

            std::vector<float> x0 = tensor_to_float(t); // original t data
            GGML_ASSERT(ggml_is_scalar(out));
            GGML_ASSERT(out->type == GGML_TYPE_F32);

            const float eps = grad_eps();
            for (int64_t i = 0; i < ne; ++i) {
                const float xiu  = x0[i] + 1.0f*eps; // x, index i, up
                const float xiuh = x0[i] + 0.5f*eps; // x, index i, up half
                const float xidh = x0[i] - 0.5f*eps; // x, index i, down half
                const float xid  = x0[i] - 1.0f*eps; // x, index i, down

                float fu, fuh, fdh, fd; // output values for xiu, xiuh, xid, xidh

                ggml_backend_tensor_set(t, &xiu, i*sizeof(float), sizeof(float));
                status = ggml_backend_graph_compute(backend, gf);
                if (status != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                    return false;
                }
                ggml_backend_tensor_get(out, &fu, 0, ggml_nbytes(out));

                ggml_backend_tensor_set(t, &xid, i*sizeof(float), sizeof(float));
                status = ggml_backend_graph_compute(backend, gf);
                if (status != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                    return false;
                }
                ggml_backend_tensor_get(out, &fd, 0, ggml_nbytes(out));

                if (grad_precise()) {
                    ggml_backend_tensor_set(t, &xiuh, i*sizeof(float), sizeof(float));
                    status = ggml_backend_graph_compute(backend, gf);
                    if (status != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                        return false;
                    }
                    ggml_backend_tensor_get(out, &fuh, 0, ggml_nbytes(out));

                    ggml_backend_tensor_set(t, &xidh, i*sizeof(float), sizeof(float));
                    status = ggml_backend_graph_compute(backend, gf);
                    if (status != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                        return false;
                    }
                    ggml_backend_tensor_get(out, &fdh, 0, ggml_nbytes(out));

                    gn[i] = (8.0*(double)fuh + (double)fd - (8.0*(double)fdh + (double)fu)) / (6.0*(double)eps);
                } else {
                    gn[i] = (fu - fd) / (2.0f*eps);
                }

                ggml_backend_tensor_set(t, x0.data(), 0, ggml_nbytes(t));
            }

            const double err = mean_abs_asymm(gn.data(), ga.data(), gn.size(), expect);
            if (err > max_maa_err()) {
                test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
                info.set_maa_error(err, max_maa_err());
                output_printer->print_operation(info);
                ok = false;
                break;
            }
            if (!ok) {
                break;
            }
        }

        // Create final test result
        test_operation_info final_info(op_desc(out), vars(), ggml_backend_name(backend));
        if (!ok) {
            final_info.set_compare_failure();
        }
        final_info.status = ok ? test_status_t::OK : test_status_t::FAIL;
        output_printer->print_operation(final_info);

        if (ok) {
            return true;
        }

        return false;
    }
};


// ####################################
// ## Section 2: GGML Op Definitions ##
// ####################################


// The following is an example showing the bare minimum for creating a test for a GGML op.

// GGML_OP_EXAMPLE
struct test_example : public test_case {
    // Always define these 2 or variants thereof:
    const ggml_type type; // The type of the input tensors.
    const std::array<int64_t, 4> ne; // The shape of the input tensors.
    // For some ops it's necessary to define multiple types or shapes for the inputs.
    // Or they may need additional parameters.

    // Put all parameters needed to fully define the test into one of the VARS_TO_STR macros.
    // In most cases these are just the properties of the struct that you defined above.
    // This is needed for info prints.
    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    // Define a constructor for the struct.
    // In most cases it will be sufficient to have the same arguments as the struct has properties
    // and just use initializer lists.
    test_example(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    // Define how a simple GGML compute graph can be constructed for the new GGML op.
    ggml_tensor * build_graph(ggml_context * ctx) override {
        // Step 1: create input tensors that don't depend on any other tensors:
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a"); // Setting names is optional but it's useful for debugging.

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(b, "b");

        // Step 2: use the op that you want to test in the GGML compute graph.
        ggml_tensor * out = ggml_add(ctx, a, b); // For this example we're just doing a simple addition.
        ggml_set_name(out, "out");

        // Step 3: return the output tensor.
        return out;
    }
    // In order to also check the gradients for your op, add calls like ggml_set_param(a)
    // immediately after you create the tensors.
    // This is optional and only makes sense if a backward pass has actually been implemented for the new op.
};


// GGML_OP_UNARY
struct test_unary : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)

    std::string vars() override {
        return VARS_TO_STR3(type, ne_a, v);
    }

    test_unary(ggml_unary_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
            int v = 0)
        : op(op), type(type), ne_a(ne_a), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const bool grad_supported = op == GGML_UNARY_OP_ABS || op == GGML_UNARY_OP_SGN || op == GGML_UNARY_OP_NEG ||
            op == GGML_UNARY_OP_STEP || op == GGML_UNARY_OP_RELU || op == GGML_UNARY_OP_SILU ||
            op == GGML_UNARY_OP_EXPM1 || op == GGML_UNARY_OP_SOFTPLUS;

        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a;
            ne[0] *= 3;
            ne[1] *= 2;
            ne[2] *= 5;
            ne[3] *= 4;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (grad_supported) {
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            if (grad_supported) {
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");
        }

        ggml_tensor * out = ggml_unary(ctx, a, op);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        float min = -150.f;
        float max =  150.f;

        // Keep FP16 exp/expm1 inputs in-range so all backends stay finite instead of
        // disagreeing on whether overflow saturates to max-F16 or produces +inf.
        if (type == GGML_TYPE_F16 && (op == GGML_UNARY_OP_EXP || op == GGML_UNARY_OP_EXPM1)) {
            min = -10.f;
            max =  10.f;
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, min, max);
        }
    }

    float grad_eps() override {
        return 15.0f;
    }

    std::vector<float> grad_expect() override {
        if (op == GGML_UNARY_OP_ABS) {
            return {-1.0f, 1.0f};
        }
        if (op == GGML_UNARY_OP_SGN || op == GGML_UNARY_OP_STEP) {
            return {0.0f};
        }
        if (op == GGML_UNARY_OP_RELU) {
            return {0.0f, 1.0f};
        }
        return {};
    }

};

// GGML_OP_GLU
struct test_glu : public test_case {
    const ggml_glu_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)
    bool swapped;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, v, swapped);
    }

    test_glu(ggml_glu_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
            int v = 0,
            bool swapped = false)
        : op(op), type(type), ne_a(ne_a), v(v), swapped(swapped) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_name(a, "a");
        }

        ggml_tensor * out = ggml_glu(ctx, a, op, swapped);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

struct test_glu_split : public test_case {
    const ggml_glu_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)

    std::string vars() override {
        return VARS_TO_STR3(type, ne_a, v) + ",split";
    }

    test_glu_split(ggml_glu_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
            int v = 0)
        : op(op), type(type), ne_a(ne_a), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        ggml_tensor * b;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");

            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_a[0], ne_a[1], ne_a[2], ne_a[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(a, "view_of_b");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            b = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_glu_split(ctx, a, b, op);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

struct test_swiglu_oai : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)
    float alpha;
    float limit;

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, v, alpha, limit);
    }

    test_swiglu_oai(ggml_type type = GGML_TYPE_F32,
                    std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
                    int v = 0,
                    float alpha = 1.702f,
                    float limit = 7.0f)
        : type(type), ne_a(ne_a), v(v), alpha(alpha), limit(limit) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        ggml_tensor * b;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");

            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_a[0], ne_a[1], ne_a[2], ne_a[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(a, "view_of_b");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            b = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_swiglu_oai(ctx, a, b, alpha, limit);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

// GGML_OP_GET_ROWS
struct test_get_rows : public test_case {
    const ggml_type type;
    const int n; // cols
    const int m; // rows
    const int r; // rows to get
    const int be1; // batch size
    const int be2; // batch size
    const bool v; // view (non-contiguous src1)
    const bool broadcast;

    std::string vars() override {
        return VARS_TO_STR8(type, n, m, r, be1, be2, v, broadcast);
    }

    test_get_rows(ggml_type type = GGML_TYPE_F32, int n = 10, int m = 5, int r = 3, int be1 = 1, int be2 = 1, bool v = false,
            bool broadcast = false)
        : type(type), n(n), m(m), r(r), be1(be1), be2(be2), v(v), broadcast(broadcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * in = ggml_new_tensor_4d(ctx, type, n, m, be1, be2);
        ggml_set_name(in, "in");

        ggml_tensor * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, r,
                be1*(be1 == 1 && broadcast ? 2 : 1), be2*(be2 == 1 && broadcast ? 3 : 1));
        ggml_set_name(rows, "rows");
        if (v) {
            rows = ggml_view_3d(ctx, rows, r/2, be1, be2, rows->nb[1], rows->nb[2], 0);
            ggml_set_name(rows, "view_of_rows");
        }

        const bool grad_supported = ggml_is_matrix(in) && ggml_is_vector(rows);
        if (grad_supported) {
            ggml_set_param(in);
            // rows is a constant input -> no gradients
        }

        ggml_tensor * out = ggml_get_rows(ctx, in, rows);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                // rows: fill the whole tensor, which is larger than r*be1*be2 when broadcasting
                const size_t n_rows = (size_t) ggml_nelements(t);
                std::vector<int> data(n_rows);
                for (size_t i = 0; i < n_rows; i++) {
                    data[i] = rand() % m;
                }
                ggml_backend_tensor_set(t, data.data(), 0, n_rows * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GET_ROWS_BACK
struct test_get_rows_back : public test_case {
    const ggml_type type;
    const int n; // cols
    const int m; // rows
    const int r; // rows to get
    const int b; // batch size
    const bool v; // view (non-contiguous src1)

    std::string vars() override {
        return VARS_TO_STR6(type, n, m, r, b, v);
    }

    test_get_rows_back(ggml_type type = GGML_TYPE_F32, int n = 10, int m = 5, int r = 3, int b = 1, bool v = false)
        : type(type), n(n), m(m), r(r), b(b), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * in_forward = ggml_new_tensor_3d(ctx, type, n, m, b);
        ggml_set_name(in_forward, "in_forward");

        ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r, b);
        ggml_set_name(rows, "rows");
        if (v) {
            rows = ggml_view_2d(ctx, rows, r/2, b, rows->nb[1], 0);
            ggml_set_name(rows, "view_of_rows");
        }

        ggml_tensor * grad = ggml_new_tensor_3d(ctx, type, n, r, b);
        ggml_set_name(grad, "grad");

        ggml_tensor * out = ggml_get_rows_back(ctx, grad, rows, in_forward);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                // rows
                std::vector<int> data(r*b);
                for (int i = 0; i < r*b; i++) {
                    data[i] = rand() % m;
                }
                ggml_backend_tensor_set(t, data.data(), 0, r * b * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

static void init_set_rows_row_ids(ggml_tensor * t, int num_rows) {
    std::random_device rd;
    std::default_random_engine rng(rd());
    for (int i2 = 0; i2 < t->ne[2]; i2++) {
        for (int i1 = 0; i1 < t->ne[1]; i1++) {
            // generate a shuffled subset of row indices
            std::vector<int64_t> data(num_rows);
            for (int i = 0; i < num_rows; i++) {
                data[i] = i;
            }
            std::shuffle(data.begin(), data.end(), rng);
            data.resize(t->ne[0]);

            const size_t offs = i1*t->nb[1] + i2*t->nb[2];
            if (t->type == GGML_TYPE_I32) {
                // TODO: Make a template or something
                std::vector<int32_t> data_i32(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data_i32[i] = static_cast<int32_t>(data[i]);
                }
                ggml_backend_tensor_set(t, data_i32.data(), offs, t->ne[0]*sizeof(int32_t));
            } else {
                ggml_backend_tensor_set(t, data.data(), offs, t->ne[0]*sizeof(int64_t));
            }
        }
    }
}

// GGML_OP_SET_ROWS
struct test_set_rows : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst;
    const ggml_type type_idx;
    const std::array<int64_t, 4> ne;
    const std::array<int, 2> nr23; // broadcast only dims 2 and 3
    const int r; // rows to set
    const bool v; // view (non-contiguous src1)

    std::string vars() override {
        return VARS_TO_STR7(type_src, type_dst, type_idx, ne, nr23, r, v);
    }

    test_set_rows(ggml_type type_src,
            ggml_type type_dst,
            ggml_type type_idx,
            std::array<int64_t, 4> ne,
            std::array<int, 2> nr23,
            int r, bool v = false)
        : type_src(type_src), type_dst(type_dst), type_idx(type_idx), ne(ne), nr23(nr23), r(r), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * dst = ggml_new_tensor_4d(ctx, type_dst, ne[0], ne[1], ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_name(dst, "dst");

        ggml_tensor * src = ggml_new_tensor_4d(ctx, type_src, ne[0], r,     ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_name(src, "src");

        ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, type_idx, r, ne[2], ne[3]);
        ggml_set_name(row_idxs, "row_idxs");

        if (v) {
            src      = ggml_view_4d(ctx, src, ne[0], r/2, ne[2]*nr23[0], ne[3]*nr23[1], src->nb[1], src->nb[2], src->nb[3], 0);
            row_idxs = ggml_view_3d(ctx, row_idxs, r/2, ne[2], ne[3], row_idxs->nb[1], row_idxs->nb[2], 0);
            ggml_set_name(row_idxs, "view_of_rows");
        }

        ggml_tensor * out = ggml_set_rows(ctx, dst, src, row_idxs);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I64 || t->type == GGML_TYPE_I32) {
                init_set_rows_row_ids(t, ne[1]);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override {
        if (type_dst == GGML_TYPE_Q2_0 || type_dst == GGML_TYPE_Q4_0 || type_dst == GGML_TYPE_Q4_1 ||
            type_dst == GGML_TYPE_IQ4_NL ||
            type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1 || type_dst == GGML_TYPE_Q8_0) {
            // estimate what the max nmse error would be if one quantized value is
            // off by one. The test values are distributed in [-1,1], so it'll be
            // roughly (2.0 / 2^bits)^2, divided by the mean square value of the reference,
            // which is roughly 0.25 times the number of elements.
            double err_estimate = 1.0f/8.0f;
            if (type_src == GGML_TYPE_F16 && type_dst == GGML_TYPE_Q2_0) {
                err_estimate *= 4.0f;
            }
            if (type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1) {
                err_estimate /= 2.0f;
            }
            if (type_dst == GGML_TYPE_Q8_0) {
                err_estimate /= 8.0f;
            }
            err_estimate *= err_estimate;
            if (type_src == GGML_TYPE_F16) {
                err_estimate *= 16.0f;
            }
            err_estimate /= 0.25f*float(ne[0] * r * ne[2]*nr23[0] * ne[3]*nr23[1]);
            return err_estimate;
        }
        return 1e-7;
    }

    // See dicussion here: https://github.com/ggml-org/llama.cpp/pull/23760#issuecomment-4566312209
    double max_nmse_err(ggml_backend_t backend) override {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (type_dst == GGML_TYPE_Q8_0 && strcmp(ggml_backend_reg_name(reg), "WebGPU") == 0) {
            return std::max(test_case::max_nmse_err(backend), 2e-7);
        }
        return test_case::max_nmse_err(backend);
    }
};

// GGML_OP_ROPE + GGML_OP_VIEW + GGML_OP_SET_ROWS
struct test_rope_set_rows : public test_case {
    const ggml_type type;
    const ggml_type type_idx;
    const std::array<int64_t, 4> ne_a;
    int mode;
    const int n_ctx{512};
    const int n_dims{128};

    std::string vars() override {
        return VARS_TO_STR4(type, type_idx, ne_a, mode);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ROPE_SET_ROWS";
    }

    bool run_whole_graph() override { return true; }

    test_rope_set_rows(ggml_type type,
            ggml_type type_idx,
            std::array<int64_t, 4> ne_a,
            int mode)
        : type(type), type_idx(type_idx), ne_a(ne_a), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne_a[0], ne_a[1], ne_a[2], 1);
        ggml_set_name(a, "a");

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        float fs = 1.4245f;
        float ef = 0.7465f;
        float af = 1.4245f;
        ggml_tensor * freq = nullptr;

        ggml_tensor * rope = nullptr;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
            }
        } else {
            rope = ggml_rope(ctx, a, pos, ne_a[0], mode);
        }

        ggml_tensor * view = ggml_view_2d(ctx, rope, ne_a[0] * ne_a[1], ne_a[2], rope->nb[2], 0);

        ggml_tensor * dst = ggml_new_tensor_4d(ctx, type, ne_a[0] * ne_a[1], ne_a[2] * ne_a[3], 1, 1);
        ggml_set_name(dst, "dst");

        ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, type_idx, ne_a[2], 1, 1);
        ggml_set_name(row_idxs, "row_idxs");

        ggml_tensor * out = ggml_set_rows(ctx, dst, view, row_idxs);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "row_idxs") == 0) {
                if (ggml_is_view_op(t->op)) {
                    continue;
                }
                init_set_rows_row_ids(t, ne_a[2]);
            } else if (t->type == GGML_TYPE_I32) {
                // pos
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = rand() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, num_pos_ids * sizeof(int));
            } else {
                if (t->ne[0] == n_dims/2) {
                    // frequency factors in the range [0.9f, 1.1f]
                    init_tensor_uniform(t, 0.9f, 1.1f);
                } else {
                    init_tensor_uniform(t);
                }
            }
        }
    }
};

// GGML_OP_RMS_NORM + GGML_OP_MUL + GGML_OP_ROPE (+ GGML_OP_VIEW + GGML_OP_SET_ROWS)
struct test_rms_norm_mul_rope : public test_case {
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool multi_add; // test a sequence of adds feeding into rms_norm
    const bool set_rows;
    const bool broadcast; // multiply by a 1D [ne0] weight, as model norm weights are
    int mode;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ROPE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR6(ne, eps, multi_add, set_rows, broadcast, mode);
    }

    test_rms_norm_mul_rope(std::array<int64_t, 4> ne, float eps = 1e-6f, bool multi_add = false,
                           bool set_rows = false, bool broadcast = false, int mode = GGML_ROPE_TYPE_NORMAL)
        : ne(ne), eps(eps), multi_add(multi_add), set_rows(set_rows), broadcast(broadcast), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        ggml_tensor * c = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);

        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }

        ggml_tensor * w = broadcast ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]) : b;

        a = ggml_mul(ctx, ggml_rms_norm(ctx, a, eps), w);

        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne[2]);

        ggml_tensor * rope = ggml_rope(ctx, a, pos, ne[0], mode);

        ggml_tensor * out;

        if (set_rows) {
            ggml_tensor * view = ggml_view_2d(ctx, rope, ne[0] * ne[1], ne[2], rope->nb[2], 0);

            ggml_tensor * dst = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, ne[0] * ne[1], ne[2] * ne[3], 1, 1);
            ggml_set_name(dst, "dst");

            ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, ne[2], 1, 1);
            ggml_set_name(row_idxs, "row_idxs");

            out = ggml_set_rows(ctx, dst, view, row_idxs);
            ggml_set_name(out, "out");
        } else {
            out = rope;
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64 || t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) {
                    continue;
                }

                init_set_rows_row_ids(t, ne[2]);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_ARGMAX
struct test_argmax : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_argmax(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 100, 1, 1})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_argmax(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                // initialize with unique values to avoid ties
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<float> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override {
        return 0.0;
    }
};

// GGML_OP_COUNT_EQUAL
struct test_count_equal : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_count_equal(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {4, 500, 1, 1})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * a_argmax = ggml_argmax(ctx, a);
        ggml_set_name(a_argmax, "a_argmax");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(b, "b");

        ggml_tensor * b_argmax = ggml_argmax(ctx, b);
        ggml_set_name(b_argmax, "b_argmax");

        ggml_tensor * out = ggml_count_equal(ctx, a_argmax, b_argmax);
        ggml_set_name(out, "out");

        return out;
    }

    double max_nmse_err() override {
        return 0.0;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                // initialize with unique values to avoid ties
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<float> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_REPEAT
struct test_repeat : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int, 4> nr;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, nr);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) * 2;
    }

    test_repeat(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            std::array<int, 4> nr = {2, 2, 2, 2})
        : type(type), ne(ne), nr(nr) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * target = ggml_new_tensor_4d(ctx, type, ne[0]*nr[0], ne[1]*nr[1], ne[2]*nr[2], ne[3]*nr[3]);
        ggml_set_name(target, "target");

        ggml_tensor * src = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        ggml_tensor * out = ggml_repeat(ctx, src, target);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_REPEAT_BACK
struct test_repeat_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int, 4> nr;
    const bool v; // whether src is a noncontiguous view

    std::string vars() override {
        return VARS_TO_STR4(type, ne, nr, v);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) * 2;
    }

    test_repeat_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {8, 6, 4, 2},
            std::array<int, 4> nr = {2, 2, 2, 2},
            bool v = false)
        : type(type), ne(ne), nr(nr), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor_4d(ctx, type, ne[0]*nr[0], ne[1]*nr[1], ne[2]*nr[2], ne[3]*nr[3]);
        ggml_set_name(src, "src");

        if (v) {
            GGML_ASSERT(ne[0] % 2 == 0);
            GGML_ASSERT(ne[1] % 2 == 0);
            GGML_ASSERT(ne[2] % 2 == 0);
            GGML_ASSERT(ne[3] % 2 == 0);
            GGML_ASSERT(nr[0] % 2 == 0 || nr[0] == 1);
            GGML_ASSERT(nr[1] % 2 == 0 || nr[1] == 1);
            GGML_ASSERT(nr[2] % 2 == 0 || nr[2] == 1);
            GGML_ASSERT(nr[3] % 2 == 0 || nr[3] == 1);

            const int64_t ne00 = nr[0] == 1 ? src->ne[0] : src->ne[0] / 2;
            const int64_t ne01 = nr[1] == 1 ? src->ne[1] : src->ne[1] / 2;
            const int64_t ne02 = nr[2] == 1 ? src->ne[2] : src->ne[2] / 2;
            const int64_t ne03 = nr[3] == 1 ? src->ne[3] : src->ne[3] / 2;

            src = ggml_view_4d(ctx, src, ne00, ne01, ne02, ne03, src->nb[1], src->nb[2], src->nb[3], 0);
        }

        ggml_tensor * target = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(target, "target");

        ggml_tensor * out = ggml_repeat_back(ctx, src, target);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_DUP
struct test_dup : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> permute;
    bool _use_permute;

    std::string vars() override {
        std::string v = VARS_TO_STR2(type, ne);
        if (_use_permute) v += "," + VAR_TO_STR(permute);
        return v;
    }

    test_dup(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 20, 1},
            std::array<int64_t, 4> permute = {0, 0, 0, 0})
        : type(type), ne(ne), permute(permute),
            _use_permute(permute[0] + permute[1] + permute[2] + permute[3] > 0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        if (_use_permute) {
            src = ggml_permute(ctx, src, permute[0], permute[1], permute[2], permute[3]);
            ggml_set_name(src, "src_permuted");
        }

        ggml_tensor * out = ggml_dup(ctx, src);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SET
struct test_set : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst;
    const std::array<int64_t, 4> ne;
    const int dim;
    const bool inplace;

    std::string vars() override {
        return VARS_TO_STR5(type_src, type_dst, ne, dim, inplace);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) + ggml_nbytes(t->src[0]);
    }

    test_set(ggml_type type_src = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {6, 5, 4, 3}, int dim = 1, bool inplace = false)
        : type_src(type_src), type_dst(type_dst), ne(ne), dim(dim), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type_src, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        auto ne_dst = ne;
        for (int i = 0; i < dim; ++i) {
            ne_dst[i] *= 2;
        }
        ggml_tensor * dst = ggml_new_tensor(ctx, type_dst, 4, ne_dst.data());
        ggml_set_param(dst);
        ggml_set_name(dst, "dst");

        size_t offset = 0;
        for (int i = 0; i < dim; ++i) {
            offset += ((ne_dst[i] - ne[i])/2)*dst->nb[i];
        }
        ggml_tensor * out;
        if (inplace) {
            out = ggml_set_inplace(ctx, dst, src,
                    // The backward pass requires setting a contiguous region:
                    src->nb[1], src->nb[2], src->nb[3], offset);
        } else {
            out = ggml_set(ctx, dst, src,
                    // The backward pass requires setting a contiguous region:
                    src->nb[1], src->nb[2], src->nb[3], offset);
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CPY
struct test_cpy : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst;
    const std::array<int64_t, 4> ne_src;
    const std::array<int64_t, 4> ne_dst;
    const std::array<int64_t, 4> permute_src;
    const std::array<int64_t, 4> permute_dst;
    const std::array<int64_t, 4> dst_alloc; // if set, dst is a view into a larger buffer (strided)
    bool _src_use_permute;
    bool _dst_use_permute;
    bool _src_transpose;
    bool _use_dst_shape;
    bool _use_dst_alloc;

    std::string vars() override {
        if (_use_dst_alloc) {
            return VARS_TO_STR8(type_src, type_dst, ne_src, ne_dst, permute_src, permute_dst, _src_transpose, dst_alloc);
        }
        if (_use_dst_shape) {
            return VARS_TO_STR7(type_src, type_dst, ne_src, ne_dst, permute_src, permute_dst, _src_transpose);
        }
        return VARS_TO_STR6(type_src, type_dst, ne_src, permute_src, permute_dst, _src_transpose);
    }

    int64_t total_elements() const {
        return ne_src[0] * ne_src[1] * ne_src[2] * ne_src[3];
    }

    double max_nmse_err() override {
        if (type_src == type_dst) {
            return 0.0;
        }
        if (type_dst == GGML_TYPE_Q4_0 || type_dst == GGML_TYPE_Q4_1 || type_dst == GGML_TYPE_IQ4_NL ||
            type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1 || type_dst == GGML_TYPE_Q8_0) {
            // estimate what the max nmse error would be if one quantized value is
            // off by one. The test values are distributed in [-150,150], so it'll be
            // roughly (150*2.0 / 2^bits)^2, divided by the mean square value of the reference,
            // which is roughly 0.25*150^2 times the number of elements.
            double err_estimate = 1.0f/8.0f * 150.0f;
            if (type_dst == GGML_TYPE_IQ4_NL) {
                // iq4_nl values are a bit more spread out
                err_estimate *= 2.0f;
            }
            if (type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1) {
                err_estimate /= 2.0f;
            }
            if (type_dst == GGML_TYPE_Q8_0) {
                err_estimate /= 8.0f;
            }
            err_estimate *= err_estimate;
            err_estimate /= (150.0f*150.0f*0.25f)*float(total_elements());
            return err_estimate;
        }
        return 1e-6;
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) + ggml_nbytes(t->src[0]);
    }

    test_cpy(ggml_type type_src = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_src = {10, 10, 10, 1},
            std::array<int64_t, 4> ne_dst = {-1, -1, -1, -1},
            std::array<int64_t, 4> permute_src = {0, 0, 0, 0},
            std::array<int64_t, 4> permute_dst = {0, 0, 0, 0},
            bool transpose_src = false,
            std::array<int64_t, 4> dst_alloc = {0, 0, 0, 0})
        : type_src(type_src), type_dst(type_dst), ne_src(ne_src), ne_dst(ne_dst), permute_src(permute_src), permute_dst(permute_dst),
          dst_alloc(dst_alloc),
          _src_use_permute(permute_src[0] + permute_src[1] + permute_src[2] + permute_src[3] > 0),
          _dst_use_permute(permute_dst[0] + permute_dst[1] + permute_dst[2] + permute_dst[3] > 0),
          _src_transpose(transpose_src),
          _use_dst_shape(ne_dst[0] >= 0 && ne_dst[1] >= 0 && ne_dst[2] >= 0 && ne_dst[3] >= 0),
          _use_dst_alloc(dst_alloc[0] > 0){}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type_src, 4, ne_src.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        if (_src_use_permute) {
            src = ggml_permute(ctx, src, permute_src[0], permute_src[1], permute_src[2], permute_src[3]);
            ggml_set_name(src, "src_permuted");
        }

        if (_src_transpose) {
            src = ggml_transpose(ctx, src);
            ggml_set_name(src, "src_transposed");
        }

        std::array<int64_t, 4> dst_ne = _use_dst_shape ? ne_dst : std::array<int64_t, 4>{src->ne[0], src->ne[1], src->ne[2], src->ne[3]};
        ggml_tensor * dst;

        if (_use_dst_alloc) {
            // view a sub-block of a larger buffer -> strided dst
            ggml_tensor * dst_buf = ggml_new_tensor(ctx, type_dst, 4, dst_alloc.data());
            ggml_set_name(dst_buf, "dst_buf");
            dst = ggml_view_4d(ctx, dst_buf, dst_ne[0], dst_ne[1], dst_ne[2], dst_ne[3],
                dst_buf->nb[1], dst_buf->nb[2], dst_buf->nb[3], 0);
            ggml_set_name(dst, "dst_view");
        } else {
            dst = ggml_new_tensor(ctx, type_dst, 4, dst_ne.data());
            ggml_set_name(dst, "dst");

            if (_dst_use_permute) {
                dst = ggml_permute(ctx, dst, permute_dst[0], permute_dst[1], permute_dst[2], permute_dst[3]);
                ggml_set_name(dst, "dst_permuted");
            }
        }

        ggml_tensor * out = ggml_cpy(ctx, src, dst);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check if casting between f32 and i32 is consistent
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

// GGML_OP_CONT
struct test_cont : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    bool use_view_slice;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, use_view_slice);
    }

    test_cont(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 1},
            bool use_view_slice = false)
        : type(type), ne(ne), use_view_slice(use_view_slice) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");


        ggml_tensor * dst;
        if (use_view_slice) {
            dst = ggml_view_4d(ctx, src, src->ne[0], 1, src->ne[2], src->ne[3],
                src->nb[1], src->nb[2], src->nb[3], src->nb[0] * (src->ne[1] - 1));
            ggml_set_name(dst, "src_view_slice");
        } else {
            dst = ggml_transpose(ctx, src);
            ggml_set_name(dst, "src_transposed");
        }

        ggml_tensor * out = ggml_cont(ctx, dst);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ADD
// GGML_OP_SUB
// GGML_OP_MUL
// GGML_OP_DIV
struct test_bin_bcast : public test_case {
    using op_t = ggml_tensor * (*) (ggml_context *, ggml_tensor *, ggml_tensor *);
    op_t op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int, 4> nr;
    int nf; // number of fused ops, nf == 1 -> single op (no fusion)
    bool perm1; // permute src1?
    bool src_overlap; // src0 and src1 are overlapping views of the same buffer

    bool run_whole_graph() override { return nf > 1; }

    std::string vars() override {
        return VARS_TO_STR6(type, ne, nr, nf, perm1, src_overlap);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) * 3;
    }

    test_bin_bcast(op_t op, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 1, 1},
            std::array<int, 4> nr = {1, 2, 1, 1},
            int nf = 1,
            bool perm1 = false, bool src_overlap = false)
        : op(op), type(type), ne(ne), nr(nr), nf(nf), perm1(perm1), src_overlap(src_overlap) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(nf <= 16);

        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0]*nr[0], ne[1]*nr[1], ne[2]*nr[2], ne[3]*nr[3]);
        ggml_set_name(a, "a");

        ggml_tensor * b[16];
        for (int i = 0; i < nf; ++i) {
            if (perm1) {
                const int p[4] = { 1, 2, 0, 3 }; // hardcoded for now

                b[i] = ggml_new_tensor_4d(ctx, type, ne[p[0]], ne[p[1]], ne[p[2]], ne[p[3]]);
                b[i] = ggml_permute(ctx, b[i], p[0], p[1], p[2], p[3]);
            } else if (src_overlap) {
                b[i] = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], 2 * (ne[3] / 3), a->nb[1], a->nb[2], a->nb[3], (ne[3] / 3) * a->nb[3]);
            } else {
                b[i] = ggml_new_tensor(ctx, type, 4, ne.data());
            }
            ggml_set_name(b[i], (std::string("b") + std::to_string(i)).c_str());
        }

        // The backward pass supports broadcasting only for GGML_ADD:
        const bool grad_supported = op == ggml_add && ggml_are_same_shape(a, b[0]) && nf == 1 && !perm1;
        if (grad_supported) {
            ggml_set_param(a);
            ggml_set_param(b[0]);
        }

        ggml_tensor *out;

        if (src_overlap) {
            out = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], 2 * (ne[3] / 3), a->nb[1], a->nb[2], a->nb[3], 0);
        } else {
            out = a;
        }

        for (int i = 0; i < nf; ++i) {
            out = op(ctx, out, b[i]);
        }

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (op == ggml_mul || op == ggml_div) {
                // MUL and DIV have numerical issues around zero:
                init_tensor_uniform(t, 0.9f, 1.1f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    float grad_eps() override {
        return 0.1f * (op == ggml_mul ? ne[0]*ne[1]*ne[2]*ne[3] : 1);
    }

    bool grad_precise() override {
        return op == ggml_div;
    }

    double max_maa_err() override {
        return op == ggml_add ? 1e-4 : 1e-3;
    }
};

// GGML_OP_ADD_ID
struct test_add_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t n_embd;
    const int64_t n_experts;
    const int64_t n_experts_used;
    const int64_t n_token;

    std::string vars() override {
        return VARS_TO_STR6(type_a, type_b, n_embd, n_experts, n_experts_used, n_token);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) + ggml_nbytes(t->src[0]) + ggml_nbytes(t->src[2]);
    }

    test_add_id(ggml_type type_a = GGML_TYPE_F32,
            ggml_type type_b = GGML_TYPE_F32,
            int64_t n_embd = 128,
            int64_t n_experts = 16,
            int64_t n_experts_used = 8,
            int64_t n_token = 10)
        : type_a(type_a), type_b(type_b), n_embd(n_embd),
          n_experts(n_experts), n_experts_used(n_experts_used), n_token(n_token) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, type_a, n_embd, n_experts_used, n_token);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, type_b, n_embd, n_experts);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_experts, n_token);
        if (n_experts_used != n_experts) {
            ids = ggml_view_2d(ctx, ids, n_experts_used, n_token, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * out = ggml_add_id(ctx, a, b, ids);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                std::random_device rd;
                std::default_random_engine rng(rd());
                // ids
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i % n_experts;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_SCALE
struct test_scale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float scale;
    float bias;
    bool inplace;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, scale, bias, inplace);
    }

    test_scale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 10},
            float scale = 2.0f,
            float bias = 0.0f,
            bool inplace = false)
        : type(type), ne(ne), scale(scale), bias(bias), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out;
        if (inplace) {
            out = ggml_scale_bias_inplace(ctx, a, scale, bias);
        } else {
            out = ggml_scale_bias(ctx, a, scale, bias);
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
struct test_softcap : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float softcap;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SOFTCAP";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR3(type, ne, softcap);
    }

    test_softcap(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 10},
            float softcap = 30.0f)
        : type(type), ne(ne), softcap(softcap) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, a, 1.0f / softcap)), softcap);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SILU_BACK
struct test_silu_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float eps;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, eps);
    }

    test_silu_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f)
        : type(type), ne(ne), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(grad, "grad");

        ggml_tensor * out = ggml_silu_back(ctx, a, grad);
        ggml_set_name(out, "out");

        return out;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_NORM
struct test_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool v; // whether a is a non-contiguous view
    const float eps;
    const bool noncontig_rows;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, v, eps, noncontig_rows);
    }

    test_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool v = false,
            float eps = 1e-6f,
            bool noncontig_rows = false)
        : type(type), ne(ne), v(v), eps(eps), noncontig_rows(noncontig_rows) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const std::array<int64_t, 4> ne_a = noncontig_rows ?
            std::array<int64_t, 4>{ ne[1], ne[0], ne[2], ne[3] } : ne;
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (noncontig_rows) {
            a = ggml_permute(ctx, a, 1, 0, 2, 3);
            ggml_set_name(a, "permuted a");
        }
        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out = ggml_norm(ctx, a, eps);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float eps;
    const bool broadcast;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, eps, broadcast);
    }

    test_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 1, 1},
            float eps = 1e-5f,
            bool broadcast = false)
        : type(type), ne(ne), eps(eps), broadcast(broadcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0], ne[1] * 2, ne[2] * 2, ne[3] * 2};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * w = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");

        // Use a, w and b early to avoid OP_NONE in graph
        a = ggml_add(ctx, ggml_add(ctx, a, w), b);

        ggml_tensor * n = ggml_norm(ctx, a, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = ggml_add(ctx, m, b);
        ggml_set_name(out, "out");
        return out;
    }
};
// GGML_OP_RMS_NORM
struct test_rms_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool v; // whether a is a non-contiguous view
    const float eps;
    const bool inplace; // whether to do the operation inplace

    std::string vars() override {
        return VARS_TO_STR5(type, ne, v, eps, inplace);
    }

    test_rms_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool v = false,
            float eps = 1e-6f,
            bool inplace = false)
        : type(type), ne(ne), v(v), eps(eps), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out;
        if (inplace) {
            out = ggml_rms_norm_inplace(ctx, a, eps);
        } else {
            out = ggml_rms_norm(ctx, a, eps);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_RMS_NORM_BACK
struct test_rms_norm_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, eps);
    }

    test_rms_norm_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f)
        : type(type), ne(ne), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_rms_norm_back(ctx, a, b, eps);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }
};

// GGML_OP_RMS_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_rms_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;
    const bool multi_add; // test a sequence of adds feeding into rms_norm

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, broadcast, multi_add);
    }

    test_rms_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false, bool multi_add = false)
        : type(type), ne(ne), eps(eps), broadcast(broadcast), multi_add(multi_add) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * c = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");
        ggml_set_param(c);
        ggml_set_name(c, "c");

        // Use a, b and c early, so we don't end up with an OP_NONE between rms_norm and mul
        a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }
        ggml_tensor * out = ggml_add(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, a, eps), b), c);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_ADD + GGML_OP_RMS_NORM (fused operation)
struct test_add_rms_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_RMS_NORM";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, eps, broadcast);
    }

    test_add_rms_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false)
        : type(type), ne(ne), eps(eps), broadcast(broadcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");

        // ADD operation followed by RMS_NORM
        ggml_tensor * add_result = ggml_add(ctx, a, b);
        ggml_set_name(add_result, "add_result");

        ggml_tensor * out = ggml_rms_norm(ctx, add_result, eps);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_UNARY(RELU) + GGML_OP_SQR (fused operation)
struct test_relu_sqr : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RELU_SQR";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_relu_sqr(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * r = ggml_relu(ctx, a);
        ggml_set_name(r, "relu");

        ggml_tensor * out = ggml_sqr(ctx, r);
        ggml_set_name(out, "out");

        return out;
    }
};

// SNAKE activation fusion: y = x + sin(a*x)^2 * inv_b
// CUDA backend matches the naive 5-op chain (mul, sin, sqr, mul, add)
// and dispatches a single fused kernel.
struct test_snake_fuse : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;   // [T, C, D2, D3]

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SNAKE_FUSE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        // BF16 epsilon ~ 7.8e-3, F16 epsilon ~ 9.7e-4: relax tolerance to match
        // the natural roundoff drift between the naive CPU chain and the fused
        // CUDA kernel. F32 keeps the default tight bound.
        switch (type) {
            case GGML_TYPE_BF16: return 5e-3;
            case GGML_TYPE_F16:  return 5e-5;
            default:             return 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_snake_fuse(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {256, 192, 1, 1})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(x, "x");

        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, ne[1]);
        ggml_set_name(a, "a");

        ggml_tensor * inv_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, ne[1]);
        ggml_set_name(inv_b, "inv_b");

        // exact 5-op chain that BigVGAN / Vocos frontends emit
        ggml_tensor * ax     = ggml_mul(ctx, x, a);
        ggml_tensor * sin_ax = ggml_sin(ctx, ax);
        ggml_tensor * sin_sq = ggml_sqr(ctx, sin_ax);
        ggml_tensor * scaled = ggml_mul(ctx, sin_sq, inv_b);
        ggml_tensor * out    = ggml_add(ctx, x, scaled);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // x in [-pi, pi] to exercise sin periodicity, params in default [-1, 1]
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            if (name == "x") {
                init_tensor_uniform(t, -3.14159f, 3.14159f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};


struct test_dsv4_hc : public test_case {
    static constexpr int64_t hc = 4;

    ggml_tensor * out = nullptr;

    static uint32_t tensor_seed(const ggml_tensor * t) {
        uint32_t seed = 2166136261u;
        for (const char * p = ggml_get_name(t); *p; ++p) {
            seed ^= (uint8_t) *p;
            seed *= 16777619u;
        }
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            seed ^= (uint32_t) t->ne[i];
            seed *= 16777619u;
        }
        return seed;
    }

    static bool tensor_range(const std::string & name, float & lo, float & hi) {
        if (name == "mixes") {
            lo = -2.0f; hi = 2.0f; return true;
        }
        if (name == "scale") {
            lo = -0.5f; hi = 0.5f; return true;
        }
        if (name == "base") {
            lo = -0.25f; hi = 0.25f; return true;
        }
        if (name == "weights" || name == "comb") {
            lo = 0.0f; hi = 1.0f; return true;
        }
        if (name == "post") {
            lo = 0.0f; hi = 2.0f; return true;
        }
        if (name == "gate") {
            lo = -4.0f; hi = 4.0f; return true;
        }
        if (name == "x" || name == "residual") {
            lo = -1.0f; hi = 1.0f; return true;
        }
        return false;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            float lo;
            float hi;
            if (!tensor_range(name, lo, hi)) {
                init_tensor_uniform(t);
                continue;
            }

            GGML_ASSERT(t->type == GGML_TYPE_F32);
            std::mt19937 rng(tensor_seed(t));
            std::uniform_real_distribution<float> dist(lo, hi);
            std::vector<float> data(ggml_nelements(t));
            for (float & v : data) {
                v = dist(rng);
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
        }
    }
};

struct test_dsv4_hc_comb : public test_dsv4_hc {
    const int64_t n_tokens;
    const int32_t n_iter;
    const float eps;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_COMB";
    }

    std::string vars() override {
        return VARS_TO_STR3(n_tokens, n_iter, eps);
    }

    test_dsv4_hc_comb(int64_t n_tokens = 17, int32_t n_iter = 4, float eps = 1e-6f)
        : n_tokens(n_tokens), n_iter(n_iter), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * mixes = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (2 + hc)*hc, n_tokens);
        ggml_set_name(mixes, "mixes");

        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        ggml_set_name(scale, "scale");

        ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (2 + hc)*hc);
        ggml_set_name(base, "base");

        out = ggml_dsv4_hc_comb(ctx, mixes, scale, base, eps, n_iter);
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_dsv4_hc_pre : public test_dsv4_hc {
    const int64_t n_embd;
    const int64_t n_tokens;
    const bool    gated;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_PRE";
    }

    std::string vars() override {
        return VARS_TO_STR3(n_embd, n_tokens, gated);
    }

    test_dsv4_hc_pre(int64_t n_embd = 31, int64_t n_tokens = 17, bool gated = false)
        : n_embd(n_embd), n_tokens(n_tokens), gated(gated) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(x, "x");

        if (gated) {
            ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
            ggml_set_name(gate, "gate");

            out = ggml_dsv4_hc_pre_gated(ctx, x, gate, 1.0f/hc);
        } else {
            ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
            ggml_set_name(weights, "weights");

            out = ggml_dsv4_hc_pre(ctx, x, weights);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_dsv4_hc_post : public test_dsv4_hc {
    const int64_t n_embd;
    const int64_t n_tokens;
    const bool    identity;
    const bool    gated;
    const bool    strided_gate;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_POST";
    }

    std::string vars() override {
        return VARS_TO_STR5(n_embd, n_tokens, identity, gated, strided_gate);
    }

    test_dsv4_hc_post(int64_t n_embd = 31, int64_t n_tokens = 17, bool identity = false, bool gated = false, bool strided_gate = false)
        : n_embd(n_embd), n_tokens(n_tokens), identity(identity), gated(gated), strided_gate(strided_gate) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_name(x, "x");

        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(residual, "residual");

        ggml_tensor * post = nullptr;
        if (strided_gate) {
            ggml_tensor * joint = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc + 256, n_tokens);
            ggml_set_name(joint, "joint");
            post = ggml_view_2d(ctx, joint, hc, n_tokens, joint->nb[1], ggml_row_size(GGML_TYPE_F32, 256));
        } else {
            post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
        }
        ggml_set_name(post, "post");

        ggml_tensor * comb = nullptr;
        if (!identity) {
            comb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, n_tokens);
            ggml_set_name(comb, "comb");
        }

        out = gated ? ggml_dsv4_hc_post_gated(ctx, x, residual, post, comb, 0.25f, 2.0f) :
                      ggml_dsv4_hc_post(ctx, x, residual, post, comb);
        ggml_set_name(out, "out");
        return out;
    }
};


// GGML_OP_SSM_CONV
struct test_ssm_conv : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;

    std::string vars() override {
        return VARS_TO_STR3(type, ne_a, ne_b);
    }

    test_ssm_conv(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 10, 10, 1},
            std::array<int64_t, 4> ne_b = {3, 3, 1, 1})
        : type(type), ne_a(ne_a), ne_b(ne_b) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a   = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_tensor * b   = ggml_new_tensor(ctx, type, 4, ne_b.data());
        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);
        return out;
    }
};

// GGML_OP_SSM_CONV + GGML_OP_ADD (channel-wise bias, optional) + GGML_OP_UNARY(SILU) (fused operation)
struct test_ssm_conv_bias_silu : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const bool fuse_bias;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_BIAS_SILU";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, ne_b, fuse_bias);
    }

    test_ssm_conv_bias_silu(ggml_type type, std::array<int64_t, 4> ne_a, std::array<int64_t, 4> ne_b,
            bool fuse_bias)
        : type(type), ne_a(ne_a), ne_b(ne_b), fuse_bias(fuse_bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne_b.data());
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);

        if (fuse_bias) {
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, type, out->ne[0]);
            ggml_set_name(bias, "bias");
            out = ggml_add(ctx, out, bias);
        }

        out = ggml_silu(ctx, out);

        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_SSM_SCAN
struct test_ssm_scan : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    xbc_overlap;
    const int64_t K;
    const bool    weak_decay;

    std::string vars() override {
        return VARS_TO_STR10(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, xbc_overlap, K, weak_decay);
    }

    test_ssm_scan(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 1, // 1 = Mamba-1; > 1 = Mamba-2 (scalar A per head)
            int64_t n_head  = 32,
            int64_t n_group = 1,
            int64_t n_seq_tokens = 32,
            int64_t n_seqs = 32,
            bool xbc_overlap = false,
            int64_t K = 1,
            bool weak_decay = false)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), xbc_overlap(xbc_overlap), K(K), weak_decay(weak_decay) {}

    double max_nmse_err() override {
        // SSD path (head_dim > 1) uses FP16 intermediates (M matrix, X_dt); Mamba-1 is pure FP32.
        return (head_dim > 1) ? 2e-7 : 1e-7;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * s   = ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, (head_dim > 1) ? 1 : d_state, n_head);
        ggml_tensor * x;
        ggml_tensor * B;
        ggml_tensor * C;

        if (xbc_overlap) {
            ggml_tensor * xbc = ggml_new_tensor_4d(ctx, type, d_state, n_head, n_seq_tokens, 2 * n_seqs);
            x = ggml_view_4d(ctx, xbc, head_dim, n_head, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], xbc->nb[3]);
            B = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 0);
            C = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 2 * xbc->nb[3]);
        } else {
            x = ggml_new_tensor_4d(ctx, type, head_dim, n_head, n_seq_tokens, n_seqs);
            B = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
            C = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
        }
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);
        ggml_tensor * out = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);
        return out;
    }


    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                // ids: permutation of [0..n_seqs)
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else if (ggml_is_view_op(t->op)) {
                continue;
            } else if (t->ne[1] == n_head && t->ne[2] == 1) {
                // A {1 or d_state, n_head}: negative decay (2-D tensor, ne[2]==1 distinguishes from 3-D/4-D tensors)
                init_tensor_uniform(t, weak_decay ? -0.02f : -1.0f, weak_decay ? -0.005f : -0.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_ssm_scan_rollback : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int64_t K;

    std::string vars() override {
        return VARS_TO_STR8(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, K);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_SCAN_ROLLBACK";
    }

    bool run_whole_graph() override {
        return true;
    }

    double max_err() override {
        return 1e-6;
    }

    double err(const float * a, const float * b, size_t n) override {
        double result = 0.0;
        for (size_t i = 0; i < n; ++i) {
            result = std::max(result, (double) fabsf(a[i]));
            result = std::max(result, (double) fabsf(b[i]));
        }
        return result;
    }

    test_ssm_scan_rollback(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 64,
            int64_t n_head  = 16,
            int64_t n_group = 2,
            int64_t n_seq_tokens = 8,
            int64_t n_seqs = 2,
            int64_t K = 3)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group),
          n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), K(K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * s   = ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, type, head_dim, n_head,       n_seq_tokens, n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, 1,        n_head);
        ggml_tensor * B   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * C   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);

        ggml_tensor * full = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);

        const int64_t y_elems     = head_dim * n_head * n_seq_tokens * n_seqs;
        const int64_t state_elems = d_state  * head_dim * n_head      * n_seqs;

        ggml_tensor * out = nullptr;
        for (int64_t slot = 0; slot < K; ++slot) {
            const int64_t prefix_tokens = n_seq_tokens - slot;

            ggml_tensor * x_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, x,  head_dim, n_head,  prefix_tokens, n_seqs, x->nb[1],  x->nb[2],  x->nb[3],  0));
            ggml_tensor * dt_prefix = ggml_cont(ctx, ggml_view_3d(ctx, dt, n_head,   prefix_tokens, n_seqs, dt->nb[1], dt->nb[2], 0));
            ggml_tensor * B_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, B,  d_state,  n_group, prefix_tokens, n_seqs, B->nb[1],  B->nb[2],  B->nb[3],  0));
            ggml_tensor * C_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, C,  d_state,  n_group, prefix_tokens, n_seqs, C->nb[1],  C->nb[2],  C->nb[3],  0));

            ggml_tensor * prefix = ggml_ssm_scan(ctx, s, x_prefix, dt_prefix, A, B_prefix, C_prefix, ids, /*K=*/1);

            ggml_tensor * full_state   = ggml_view_1d(ctx, full,   state_elems, (y_elems + slot*state_elems)*ggml_element_size(full));
            ggml_tensor * prefix_state = ggml_view_1d(ctx, prefix, state_elems, (head_dim*n_head*prefix_tokens*n_seqs)*ggml_element_size(prefix));
            ggml_tensor * diff         = ggml_sum(ctx, ggml_sqr(ctx, ggml_sub(ctx, full_state, prefix_state)));

            out = out == nullptr ? diff : ggml_add(ctx, out, diff);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else if (ggml_is_view_op(t->op)) {
                continue;
            } else if (t->ne[1] == n_head && t->ne[2] == 1) {
                init_tensor_uniform(t, -1.0f, -0.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_RWKV_WKV6
struct test_rwkv_wkv6 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv6(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * tf  = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size, head_count }.data());
        ggml_tensor * td  = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, s);
        return out;
    }
};

// GGML_OP_GATED_DELTA_NET
struct test_gated_delta_net : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    permuted;
    const bool    kda;
    const int64_t K; // snapshot slot count: 1 = final-only, >1 = last K states

    const bool misaligned_state;
    const bool misaligned_v; // v rows start 4 bytes past a 16-byte boundary (no 16-byte row copies)

    std::string vars() override {
        return VARS_TO_STR11(type, head_count, head_size, n_seq_tokens, n_seqs, v_repeat, permuted, kda, K, misaligned_state, misaligned_v);
    }

    test_gated_delta_net(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 16, int64_t n_seq_tokens = 1, int64_t n_seqs = 1,
            int v_repeat = 1, bool permuted = false, bool kda = false, int64_t K = 1, bool misaligned_state = false,
            bool misaligned_v = false)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), permuted(permuted), kda(kda), K(K), misaligned_state(misaligned_state),
          misaligned_v(misaligned_v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        if (permuted) {
            // create with dims 1 and 2 swapped, then permute back to get non-contiguous layout
            q = ggml_permute(ctx, ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs), 0, 2, 1, 3);
            k = ggml_permute(ctx, ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs), 0, 2, 1, 3);
            v = ggml_permute(ctx, ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count * v_repeat, n_seqs), 0, 2, 1, 3);
        } else {
            q = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            if (misaligned_v) {
                const size_t  row_bytes = head_size * ggml_type_size(type);
                const int64_t n_v       = head_size * head_count * v_repeat * n_seq_tokens * n_seqs;
                ggml_tensor * storage   = ggml_new_tensor_1d(ctx, type, n_v + 1);
                v = ggml_view_4d(ctx, storage, head_size, head_count * v_repeat, n_seq_tokens, n_seqs,
                                 row_bytes, row_bytes * head_count * v_repeat,
                                 row_bytes * head_count * v_repeat * n_seq_tokens, ggml_type_size(type));
            } else {
                v = ggml_new_tensor_4d(ctx, type, head_size, head_count * v_repeat, n_seq_tokens, n_seqs);
            }
        }
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * state;
        if (misaligned_state) {
            const size_t row_bytes = head_size * ggml_type_size(type);
            ggml_tensor * storage = ggml_new_tensor_1d(ctx, type, head_size * head_size * head_count * v_repeat * n_seqs + 1);
            state = ggml_view_4d(ctx, storage, head_size, head_size, head_count * v_repeat, n_seqs,
                                row_bytes, row_bytes * head_size, row_bytes * head_size * head_count * v_repeat,
                                ggml_type_size(type));
        } else {
            state = ggml_new_tensor_4d(ctx, type, head_size, head_size, head_count * v_repeat, n_seqs);
        }
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(state, "state");
        // q/k are L2-normalised in qwen35/kimi-linear before delta_net
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        ggml_tensor * out   = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, K);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_gdn_extreme_gate : public test_gated_delta_net {
    const bool mixed;
    explicit test_gdn_extreme_gate(bool mixed, int64_t tokens = 128, int64_t sequences = 1)
        : test_gated_delta_net(GGML_TYPE_F32, 4, 128, tokens, sequences), mixed(mixed) {}
    std::string vars() override { return "gdn_extreme," + VARS_TO_STR3(mixed, n_seq_tokens, n_seqs); }
    void initialize_tensors(ggml_context * ctx) override {
        test_gated_delta_net::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "g") == 0) {
                std::vector<float> gates(ggml_nelements(t), -1e38f);
                if (mixed) {
                    for (size_t i = 0; i < gates.size(); ++i) {
                        gates[i] = (i / head_count) % 2 == 0 ? -1e10f : -1.0f;
                    }
                }
                ggml_backend_tensor_set(t, gates.data(), 0, gates.size()*sizeof(float));
            }
        }
    }
};

// GDN_STATE_GATHER: whole-graph reproduction of the Qwen3.8 decode op chain around the
// gated_delta_net, so the decode-stack CUDA fusions actually see the model-shaped graph:
//
//   GET_ROWS(ssm_cache) -> reshape_4d -> gdn(q,k,v,g,b, state)   (state gather, elided copy)
//   GET_ROWS(ssm_cache) -> extra rows -> CPY into cache view      (build_rs "extra" copy)
//   CPY(view(gdn tail) -> view(ssm_cache))                        (state write-back)
//
// Mirrors src/llama-graph.cpp build_rs (3360-3378) and src/models/delta-net-base.cpp
// build_recurrent_attn (555-603). The written-back ssm_cache contents are compared as a
// test output in addition to the attention output. The build_rs state-zero clear and the
// zero-sized extra copy of plain decode are omitted (the matcher ignores them).
//
// row_map picks the row ids (s_copy) the sequences gather; sequence s writes back row rs_head + s.
// The recurrent cache permutes and shares cells between ubatches, so with several sequences a
// gathered row can be another sequence's write-back row: those maps catch a kernel that lets one
// sequence's write-back land before another sequence has read its state.
//
// K > 1 is the MTP rollback layout (n_rs_seq = K - 1): the cache holds K planes of mem_size rows
// (llama-memory-recurrent.cpp:99), the gdn writes its newest min(T, K) snapshots and sequence s's
// slot k goes to row k*mem_size + rs_head + s (delta-net-base.cpp:640-655). plane offsets the
// gathered rows by plane*mem_size, as after a rollback that reads another plane.
//
// Which sequence's blocks run first is up to the scheduler, so an unprotected row may still pass.
// GGML_CUDA_GDN_SEQ_ORDER=asc|desc makes the CUDA GDN run one sequence per launch in that order;
// tests/CMakeLists.txt runs these cases in both orders, so every (writer, reader) pair runs
// writer-first in one of them.
enum gdn_row_map {
    GDN_ROWS_IDENTITY,  // s -> rs_head + s
    GDN_ROWS_REVERSED,  // s -> rs_head + n_seqs-1-s
    GDN_ROWS_ROTATED,   // s -> rs_head + (s+1) % n_seqs
    GDN_ROWS_SHARED,    // s -> rs_head + (s & ~1): pairs share the even sequence's row
    GDN_ROWS_MIXED,     // even s read rows below rs_head, odd s the reversed rows
};

struct test_gdn_state_gather : public test_case {
    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int64_t n_rs_extra; // rollback rows build_rs moves with a second GET_ROWS+CPY
    const int     row_map;
    const int64_t rs_head;    // first written cache row
    const int64_t K;          // snapshot slots (1 + n_rs_seq)
    const int64_t plane;      // rollback plane the gathered rows sit in

    std::string vars() override {
        return VARS_TO_STR9(head_count, head_size, n_seq_tokens, n_seqs, n_rs_extra, row_map, rs_head, K, plane);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_STATE_GATHER";
    }

    bool run_whole_graph() override { return true; }

    test_gdn_state_gather(int64_t head_count = 4, int64_t head_size = 128, int64_t n_seq_tokens = 1,
            int64_t n_seqs = 1, int64_t n_rs_extra = 0, int row_map = GDN_ROWS_IDENTITY, int64_t rs_head = 0,
            int64_t K = 1, int64_t plane = 0)
        : head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens),
          n_seqs(n_seqs), n_rs_extra(n_rs_extra), row_map(row_map), rs_head(rs_head), K(K), plane(plane) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S_v = head_size;
        const int64_t H   = head_count;
        const int64_t T   = n_seq_tokens;
        const int64_t B   = n_seqs;
        const int64_t D   = S_v * S_v * H; // per-sequence state row size (n_embd_s)

        // the recurrent-state cache: one row per (rollback slot, sequence), like
        // llama_memory_recurrent's s_l tensor (src/llama-memory-recurrent.cpp:101)
        const int64_t mem_size = rs_head + B + n_rs_extra;
        const int64_t n_rs     = mem_size * K;
        ssm_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n_rs);
        ggml_set_name(ssm_cache, "ssm_cache");

        // build_rs (src/llama-graph.cpp:3360-3378)
        ggml_tensor * states = ggml_reshape_2d(ctx, ssm_cache, D, n_rs);
        ggml_tensor * s_copy_main  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        ggml_set_name(s_copy_main, "s_copy_main");

        // the state rows the gdn consumes (GET_ROWS at llama-graph.cpp:3370, then the
        // reshape_4d qwen35.cpp:392 applies) — expanded first so the extra-row copy below
        // lands between the GET_ROWS and the gdn, exactly as build_rs orders it
        ggml_tensor * state = ggml_reshape_4d(ctx,
            ggml_get_rows(ctx, states, s_copy_main), S_v, S_v, H, B);
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, state);
        }

        // the extra rows build_rs copies into the cache tail (llama-graph.cpp:3374-3378): real rows
        // only when the ubatch's cell range is wider than its sequences (n_rs > n_seqs), with or
        // without rollback; zero-sized (and omitted) when the cells are contiguous, which is the
        // steady state of -np N decode, MTP included. The copy writes the cache between the
        // GET_ROWS and the gdn, which is what makes the matcher refuse the gather
        if (n_rs_extra > 0) {
            ggml_tensor * s_copy_extra = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rs_extra);
            ggml_set_name(s_copy_extra, "s_copy_extra");
            ggml_tensor * states_extra = ggml_get_rows(ctx, states, s_copy_extra);
            if (gf != nullptr) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx, states_extra,
                    ggml_view_2d(ctx, ssm_cache, D, n_rs_extra, ssm_cache->nb[1], (rs_head + B) * ssm_cache->nb[1])));
            }
        }

        // the delta-net inputs (qwen35.cpp build_layer_attn_linear shapes)
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, T, B);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, T, B);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, T, B);
        ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,  H, T, B);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,  H, T, B);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        ggml_set_name(g, "g");
        ggml_set_name(b, "beta");
        // q/k are L2-normalised in qwen35 before delta_net
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);

        // the gdn (delta-net-base.cpp:449 for K=1, :620 with rollback snapshots)
        ggml_tensor * gdn_out = ggml_gated_delta_net(ctx, q, k, v, g, b, state, K);

        // the attention output view (delta-net-base.cpp:577-582)
        out_attn = ggml_view_4d(ctx, gdn_out, S_v, H, T, B,
            ggml_row_size(gdn_out->type, S_v),
            ggml_row_size(gdn_out->type, S_v * H),
            ggml_row_size(gdn_out->type, S_v * H * T), 0);
        ggml_set_name(out_attn, "attn_out");
        // expand the gdn itself before the write-back, so the snapshot CPY is a node
        // after it (the cache-write matcher requires the cpy to follow the gdn)
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, out_attn);
        }

        // the state write-back (delta-net-base.cpp:640-655): the gdn snapshot tail is copied
        // into the cache rows the next decode step gathers (slot k: rows k*mem_size + rs_head + s)
        const size_t  row_size  = ssm_cache->nb[1];
        const int64_t n_written = std::min(T, K);
        ggml_tensor * src = ggml_view_3d(ctx, gdn_out,
            D, B, n_written,
            ggml_row_size(gdn_out->type, D),
            ggml_row_size(gdn_out->type, D * B),
            ggml_row_size(gdn_out->type, S_v * H * T * B));
        ggml_tensor * dst = ggml_view_3d(ctx, ssm_cache,
            D, B, n_written, row_size, mem_size * row_size, rs_head * row_size);
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src, dst));
        }

        // the whole cache is compared as an output: the write-back rows, the extra rows and
        // the untouched rows (a fused kernel writing outside its slot would be caught)
        cache_check = ggml_view_2d(ctx, ssm_cache, D, n_rs, row_size, 0);
        ggml_set_name(cache_check, "ssm_state");
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, cache_check);
        }

        // final reshape as the model's output projection input would see ([S_v*H, T*B])
        return ggml_reshape_2d(ctx, out_attn, S_v * H, T * B);
    }

    // verify the final output and the written-back state/cache tensors
    std::vector<ggml_tensor *> fusion_test_nodes() override {
        return { out_attn, cache_check };
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s_copy_main") == 0 || strcmp(t->name, "s_copy_extra") == 0) {
                // row indices: sequence i reads the row row_map gives it, extra rows sit at the tail
                std::vector<int32_t> data(ggml_nelements(t));
                const bool    extra = strcmp(t->name, "s_copy_extra") == 0;
                const int32_t h0    = (int32_t) rs_head;
                const int32_t B     = (int32_t) n_seqs;
                const int32_t p0    = (int32_t) (plane * (rs_head + n_seqs + n_rs_extra));
                for (int32_t i = 0; i < (int32_t) ggml_nelements(t); i++) {
                    if (extra) {
                        data[i] = h0 + B + i;
                        continue;
                    }
                    switch (row_map) {
                        case GDN_ROWS_REVERSED: data[i] = h0 + B - 1 - i;                          break;
                        case GDN_ROWS_ROTATED:  data[i] = h0 + (i + 1) % B;                        break;
                        case GDN_ROWS_SHARED:   data[i] = h0 + (i & ~1);                           break;
                        case GDN_ROWS_MIXED:    data[i] = i % 2 == 0 ? (i / 2) % std::max(h0, 1) : h0 + B - 1 - i; break;
                        default:                data[i] = h0 + i;                                  break;
                    }
                    data[i] += p0;
                }
                if (!data.empty()) {
                    ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
                }
            } else if (strcmp(t->name, "g") == 0) {
                // mild decay: the initial state stays a large part of every output, so a sequence that
                // starts from another sequence's state misses the tolerance by a wide margin
                init_tensor_uniform(t, -1.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

  private:
    ggml_tensor * out_attn    = nullptr;
    ggml_tensor * cache_check = nullptr;
    ggml_tensor * ssm_cache   = nullptr;
};

// SSM_CONV_STATE: whole-graph reproduction of the Qwen3.8 conv-state op chain, as
// llm_build_delta_net_base::build_conv_state (src/models/delta-net-base.cpp:449-525) builds it:
//
//   GET_ROWS(conv_cache) -> reshape_3d {d_conv-1, channels, n_seqs}          (elided)
//   transpose(qkv_mixed) -> CONCAT(state, x, dim 0)                          (elided)
//   SSM_CONV(concat, conv1d_weight) [+ ADD bias] + SILU                      (fused)
//   CPY(view(concat, last d_conv-1 cols from start s) -> view(conv_cache))   (elided snapshot)
//
// The written-back conv_cache contents are compared as a test output in addition to the conv
// output. Qwen3.8 applies SSM_CONV -> SILU without a bias (qwen35.cpp:395-398); Mamba-style
// models insert the ADD — both forms are covered.
struct test_ssm_conv_state : public test_case {
    const int64_t d_conv;    // conv kernel size (Qwen3.8: 4)
    const int64_t channels; // conv channels (Qwen3.8: 10240; must be % 128 == 0 for the fusion)
    const int64_t n_tokens;
    const int64_t n_seqs;
    const int64_t n_snap;    // rollback snapshot copies (n_rs_seq + 1)
    const bool    fuse_bias; // ADD(bias) between conv and silu (Mamba-style)
    // the conv output is placed on qkv_mixed's memory, as an allocator that reuses x's buffer would place it; the
    // fused kernel reads x while it writes, so the CUDA fusion must refuse and the unfused chain run
    const bool    alias_out;
    const int64_t expect_fused; // conv-state fusions the CUDA backend must run for this case; -1 unchecked

    std::string vars() override {
        return VARS_TO_STR6(d_conv, channels, n_tokens, n_seqs, n_snap, fuse_bias) +
               (alias_out ? ",alias_out=1" : "") + (expect_fused >= 0 ? "," + VAR_TO_STR(expect_fused) : "");
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override {
        return { expect_fused >= 0 ? "ssm_conv_state" : nullptr, expect_fused };
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_STATE";
    }

    bool run_whole_graph() override { return true; }

    test_ssm_conv_state(int64_t d_conv = 4, int64_t channels = 1024, int64_t n_tokens = 1,
            int64_t n_seqs = 1, int64_t n_snap = 1, bool fuse_bias = false, bool alias_out = false,
            int64_t expect_fused = -1)
        : d_conv(d_conv), channels(channels), n_tokens(n_tokens), n_seqs(n_seqs),
          n_snap(n_snap), fuse_bias(fuse_bias), alias_out(alias_out), expect_fused(expect_fused) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t d_state   = d_conv - 1;
        const int64_t nr        = channels;
        const int64_t n_t       = n_tokens;
        const int64_t row_count = d_state * nr;

        // the conv-state cache: row s is rollback slot s, the last row stays untouched so a
        // fused kernel writing outside its slot is caught (the model's r_l layout:
        // (s_slot * mem_size + kv_head) * row_size with mem_size=1, kv_head=0)
        const int64_t n_rs = n_snap + 1;
        conv_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_count, n_rs);
        ggml_set_name(conv_cache, "conv_cache");

        // build_rs + reshape (delta-net-base.cpp:463-466)
        ggml_tensor * states = ggml_reshape_2d(ctx, conv_cache, row_count, n_rs);
        ggml_tensor * s_copy = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_set_name(s_copy, "s_copy");
        ggml_tensor * conv_states = ggml_reshape_3d(ctx,
            ggml_get_rows(ctx, states, s_copy), d_state, nr, n_seqs);

        // qkv_mixed [channels, n_t, n_seqs] transposed to {n_t, nr, n_seqs} (delta-net-base.cpp:469)
        ggml_tensor * qkv_mixed = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, n_t, n_seqs);
        ggml_set_name(qkv_mixed, "qkv_mixed");
        ggml_tensor * x_t = ggml_transpose(ctx, qkv_mixed);

        // the concat input (delta-net-base.cpp:472)
        ggml_tensor * conv_input = ggml_concat(ctx, conv_states, x_t, 0);
        ggml_set_name(conv_input, "conv_input");

        // the snapshot copies (delta-net-base.cpp:479-522): the last d_state columns
        // starting at s_idx, written into rollback slot s_slot of the cache
        const size_t row_size = conv_cache->nb[1];
        for (int64_t t = 1; t <= n_snap; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - d_state - n_snap + t);
            const int64_t s_slot = n_snap - t;

            ggml_tensor * conv_state_last = ggml_view_3d(ctx, conv_input,
                    d_state, nr, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    ggml_row_size(conv_input->type, s_idx));
            ggml_tensor * conv_state_update = ggml_view_2d(ctx, conv_cache,
                    row_count, n_seqs, row_size, s_slot * row_size);
            if (gf != nullptr) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx, conv_state_last, conv_state_update));
            }
        }

        // the consumer (qwen35.cpp:395-399): SSM_CONV -> SILU; the bias ADD is the
        // Mamba-style variant also matched by the fusion
        ggml_tensor * conv1d_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, nr);
        ggml_set_name(conv1d_w, "conv1d_w");
        out_conv = ggml_ssm_conv(ctx, conv_input, conv1d_w);
        if (fuse_bias) {
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nr);
            ggml_set_name(bias, "bias");
            out_conv = ggml_add(ctx, out_conv, bias);
        }
        out_conv = ggml_silu(ctx, out_conv);
        ggml_set_name(out_conv, "conv_out");
        if (alias_out) {
            GGML_ASSERT(ggml_nbytes(out_conv) == ggml_nbytes(qkv_mixed));
            out_conv->view_src  = qkv_mixed;
            out_conv->view_offs = 0;
        }
        // expand the conv chain before the cache check so the snapshot CPYs sit between the
        // CONCAT and the SSM_CONV in node order, exactly as the model builds it
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, out_conv);
        }

        // the whole cache is compared as an output: the snapshot rows and the untouched row
        cache_check = ggml_view_2d(ctx, conv_cache, row_count, n_rs, row_size, 0);
        ggml_set_name(cache_check, "conv_state");
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, cache_check);
        }

        return out_conv;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        return { out_conv, cache_check };
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s_copy") == 0) {
                // the live conv state sits in rollback slot 0's row
                std::vector<int32_t> data(ggml_nelements(t), 0);
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else if (strcmp(t->name, "conv1d_w") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

  private:
    ggml_tensor * out_conv     = nullptr;
    ggml_tensor * cache_check  = nullptr;
    ggml_tensor * conv_cache   = nullptr;
};

// GDN_LAYOUT_EXACT: one gated delta net computed twice on identical inputs, the second with v copied to rows 4 bytes
// past a 16-byte boundary. Where a backend picks its kernel by operand alignment (CUDA's whole-head MMA kernel stages
// rows with 16-byte copies; misaligned rows keep the shared-memory-state kernel), the two kernels must agree bit for
// bit. The compared node is the difference, so any nonzero value fails (an NMSE gate cannot see a dropped 2^-11
// cross term).
struct test_gdn_layout_exact : public test_case {
    const int64_t head_count, n_tokens, n_seqs, v_repeat;

    std::string vars() override { return VARS_TO_STR4(head_count, n_tokens, n_seqs, v_repeat); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_LAYOUT_EXACT";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { diff }; }

    // CUDA's fp32 GDN path is not layout-exact by design: on sm_120 and GB10 aligned rows from 128 tokens take the
    // chunked kernel and misaligned rows the recurrent one
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_fusion_counter(backend, "gdn_mma_enabled") == 0 ?
            "CUDA GDN MMA kernels off (GGML_CUDA_GDN_MMA): only they promise layout-exact results" : nullptr;
    }

    double max_nmse_err() override { return 0.0; }

    double err(const float * a, const float * b, size_t n) override {
        double e = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isnan(a[i]) || std::isnan(b[i])) {
                return INFINITY;
            }
            e = std::max(e, (double) std::fabs(a[i] - b[i]));
        }
        return e;
    }

    test_gdn_layout_exact(int64_t head_count = 16, int64_t n_tokens = 130, int64_t n_seqs = 1, int64_t v_repeat = 3)
        : head_count(head_count), n_tokens(n_tokens), n_seqs(n_seqs), v_repeat(v_repeat) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t d = 128, hv = head_count * v_repeat;
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, head_count, n_tokens, n_seqs);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, head_count, n_tokens, n_seqs);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, hv, n_tokens, n_seqs);
        ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, n_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, n_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, hv, n_seqs);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        ggml_set_name(g, "g");
        ggml_set_name(beta, "beta");
        ggml_set_name(state, "state");
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);

        ggml_tensor * storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ggml_nelements(v) + 1);
        ggml_set_name(storage, "v_storage");
        ggml_tensor * v_mis = ggml_view_4d(ctx, storage, d, hv, n_tokens, n_seqs, v->nb[1], v->nb[2], v->nb[3], sizeof(float));
        v_mis = ggml_cpy(ctx, v, v_mis);

        ggml_tensor * a = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, 1);
        ggml_tensor * b = ggml_gated_delta_net(ctx, q, k, v_mis, g, beta, state, 1);
        diff = ggml_sub(ctx, a, b);
        ggml_set_name(diff, "out");
        return diff;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

  private:
    ggml_tensor * diff = nullptr;
};

// CONV_CHAIN_EXACT: the GDN conv chain of test_ssm_conv_state (concat(state, qkv^T) -> SSM_CONV -> SILU plus the
// conv-state snapshot CPYs) built twice on identical inputs. Chain R marks its concat as a graph output, which no
// backend may lay out privately or fuse through, so it is the backend's own reference path. The compared nodes are
// fused - reference differences: the CPU computes exact zeros, and any nonzero (or NaN) value on the backend fails,
// so the check is bitwise, not NMSE (an NMSE gate cannot see a 1e-4 relative error on one channel).
//   clobber:  after the concat has run, an in-place ADD rewrites qkv, as the graph allocator does when it reuses
//             qkv's memory; the conv is ordered after it. A kernel that reads qkv instead of the concat fails.
//   per_node: every node runs in its own graph (ggml_graph_view), as ggml_backend_sched computes a split when an
//             eval callback is set (imatrix, eval-callback); compared against the CPU with NMSE.
//   post:     what follows the conv: 0 = SILU (GDN, PLaMo-2), 1 = bias ADD then SILU (Mamba-1/2 and their hybrids),
//             2 = 2-D reshape then SILU (Kimi-Linear). 1 and 2 leave the conv unfused from the SILU.
//   fold:     the snapshot views are 2-D, [3, channels*n_seqs] with the sequences folded into dim 1, which is valid
//             in the reference layout only.
struct test_conv_chain_exact : public test_case {
    const int64_t channels;
    const int64_t n_tokens;
    const int64_t n_seqs;
    const int64_t n_snap;
    const bool    clobber;
    const bool    per_node;
    const int     post;
    const bool    fold;

    std::string vars() override {
        return VARS_TO_STR8(channels, n_tokens, n_seqs, n_snap, clobber, per_node, post, fold);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CONV_CHAIN_EXACT";
    }

    bool run_whole_graph() override { return !per_node; }

    double max_nmse_err() override { return per_node ? 1e-7 : 0.0; }

    double err(const float * a, const float * b, size_t n) override {
        if (per_node) {
            return nmse(a, b, n);
        }
        double e = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isnan(a[i]) || std::isnan(b[i])) {
                return INFINITY;
            }
            e = std::max(e, (double) std::fabs(a[i] - b[i]));
        }
        return e;
    }

    test_conv_chain_exact(int64_t channels = 1024, int64_t n_tokens = 64, int64_t n_seqs = 1, int64_t n_snap = 1,
            bool clobber = false, bool per_node = false, int post = 0, bool fold = false)
        : channels(channels), n_tokens(n_tokens), n_seqs(n_seqs), n_snap(n_snap), clobber(clobber),
          per_node(per_node), post(post), fold(fold) {}

    void expand(ggml_tensor * t) {
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, t);
        }
    }

    ggml_tensor * chain(ggml_context * ctx, ggml_tensor * cache, ggml_tensor * s_copy, ggml_tensor * qkv,
            ggml_tensor * w, ggml_tensor * b, ggml_tensor * dst, bool reference, std::vector<ggml_tensor *> & cpys) {
        const int64_t d_state = 3;

        ggml_tensor * states = ggml_reshape_3d(ctx, ggml_get_rows(ctx, cache, s_copy), d_state, channels, n_seqs);
        ggml_tensor * cat    = ggml_concat(ctx, states, ggml_transpose(ctx, qkv), 0);
        if (reference) {
            ggml_set_output(cat);
        }

        for (int64_t t = 1; t <= n_snap; ++t) {
            const int64_t s_idx = cat->ne[0] - d_state - n_snap + t;
            ggml_tensor * last  = fold ?
                ggml_view_2d(ctx, cat, d_state, channels*n_seqs, cat->nb[1], ggml_row_size(cat->type, s_idx)) :
                ggml_view_3d(ctx, cat, d_state, channels, n_seqs, cat->nb[1], cat->nb[2],
                    ggml_row_size(cat->type, s_idx));
            ggml_tensor * slot  = ggml_view_2d(ctx, dst, d_state*channels, n_seqs, dst->nb[1], (t - 1)*dst->nb[2]);
            cpys.push_back(ggml_cpy(ctx, last, slot));
            expand(cpys.back());
        }

        if (clobber && !reference) {
            // qkv += cpy[0][0:channels]: runs after the concat (through the CPY); w + 0*qkv[0] == w orders the
            // conv after it
            ggml_tensor * qkv2 = ggml_add_inplace(ctx, qkv, ggml_view_1d(ctx, cpys[0], channels, 0));
            expand(qkv2);
            w = ggml_add(ctx, w, ggml_scale(ctx, ggml_view_1d(ctx, qkv2, 1, 0), 0.0f));
        }

        ggml_tensor * y = ggml_ssm_conv(ctx, cat, w);
        if (post == 1) {
            y = ggml_add(ctx, y, b);
        } else if (post == 2) {
            y = ggml_reshape_2d(ctx, y, channels, n_tokens*n_seqs);
        }
        return ggml_silu(ctx, y);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cache  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3*channels, n_seqs);
        ggml_tensor * s_copy = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_tensor * w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, channels);
        ggml_tensor * b      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        ggml_tensor * qkv_f  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, n_tokens, n_seqs);
        ggml_tensor * qkv_r  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, n_tokens, n_seqs);
        ggml_tensor * dst_f  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3*channels, n_seqs, n_snap);
        ggml_tensor * dst_r  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3*channels, n_seqs, n_snap);
        ggml_set_name(s_copy, "s_copy");
        ggml_set_name(w,      "conv1d_w");
        ggml_set_name(qkv_f,  "qkv_f");
        ggml_set_name(qkv_r,  "qkv_r");

        std::vector<ggml_tensor *> cpys_f;
        std::vector<ggml_tensor *> cpys_r;
        ggml_tensor * y_r = chain(ctx, cache, s_copy, qkv_r, w, b, dst_r, true,  cpys_r);
        ggml_tensor * y_f = chain(ctx, cache, s_copy, qkv_f, w, b, dst_f, false, cpys_f);

        check_nodes.clear();
        for (int64_t t = 0; t < n_snap; ++t) {
            check_nodes.push_back(ggml_sub(ctx, cpys_f[t], cpys_r[t]));
            expand(check_nodes.back());
        }
        ggml_tensor * dy = ggml_sub(ctx, y_f, y_r);
        check_nodes.push_back(dy);

        return dy;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        return per_node ? std::vector<ggml_tensor *>() : check_nodes;
    }

    void initialize_tensors(ggml_context * ctx) override {
        ggml_tensor * qkv_f = nullptr;
        ggml_tensor * qkv_r = nullptr;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s_copy") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = (int32_t) (data.size() - 1 - i);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
                continue;
            }
            if (strcmp(t->name, "qkv_f") == 0) {
                qkv_f = t;
            } else if (strcmp(t->name, "qkv_r") == 0) {
                qkv_r = t;
            }
            init_tensor_uniform(t);
        }
        GGML_ASSERT(qkv_f && qkv_r);
        std::vector<uint8_t> buf(ggml_nbytes(qkv_f));
        ggml_backend_tensor_get(qkv_f, buf.data(), 0, buf.size());
        ggml_backend_tensor_set(qkv_r, buf.data(), 0, buf.size());
    }

  private:
    std::vector<ggml_tensor *> check_nodes;
};

// ADD_SOFTPLUS_MUL: the Qwen3.8 GDN decay gate (src/models/qwen35.cpp:373-377):
//   alpha [num_v_heads, n_tokens, n_seqs] + ssm_dt [num_v_heads] -> SOFTPLUS -> * ssm_a [num_v_heads]
// with ssm_dt/ssm_a broadcast along dim 0, as the model's 1-D [ssm_dt_rank] tensors are.
struct test_add_softplus_mul : public test_case {
    const int64_t dt_rank;    // num_v_heads
    const int64_t n_tokens;
    const int64_t n_seqs;
    const bool    refusal;    // multi-use softplus: matcher must refuse (ggml_node_has_n_uses)

    std::string vars() override {
        return VARS_TO_STR4(dt_rank, n_tokens, n_seqs, refusal);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_SOFTPLUS_MUL";
    }

    bool run_whole_graph() override { return true; }

    test_add_softplus_mul(int64_t dt_rank = 48, int64_t n_tokens = 1, int64_t n_seqs = 1,
            bool refusal = false)
        : dt_rank(dt_rank), n_tokens(n_tokens), n_seqs(n_seqs), refusal(refusal) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // alpha: [num_v_heads, n_tokens, n_seqs] (qwen35.cpp:369-370)
        ggml_tensor * alpha = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dt_rank, n_tokens, n_seqs);
        ggml_set_name(alpha, "alpha");
        // ssm_dt / ssm_a: 1-D [ssm_dt_rank] (qwen35.cpp:84-85)
        ggml_tensor * ssm_dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dt_rank);
        ggml_tensor * ssm_a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dt_rank);
        ggml_set_name(ssm_dt, "ssm_dt");
        ggml_set_name(ssm_a,  "ssm_a");

        ggml_tensor * alpha_biased   = ggml_add(ctx, alpha, ssm_dt);
        ggml_tensor * alpha_softplus = ggml_softplus(ctx, alpha_biased);
        ggml_tensor * gate           = ggml_mul(ctx, alpha_softplus, ssm_a);

        if (refusal) {
            // give the softplus a second consumer: the matcher's ggml_can_fuse use-count
            // check (ggml_node_has_n_uses) must refuse the fusion
            return ggml_add(ctx, gate, alpha_softplus);
        }
        return gate;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "ssm_a") == 0) {
                // -A_log.exp(): small negative decay gates
                init_tensor_uniform(t, -8.0f, -0.001f);
            } else if (strcmp(t->name, "ssm_dt") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_LINEAR_ATTN
struct test_gla : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_gla(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * q   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * g   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_gated_linear_attn(ctx, k, v, q, g, s, pow(head_size, -0.5));
        return out;
    }
};

// GGML_OP_RWKV_WKV7
struct test_rwkv_wkv7 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv7(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * w   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * a   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * b   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        // Outputs may become NaN with long seqlen without these normalization
        a = ggml_l2_norm(ctx, a, 1e-7F);
        b = ggml_l2_norm(ctx, b, 1e-7F);
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv7(ctx, r, w, k, v, a, b, s);
        return out;
    }
};

// GGML_OP_MUL_MAT
// MUL_MAT(a, b) - MUL_MAT(view(a), b) for a K-quant weight a and one-hot activations b (token t selects column
// t % k, n >= k), so every output of either product is one dequantized weight value, exact in any accumulation order.
// On CUDA a view of the weight never takes the fused Q4_K/Q6_K kernel. With the fused kernel on (default) on sm_120 the
// view takes the dequant kernel (ggml_get_to_fp16_cuda) + cuBLAS route, so this compares every value the fused kernel
// decodes with it. Each product must give the same bits on any backend, so the result must be exactly zero.
// On GB10 with the fused kernel on (n >= kqf16_gb10_min_ne11), the view stays on MMQ (q8_1 activations, not exact): the difference
// is only bounded there, and post_compute_check compares every fused output bit for bit with GET_ROWS of the weight
// on the same backend rounded to half (the dequantize_q4_K/q6_K device functions of ggml_get_to_fp16_cuda).
struct test_mul_mat_kq_exact : public test_case {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return VARS_TO_STR4(type_a, m, n, k) + ",b=one_hot,out=fused-view";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return 0.0; }

    bool gb10_fused(ggml_backend_t backend) const {
        return (type_a == GGML_TYPE_Q4_K || type_a == GGML_TYPE_Q6_K) && n >= kqf16_gb10_min_ne11(type_a, m) &&
            cuda_kq_route_counter(backend, "gb10") == 1 && cuda_kq_route_counter(backend, "kqf16_on") == 1;
    }

    // The int8 Q4_K GEMM (GB10 default) takes a but not a_view: q8 activations on both sides, so like the
    // GB10 fused-vs-MMQ case the difference is only bounded; its exactness proof is the lab fixture's CPU twin.
    bool q4k_shape(ggml_backend_t backend) const { return type_a == GGML_TYPE_Q4_K && m >= 2048 && q4k_takes_batch(backend, n); }
    bool q4k_takes(ggml_backend_t backend) const { return q4k_shape(backend) && q4k_path_counter(backend, "gemm") >= 0; }

    // exactly one GEMM run per graph: a takes it, the view of a must not
    std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) override {
        return q4k_shape(backend) ? std::vector<std::pair<std::string, int64_t>>{ { "gemm", 1 } }
                                  : std::vector<std::pair<std::string, int64_t>>{};
    }

    // fused - MMQ on GB10: |diff| of one-hot products stays well under 1e-2 (q8_1 rounding of 1.0)
    double max_nmse_err(ggml_backend_t backend) override { return gb10_fused(backend) || q4k_takes(backend) ? 1e-2 : 0.0; }

    // max |a - b|: any nonzero output fails
    double err(const float * a, const float * b, size_t n) override {
        double e = 0.0;
        for (size_t i = 0; i < n; i++) {
            e = std::max(e, (double) std::fabs(a[i] - b[i]));
        }
        return e;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        if (!gb10_fused(backend) || q4k_takes(backend)) {
            return true;
        }
        ggml_tensor * a  = ggml_get_tensor(ctx, "a");
        ggml_tensor * ab = ggml_get_tensor(ctx, "ab");
        std::vector<uint8_t> qa(ggml_nbytes(a));
        ggml_backend_tensor_get(a, qa.data(), 0, qa.size());
        std::vector<float> w(m * k);
        {
            ggml_init_params params = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context_ptr rctx(ggml_init(params));
            ggml_tensor * wq   = ggml_new_tensor_2d(rctx.get(), type_a, k, m);
            ggml_tensor * ids  = ggml_new_tensor_1d(rctx.get(), GGML_TYPE_I32, m);
            ggml_tensor * rows = ggml_get_rows(rctx.get(), wq, ids);
            ggml_cgraph * gr = ggml_new_graph(rctx.get());
            ggml_build_forward_expand(gr, rows);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(rctx.get(), backend));
            std::vector<int32_t> idv(m);
            for (int64_t r = 0; r < m; r++) {
                idv[r] = (int32_t) r;
            }
            ggml_backend_tensor_set(wq, qa.data(), 0, qa.size());
            ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
            if (ggml_backend_graph_compute(backend, gr) != GGML_STATUS_SUCCESS) {
                printf("[GET_ROWS reference failed] ");
                return false;
            }
            ggml_backend_tensor_get(rows, w.data(), 0, w.size() * sizeof(float));
        }
        std::vector<float> got(m * n);
        ggml_backend_tensor_get(ab, got.data(), 0, got.size() * sizeof(float));
        int64_t bad = 0;
        for (int64_t t = 0; t < n; t++) {
            for (int64_t r = 0; r < m; r++) {
                const float want = ggml_fp16_to_fp32(ggml_fp32_to_fp16(w[r * k + t % k]));
                // value compare: a -0.0 weight accumulates to +0.0 in any GEMM
                bad += !(got[t * m + r] == want);
            }
        }
        if (bad != 0) {
            printf("[fused decode: %lld of %lld outputs differ from GET_ROWS] ", (long long) bad,
                   (long long) (m * n));
        }
        return bad == 0;
    }

    // the Metal tensor GEMM must take a and leave a_view; K < 64 stays on master's (non-kernel_mul_mm) route
    std::pair<ggml_type, bool> metal_tensor_gemm() override { return { type_a, k >= 64 }; }

    test_mul_mat_kq_exact(ggml_type type_a, int64_t m, int64_t n, int64_t k) : type_a(type_a), m(m), n(n), k(k) {
        GGML_ASSERT(n >= k);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_set_name(a, "a");
        ggml_tensor * a_view = ggml_view_2d(ctx, a, k, m, a->nb[1], 0);
        ggml_set_name(a_view, "a_view");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(b, "b");
        ggml_tensor * ab = ggml_mul_mat(ctx, a, b);
        ggml_set_name(ab, "ab");
        ggml_tensor * out = ggml_sub(ctx, ab, ggml_mul_mat(ctx, a_view, b));
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                std::vector<float> one_hot(ggml_nelements(t), 0.0f);
                for (int64_t i = 0; i < n; i++) {
                    one_hot[i * k + i % k] = 1.0f;
                }
                ggml_backend_tensor_set(t, one_hot.data(), 0, ggml_nbytes(t));
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }
};

// K-quant prefill routing: a Q4_K/Q6_K MUL_MAT at >= 2048 tokens takes the fused f16 GEMM only when that kernel
// takes the op. On GB10 every op it declines (Q6_K K % 1024 != 0, N % 128 != 0, GGML_PREC_F32, batched or
// non-contiguous activations) must stay on MMQ, never dequantize + cuBLAS; on sm_120 only the fused kernel's
// counter is checked (taken, or not taken when declined). Checked with the route counters (cuda_kq_route),
// compared with the CPU like any MUL_MAT.
struct test_mul_mat_kq_route : public test_case {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t nb;      // activation batches (src1 ne[2]), a broadcast over them
    const bool prec_f32;   // ggml_mul_mat_set_prec(GGML_PREC_F32)
    const bool b_view;     // activations as a row-strided (non-contiguous) view
    const bool fused;      // the fused kernel takes the op
    const bool fused_sm120; // the same on sm_120 (it differs for Q6_K below 2048 tokens, which only GB10 fuses)

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return VARS_TO_STR7(type_a, m, n, k, nb, prec_f32, b_view) + std::string(",route=") + (fused ? "kqf16" : "mmq") +
            (fused_sm120 != fused ? std::string(",sm120=") + (fused_sm120 ? "kqf16" : "mmq") : std::string());
    }

    double max_nmse_err() override { return 5e-4; }

    const char * cuda_kq_route() override { return fused ? "kqf16" : "mmq"; }
    const char * cuda_kq_route(ggml_backend_t backend) override {
        return (cuda_kq_route_counter(backend, "sm120") == 1 ? fused_sm120 : fused) ? "kqf16" : "mmq";
    }

    test_mul_mat_kq_route(ggml_type type_a, int64_t m, int64_t n, int64_t k, int64_t nb, bool prec_f32, bool b_view,
                          bool fused)
        : type_a(type_a), m(m), n(n), k(k), nb(nb), prec_f32(prec_f32), b_view(b_view), fused(fused), fused_sm120(fused) {}

    test_mul_mat_kq_route(ggml_type type_a, int64_t m, int64_t n, int64_t k, bool fused, bool fused_sm120)
        : type_a(type_a), m(m), n(n), k(k), nb(1), prec_f32(false), b_view(false), fused(fused), fused_sm120(fused_sm120) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_set_name(a, "a");
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, b_view ? k + 64 : k, n, nb);
        ggml_set_name(b, "b");
        if (b_view) {
            b = ggml_view_3d(ctx, b, k, n, nb, b->nb[1], b->nb[2], 0);
            ggml_set_name(b, "b_view");
        }
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        if (prec_f32) {
            ggml_mul_mat_set_prec(out, GGML_PREC_F32);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// MUL_MAT(a, b) - MUL_MAT(view(a), b) for a K-quant or Q8_0 weight a and general f32 activations b. On Metal the
// GGML_METAL_Q4K_TENSOR / GGML_METAL_Q8_0_TENSOR GEMM never takes a view of the weight, so with the flag set this
// compares it with kernel_mul_mm on every output; the two are specified to be bitwise equal (same decoded halves,
// activations truncated to half as kernel_mul_mm's tensor op does, same op and K order), so the result must be
// exactly zero. b mixes rows the Metal path must hand to its f32 fallback with rows of very different scales; every
// value stays finite in half, so the case also holds where kernel_mul_mm stages b as half (devices without the
// tensor API). post_compute_check adds rows of |x| >= 2^40 on Metal, compared bit for bit between the two paths.
// Other backends have no such guarantee between their weight paths and are not checked by this case.
struct test_mul_mat_kq_paths : public test_case {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return VARS_TO_STR4(type_a, m, n, k) + ",out=path-view";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return 0.0; }

    static bool is_metal(ggml_backend_t backend) {
        return strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend))), "MTL") == 0;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        return is_metal(backend) ? 0.0 : INFINITY;
    }

    // MUL_MAT(a, b) and MUL_MAT(view(a), b) on rows the Metal path must refuse for their magnitude, compared bit for
    // bit (NaN and Inf included: kernel_mul_mm's own results are not finite on them, so they stay out of the CPU
    // comparison). huge: |x| ~ 2^114 next to weights ~ 3e4 (the products overflow f32); far: 2^70 next to values of
    // ~2^-100 that a 2^-55 scale would flush to zero, with the 2^70 column weighted 0. Tokens 128.. are ordinary rows.
    // sub (ops under 64 tokens, which must take the exact conversion): this case's n tokens, each 60000 in the column
    // weighted 0 next to values of ~2^-16, which a half holds only as rounded subnormals; the default conversion
    // would keep the half operand and change every output.
    enum rows_kind { ROWS_HUGE, ROWS_FAR, ROWS_SUB };

    bool large_rows_bitwise(ggml_backend_t backend, rows_kind kind) {
        const bool huge = kind == ROWS_HUGE;
        const int64_t nt = kind == ROWS_SUB ? n : 256;
        std::mt19937 rng(huge ? 5 : kind == ROWS_FAR ? 6 : 7);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        auto pow2 = [&](int e) { const float v = std::ldexp(1.0f + 0.5f*(u(rng) + 1.0f)*0.999f, e); return rng() & 1 ? -v : v; };

        std::vector<float> wf(k*m), x(k*nt);
        for (int64_t r = 0; r < m; r++) {
            for (int64_t i = 0; i < k; i++) {
                wf[r*k + i] = huge ? 3e4f*u(rng) : i == 0 ? 0.0f : 0.5f*(u(rng) + 1.0f);
            }
        }
        for (int64_t t = 0; t < nt; t++) {
            for (int64_t i = 0; i < k; i++) {
                x[t*k + i] = kind == ROWS_SUB ? (i == 0 ? 60000.0f : pow2(-16)) :
                             t >= 128 ? u(rng) : huge ? pow2(114) : i == 0 ? std::ldexp(1.0f, 70) : pow2(-100);
            }
        }

        ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * a  = ggml_new_tensor_2d(c, type_a, k, m);
        ggml_tensor * av = ggml_view_2d(c, a, k, m, a->nb[1], 0);
        ggml_tensor * b  = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, nt);
        ggml_tensor * y1 = ggml_mul_mat(c, a, b);
        ggml_tensor * y2 = ggml_mul_mat(c, av, b);
        ggml_cgraph * g  = ggml_new_graph(c);
        ggml_build_forward_expand(g, y1);
        ggml_build_forward_expand(g, y2);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, backend);

        std::vector<uint8_t> q(ggml_row_size(type_a, k)*m);
        ggml_quantize_chunk(type_a, wf.data(), q.data(), 0, m, k, nullptr);
        ggml_backend_tensor_set(a, q.data(), 0, q.size());
        ggml_backend_tensor_set(b, x.data(), 0, x.size()*sizeof(float));

        bool ok = ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS;
        std::vector<float> o1(m*nt), o2(m*nt);
        ggml_backend_tensor_get(y1, o1.data(), 0, o1.size()*sizeof(float));
        ggml_backend_tensor_get(y2, o2.data(), 0, o2.size()*sizeof(float));
        size_t n_diff = 0;
        for (size_t i = 0; i < o1.size(); i++) {
            if (memcmp(&o1[i], &o2[i], sizeof(float)) != 0) {
                if (n_diff == 0) {
                    printf("[%s rows: token %d row %d: %g vs kernel_mul_mm %g] ", huge ? "2^114" : kind == ROWS_FAR ? "2^70" : "subnormal-half", (int) (i/m), (int) (i%m), (double) o1[i], (double) o2[i]);
                }
                n_diff++;
            }
        }
        if (n_diff > 0) {
            printf("[%zu/%zu outputs differ in bits] ", n_diff, o1.size());
        }
        ggml_backend_buffer_free(buf);
        ggml_free(c);
        return ok && n_diff == 0;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx);
        GGML_UNUSED(ctx_weights);
        if (!is_metal(backend)) {
            return true;
        }
        const bool ok_huge = large_rows_bitwise(backend, ROWS_HUGE);
        const bool ok_far  = large_rows_bitwise(backend, ROWS_FAR);
        const bool ok_sub  = n >= 64 || large_rows_bitwise(backend, ROWS_SUB);
        return ok_huge && ok_far && ok_sub;
    }

    // max |a - b|: any nonzero output fails on Metal. An op under 64 tokens (this->n, not err's element count) always
    // takes the exact conversion and gets no tolerance. From 64 tokens, unless GGML_METAL_Q4KT_EXACT=1, tokens < 64 (whose small
    // values the half operand rounds to f16 subnormals, each by at most 2^-25 next to a row maximum in [2^15, 2^16))
    // run the half operand; there the two paths may differ by the f32 accumulators' rounding, at most one ulp of
    // 2^18 (|output| < 2^18) per 32-wide K step, k*2^-10 in all, and only the excess over that counts.
    double err(const float * a, const float * b, size_t n) override {
        static const bool exact = getenv("GGML_METAL_Q4KT_EXACT") != nullptr && atoi(getenv("GGML_METAL_Q4KT_EXACT")) != 0;
        const double tol_soft = exact || this->n < 64 ? 0.0 : std::ldexp((double) k, -10);
        double e = 0.0;
        for (size_t i = 0; i < n; i++) {
            const double d = std::fabs(a[i] - b[i]);
            e = std::max(e, (int64_t) i/m < 64 ? (d > tol_soft || std::isnan(d) ? d : 0.0) : d);
        }
        return e;
    }

    // the fewest tokens the tensor GEMM takes, as the backend reads GGML_METAL_Q4KT_MIN_NE11 (decimal 9..64, else 17);
    // below it the op must stay on kernel_mul_mm
    static int64_t metal_min_tokens() {
        const char * e = getenv("GGML_METAL_Q4KT_MIN_NE11");
        if (e == nullptr || e[0] == '\0') {
            return 17;
        }
        char * end = nullptr;
        const long v = strtol(e, &end, 10);
        return *end != '\0' || v < 9 || v > 64 ? 17 : v;
    }

    std::pair<ggml_type, bool> metal_tensor_gemm() override { return { type_a, n >= metal_min_tokens() }; }

    test_mul_mat_kq_paths(ggml_type type_a, int64_t m, int64_t n, int64_t k) : type_a(type_a), m(m), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_set_name(a, "a");
        ggml_tensor * a_view = ggml_view_2d(ctx, a, k, m, a->nb[1], 0);
        ggml_set_name(a_view, "a_view");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(b, "b");
        ggml_tensor * out = ggml_sub(ctx, ggml_mul_mat(ctx, a, b), ggml_mul_mat(ctx, a_view, b));
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                std::vector<float> v(ggml_nelements(t));
                std::mt19937 rng(1234);
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (auto & x : v) {
                    x = u(rng);
                }
                // tokens < 64: the half maximum next to f16-subnormal and smaller values (a 2^-30 row window cannot
                // hold them: with GGML_METAL_Q4KT_EXACT=1 the Metal path falls back to the f32 operand for their
                // tile, by default it rounds them to f16 subnormals, see err); the other tokens: rows of
                // very different scales, all-zero rows and values far below the row maximum that still fit
                const float special[] = { 60000.0f, -65504.0f, 65519.0f, 1e-6f, -3e-7f, 1e-9f, -0.0f, 6.1e-5f };
                for (int64_t t = 0; t < n; t++) {
                    float * row = v.data() + t*k;
                    if (t < 64) {
                        for (int64_t i = t % 13; i < k; i += 97) {
                            row[i] = special[(i/97) % (sizeof(special)/sizeof(special[0]))];
                        }
                        continue;
                    }
                    const float scale = t % 5 == 1 ? 1e3f : t % 5 == 2 ? 1e-5f : t % 5 == 3 ? 3e-20f : 1.0f;
                    for (int64_t i = 0; i < k; i++) {
                        row[i] = t % 7 == 4 ? 0.0f : row[i]*scale;
                    }
                    row[t % k] *= 1e-7f;
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_mul_mat : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;  // dims 3 and 4
    const std::array<int64_t, 2> nr;  // repeat in dims 3 and 4
    const std::array<int64_t, 4> per; // permutation of dimensions
    const int64_t k_v; // size of k in memory, resulting in a non-contiguous view for k_v > k, no view for k_v == 0
    const uint32_t o; // number of outputs

    std::string vars() override {
        return VARS_TO_STR10(type_a, type_b, m, n, k, bs, nr, per, k_v, o);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) && backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        return max_nmse_err();
    }

    int64_t grad_nmax() override {
        return 20000;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs[0] * nr[0] * bs[1] * nr[1];
    }

    test_mul_mat(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            std::array<int64_t, 4> per = {0, 1, 2, 3},
            int64_t k_v = 0, uint32_t o = 1)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), per(per), k_v(k_v), o(o) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * a;
        ggml_tensor * b;

        const int npermuted = (per[0] != 0) + (per[1] != 1) + (per[2] != 2) + (per[3] != 3);
        if (npermuted > 0) {
            GGML_ASSERT(npermuted == 2);
            GGML_ASSERT(k_v == 0); // not handled
            GGML_ASSERT(!ggml_is_quantized(type_a) || per[0] == 0);
            GGML_ASSERT(!ggml_is_quantized(type_b) || per[0] == 0);

            // Create tensors with the permuted dimensions, then permute them back to the dimensions given by m,n,k.
            const int64_t ne_a[4] = {k, m, bs[0],       bs[1]};
            const int64_t ne_b[4] = {k, n, bs[0]*nr[0], bs[1]*nr[1]};

            a = ggml_new_tensor_4d(ctx, type_a, ne_a[per[0]], ne_a[per[1]], ne_a[per[2]], ne_a[per[3]]);
            b = ggml_new_tensor_4d(ctx, type_b, ne_b[per[0]], ne_b[per[1]], ne_b[per[2]], ne_b[per[3]]);
            if (!ggml_is_quantized(type_a)) {
                if (bs[1] == 1 && nr[1] == 1) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");

            a = ggml_permute(ctx, a, per[0], per[1], per[2], per[3]);
            b = ggml_permute(ctx, b, per[0], per[1], per[2], per[3]);
            ggml_set_name(a, "a_permuted");
            ggml_set_name(b, "b_permuted");
        } else {
            const int64_t k_physical = k_v == 0 ? k : k_v;
            a = ggml_new_tensor_4d(ctx, type_a, k_physical, m, bs[0],       bs[1]);
            b = ggml_new_tensor_4d(ctx, type_b, k_physical, n, bs[0]*nr[0], bs[1]*nr[1]);

            if (!ggml_is_quantized(type_a)) {
                if (bs[1] == 1 && nr[1] == 1) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }

            if (k_v != 0) {
                GGML_ASSERT(k_v > k);
                a = ggml_view_4d(ctx, a, k, m, bs[0],       bs[1],       a->nb[1], a->nb[2], a->nb[3], 0);
                b = ggml_view_4d(ctx, b, k, n, bs[0]*nr[0], bs[1]*nr[1], b->nb[1], b->nb[2], b->nb[3], 0);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * out2 = ggml_mul_mat(ctx, a, b);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        return out;
    }

    bool run_whole_graph() override { return o > 1; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// GGML_HINT_SRC0_IS_HADAMARD
struct test_mul_mat_hadamard : public test_mul_mat {
    test_mul_mat_hadamard(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr) {
            GGML_ASSERT(type_a == GGML_TYPE_F32);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx);
        // Find the mul_mat op in the graph and set the hint
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_hint(t, GGML_HINT_SRC0_IS_HADAMARD);
            }
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                const int64_t n_cols = t->ne[0];
                const int64_t n_rows = ggml_nrows(t);
                std::vector<float> data(n_cols * n_rows);
                float scale = 1.0f / sqrtf((float)n_cols);
                for (int64_t r = 0; r < n_rows; r++) {
                    float * row_data = data.data() + r * n_cols;
                    for (int64_t i = 0; i < n_cols; i++) {
                        int pop = 0;
                        int64_t val = r & i;
                        while (val) {
                            pop += (val & 1);
                            val >>= 1;
                        }
                        row_data[i] = (pop % 2 == 0) ? scale : -scale;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) {
                init_tensor_uniform(t);
            }
        }
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_HADAMARD";
    }
};

static void init_mul_mat_id_ids(ggml_context * ctx, int n_mats, bool skip = false) {
    std::random_device rd;
    std::default_random_engine rng(rd());
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->type != GGML_TYPE_I32 || ggml_is_view_op(t->op)) {
            continue;
        }
        for (int64_t r = 0; r < ggml_nrows(t); r++) {
            std::vector<int32_t> data(t->ne[0]);
            const int offset = std::max(0, (int) t->ne[0] - n_mats);
            for (int i = 0; i < offset; i++) {
                data[i] = 0;
            }
            for (int i = offset; i < t->ne[0]; i++) {
                data[i] = i - offset;
            }
            std::shuffle(data.begin() + offset, data.end(), rng);
            if (skip) {
                data[(r + 1) % data.size()] = -1;
            }
            ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
        }
    }
}

static void init_mul_mat_id_tensors(ggml_context * ctx, int n_mats, bool skip = false) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->type != GGML_TYPE_I32) {
            init_tensor_uniform(t);
        }
    }
    init_mul_mat_id_ids(ctx, n_mats, skip);
}

// GGML_OP_MUL_MAT — shared activation quantization hazards (CUDA MMQ).
//
// The CUDA backend may quantize a contiguous f32 MUL_MAT input to q8_1 once and
// reuse the bytes for every later MUL_MAT on the same input tensor within a
// single graph evaluation (see ggml_cuda_mul_mat_q_impl in mmq.cu). Two failure
// modes need regression coverage:
//   1. an in-graph write into the input's byte range between two MUL_MATs
//      (a later consumer would read STALE pre-overwrite q8_1 bytes),
//   2. same-input consumers with different quantized weight types (the q8_1
//      layout is a pure function of the weight type; bytes must never be
//      reused across types).
// Both graphs must match the CPU reference: serving stale or wrongly-laid-out
// q8_1 bytes makes the output depend on the wrong INPUT, an O(1) relative
// error — orders of magnitude above the 5e-4 NMSE tolerance used for
// quantized MUL_MAT, which only covers rounding of the correct bytes.
// run_whole_graph() is required: the per-node compare mode evaluates each node
// in its own graph, which fences cross-node reuse by design.

// shared input + in-place write (CPY into a VIEW of the input) between two MUL_MATs
struct test_mul_mat_shared_input_inplace : public test_case {
    const ggml_type type_w; // weight type of both consumers
    const int64_t n;        // output columns per weight
    const int64_t k;        // reduction dim
    const int64_t t;        // input rows (src1 rows)

    std::string vars() override {
        return VARS_TO_STR4(type_w, n, k, t);
    }

    double max_nmse_err() override {
        // same tolerance as test_mul_mat with quantized weights: covers backend
        // rounding of the CORRECT bytes only. Stale q8_1 bytes come from a
        // different input (NMSE ~ O(1)), so any reuse bug fails by a wide margin.
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * t; // two MUL_MATs
    }

    test_mul_mat_shared_input_inplace(ggml_type type_w = GGML_TYPE_Q8_0,
            int64_t n = 1024, int64_t k = 5120, int64_t t = 512)
        : type_w(type_w), n(n), k(k), t(t) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // x: publishable f32 MUL_MAT input (fresh contiguous tensor, written once)
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x); // publisher: quantizes x
        ggml_set_name(y1, "y1");
        // in-graph write INTO x's byte range, between the two MUL_MATs: z is copied
        // into a strided VIEW covering the first n columns of every row of x, so
        // the view's bytes overlap [x->data, +ggml_nbytes(x)) and the copy must
        // invalidate any shared quantization of x.
        ggml_tensor * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, t);
        ggml_set_name(z, "z");
        ggml_tensor * v = ggml_view_2d(ctx, x, n, t, x->nb[1], 0);
        ggml_set_name(v, "v");
        ggml_tensor * c = ggml_cpy(ctx, z, v);
        ggml_set_name(c, "c");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x); // must NOT reuse stale q8_1
        ggml_set_name(y2, "y2");
        // y1 (n x t), c (n x t) and y2 (n x t) combine into one output so the CPY
        // stays between the two MUL_MATs in cgraph order (post-order DFS visits
        // src[0] before src[1]). The intervening CPY also breaks any MUL_MAT-pair
        // fusion, forcing y2 through the cross-node shared-quant path.
        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, y1, c), y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// shared input reused across graph evaluations: both consumers share the weight type, so the
// shared-quantization entry left by one evaluation matches the first consumer of the next one.
// graph_replay_reps re-randomizes x between evaluations (and the CUDA backend captures and replays
// a graph), so an entry that survives an evaluation boundary produces stale outputs.
struct test_mul_mat_shared_input_replay : public test_case {
    const ggml_type type_w;
    const int64_t n;
    const int64_t k;
    const int64_t t;

    std::string vars() override {
        return VARS_TO_STR4(type_w, n, k, t);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * t;
    }

    test_mul_mat_shared_input_replay(ggml_type type_w = GGML_TYPE_Q8_0, int64_t n = 1024, int64_t k = 5120, int64_t t = 512)
        : type_w(type_w), n(n), k(k), t(t) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x);
        ggml_set_name(y2, "y2");
        ggml_tensor * out = ggml_add(ctx, y1, y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// CUDA few-row MMQ (ggml-cuda/mmq-few.cu): an int8 tensor-core kernel for MUL_MAT with 2 to 32 src1 columns, routed
// per device, weight type, row length and column count; GGML_CUDA_MMQ_FEW=0 turns it off, =all takes every mat-mul
// the kernel supports.

// 1 when the backend routes such a MUL_MAT to the kernel, 0 when not, -1 off CUDA.
static int64_t cuda_mmq_few_routed(ggml_backend_t backend, ggml_type type, int64_t k, int64_t m, int64_t n) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using routed_t = int64_t (*)(ggml_backend_t, int, int64_t, int64_t, int64_t);
    auto fn = (routed_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_routed");
    return fn ? fn(backend, (int) type, k, m, n) : -1;
}

// Overrides the kernel's mode on the CUDA backend (0 off, -1 back to the environment); returns the previous override.
static int cuda_mmq_few_set_mode(ggml_backend_t backend, int mode) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using set_mode_t = int (*)(int);
    auto fn = reg ? (set_mode_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_set_mode") : nullptr;
    return fn ? fn(mode) : -1;
}

// The kernel's shape contract: 1 to 32 columns, rows of whole 256-value units, and a whole number of ring stages per row
// (2 units per stage, 1 for Q6_K, three or four column groups and the 32-row tiles of two column groups on tall matrices).
static bool cuda_mmq_few_shape_supported(ggml_backend_t backend, ggml_type type, int64_t m, int64_t n, int64_t k) {
    const bool tall_type = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
        type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS;
    if (!tall_type && type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (n < 1 || n > 32 || k % 256 != 0) {
        return false;
    }
    const int64_t ncg  = (n + 7) / 8;
    const int64_t nsm  = cuda_kq_route_counter(backend, "nsm");
    const bool    tall = tall_type && ncg == 2 && m >= nsm * 32;
    const int64_t units_per_stage = type == GGML_TYPE_Q6_K || ncg > 2 || tall ? 1 : 2;
    return (k / 256) % units_per_stage == 0;
}

// One MUL_MAT with n src1 columns. The kernel must run exactly when the backend routes the shape to it and the shape is
// inside its contract (launch counter), and never otherwise. post_compute_check repeats the product with the kernel
// off: a mat-mul the kernel did not take must not change by a bit, and with `signs` (src1 of +1 and -1 in equal parts,
// which every activation quantizer represents exactly) a mat-mul it took must agree with MMVQ / MMQ to the rounding of
// the src1 scales, which a wrong row, scale or min in the kernel does not.
struct test_mul_mat_few : public test_case {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;
    const std::array<int64_t, 2> nr;
    const bool weights; // src0 in a weights buffer (the Q8_0 SoA layout on sm_120 and GB10)
    const bool signs;
    int64_t expected = 0;
    bool on_cuda = false;

    std::string vars() override {
        return "mmq_few," + VARS_TO_STR8(type_a, m, n, k, bs, nr, weights, signs);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs[0] * nr[0] * bs[1] * nr[1];
    }

    test_mul_mat_few(ggml_type type_a, int64_t m, int64_t n, int64_t k, bool weights = false, bool signs = false,
            std::array<int64_t, 2> bs = {1, 1}, std::array<int64_t, 2> nr = {1, 1})
        : type_a(type_a), m(m), n(n), k(k), bs(bs), nr(nr), weights(weights), signs(signs) {}

    bool use_weight_context() override { return weights; }

    const char * unsupported_reason(ggml_backend_t backend) override {
        const int64_t routed = cuda_mmq_few_routed(backend, type_a, k, m, n);
        on_cuda  = routed >= 0;
        expected = routed == 1 && cuda_mmq_few_shape_supported(backend, type_a, m, n, k) ? 1 : 0;
        return nullptr;
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "mmq_few", expected }; }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (signs && strcmp(t->name, "b") == 0) {
                std::vector<float> v(ggml_nelements(t));
                std::default_random_engine gen(4321);
                std::uniform_int_distribution<int> pick(0, 1);
                for (float & x : v) {
                    x = pick(gen) == 0 ? -1.0f : 1.0f;
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override { return build_graph(ctx, ctx); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_4d(weights ? ctx_weights : ctx, type_a, k, m, bs[0], bs[1]);
        ggml_set_name(a, "a");
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, n, bs[0]*nr[0], bs[1]*nr[1]);
        ggml_set_name(b, "b");
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        if (!on_cuda) {
            return true;
        }
        ggml_tensor * out = ggml_get_tensor(ctx, "out");
        std::vector<float> on(ggml_nelements(out));
        ggml_backend_tensor_get(out, on.data(), 0, ggml_nbytes(out));

        const int prev = cuda_mmq_few_set_mode(backend, 0);
        const ggml_status status = ggml_backend_graph_compute(backend, gf);
        cuda_mmq_few_set_mode(backend, prev);
        if (status != GGML_STATUS_SUCCESS) {
            printf("[few-row MMQ off: compute failed] ");
            return false;
        }
        std::vector<float> off(on.size());
        ggml_backend_tensor_get(out, off.data(), 0, ggml_nbytes(out));

        if (expected == 0) {
            if (memcmp(on.data(), off.data(), on.size() * sizeof(float)) != 0) {
                printf("[a mat-mul few-row MMQ does not take differs from the kernel-off path] ");
                return false;
            }
            return true;
        }
        if (!signs) {
            return true;
        }
        double max_abs = 0.0;
        double max_diff = 0.0;
        for (size_t i = 0; i < on.size(); ++i) {
            max_abs  = std::max(max_abs, fabs((double) off[i]));
            max_diff = std::max(max_diff, fabs((double) on[i] - (double) off[i]));
        }
        // The paths keep the src1 scales in different precision: fp16 in MMVQ, fp32 in MMQ and in this kernel; for the
        // K-quants with mins both tensor-core kernels keep fp16 scales and block sums, which they round differently.
        const double tol = type_a == GGML_TYPE_Q4_K || type_a == GGML_TYPE_Q5_K ? 1e-3 : 2e-4;
        if (!(max_diff <= tol * max_abs)) {
            printf("[few-row MMQ differs from the kernel-off path by %g of %g] ", max_diff, max_abs);
            return false;
        }
        return true;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// The route table for an explicit mode (0 off, 1 the device's measured routes, 2 all, 3 upstream's ranges) and compute
// capability, read without the environment or any device; -1 off CUDA.
static int64_t cuda_mmq_few_route_table(ggml_backend_t backend, int mode, int cc, ggml_type type, int64_t k, int64_t m, int64_t n) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using table_t = int64_t (*)(int, int, int, int64_t, int64_t, int64_t);
    auto fn = reg ? (table_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_route_table") : nullptr;
    return fn ? fn(mode, cc, (int) type, k, m, n) : -1;
}

// 1 when the kernel supports the MUL_MAT node on the backend's device, 0 when it declines it, -1 off CUDA.
static int64_t cuda_mmq_few_supported(ggml_backend_t backend, const ggml_tensor * mul_mat) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using supported_t = int64_t (*)(ggml_backend_t, const ggml_tensor *);
    auto fn = reg ? (supported_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_supported") : nullptr;
    return fn ? fn(backend, mul_mat) : -1;
}

// The route table, written out: which mat-muls each device class sends to the kernel by default and under
// GGML_CUDA_MMQ_FEW=upstream. A table edit has to change this list too. Only DGX Spark (compute capability 1210) has
// default routes; every other compute capability routes nothing, so its mat-muls keep MMVQ and MMQ. The case also checks
// that a quantized MUL_MAT with an F16 src1 never reaches the kernel: the backend does not take the op and the kernel's
// own check declines it.
struct test_mul_mat_few_routes : public test_case {
    std::string vars() override { return "mmq_few_routes"; }

    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_mmq_few_route_table(backend, 1, 1210, GGML_TYPE_Q4_K, 5120, 5120, 4) < 0 ? "few-row MMQ: needs a CUDA build with the kernel" : nullptr;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
        ggml_set_name(a, "a");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
        ggml_set_name(b, "b");
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx);
        GGML_UNUSED(ctx_weights);
        enum { OFF = 0, ROUTES = 1, ALL = 2, UPSTREAM = 3 };
        static const int gb10 = 1210;
        static const ggml_type kernel_types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                                                  GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS };
        bool ok = true;
        const auto expect = [&](int mode, int cc, ggml_type type, int64_t k, int64_t m, int64_t n, int64_t want) {
            const int64_t got = cuda_mmq_few_route_table(backend, mode, cc, type, k, m, n);
            if (got != want) {
                printf("[few-row MMQ route mode=%d cc=%d %s k=%lld m=%lld n=%lld: %lld, expected %lld] ", mode, cc,
                       ggml_type_name(type), (long long) k, (long long) m, (long long) n, (long long) got, (long long) want);
                ok = false;
            }
        };

        // DGX Spark, default
        struct cell { ggml_type type; int64_t k, m, n, want; };
        static const cell gb10_cells[] = {
            { GGML_TYPE_Q6_K, 17408, 5120,  8, 0 }, { GGML_TYPE_Q6_K, 17408, 5120,  9, 1 },
            { GGML_TYPE_Q6_K, 17408, 5120, 32, 1 }, { GGML_TYPE_Q6_K, 17408, 5120, 33, 0 },
            { GGML_TYPE_Q6_K,  8192, 5120,  8, 0 }, { GGML_TYPE_Q6_K,  7936, 5120,  2, 1 },
            { GGML_TYPE_Q6_K,  5120, 5120, 32, 1 }, { GGML_TYPE_Q6_K,  5120, 5120,  1, 0 },
            { GGML_TYPE_Q8_0, 17408, 5120,  2, 1 }, { GGML_TYPE_Q8_0, 17408, 5120, 16, 1 },
            { GGML_TYPE_Q8_0, 17408, 5120, 17, 0 }, { GGML_TYPE_Q8_0,  8192, 5120, 17, 0 },
            { GGML_TYPE_Q8_0,  7936, 5120, 17, 1 }, { GGML_TYPE_Q8_0,  5120, 5120, 32, 1 },
            { GGML_TYPE_Q8_0,  5120, 5120, 33, 0 }, { GGML_TYPE_Q8_0,  5120, 5120,  1, 0 },
            { GGML_TYPE_Q4_K, 17408, 5120,  2, 1 }, { GGML_TYPE_Q4_K, 17408, 5120,  8, 1 },
            { GGML_TYPE_Q4_K, 17408, 5120,  9, 1 }, { GGML_TYPE_Q4_K, 17408, 5120, 24, 1 },
            { GGML_TYPE_Q4_K, 17408, 5120, 25, 0 }, { GGML_TYPE_Q4_K,  7936, 5120, 32, 1 },
            { GGML_TYPE_Q4_K,  8192, 5120, 32, 0 }, { GGML_TYPE_Q4_K,  5120, 5120,  2, 1 },
            { GGML_TYPE_Q4_K,  5120, 5120,  1, 0 }, { GGML_TYPE_Q4_K,  5120, 5120, 33, 0 },
            { GGML_TYPE_Q4_K,  5120,  255,  4, 0 }, { GGML_TYPE_Q4_K,  5120,  256,  4, 1 },
            { GGML_TYPE_Q8_0,  5120,  255,  4, 0 }, { GGML_TYPE_Q8_0,  5120,  256,  4, 1 },
            { GGML_TYPE_Q6_K,  5120,  255,  4, 0 }, { GGML_TYPE_Q6_K,  5120,  256,  4, 1 },
            { GGML_TYPE_Q4_K,  1792, 5120,  4, 0 }, { GGML_TYPE_Q4_K,  2048, 5120,  4, 1 },
            { GGML_TYPE_Q8_0,  1792, 5120,  4, 0 }, { GGML_TYPE_Q8_0,  2048, 5120,  4, 1 },
            { GGML_TYPE_Q6_K,  1792, 5120,  4, 0 }, { GGML_TYPE_Q6_K,  2048, 5120,  4, 1 },
        };
        for (const cell & c : gb10_cells) {
            expect(ROUTES, gb10, c.type, c.k, c.m, c.n, c.want);
        }
        for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
            for (int64_t n = 1; n <= 33; ++n) {
                expect(ROUTES, gb10, type, 5120, 5120, n, 0);
            }
        }

        // every other compute capability, default: nothing is routed
        for (int cc : { 610, 700, 750, 800, 860, 870, 890, 900, 1000, 1030, 1200, 1300 }) {
            for (ggml_type type : kernel_types) {
                for (int64_t k : { 2048, 5120, 17408 }) {
                    for (int64_t m : { 256, 5120 }) {
                        for (int64_t n = 1; n <= 33; ++n) {
                            expect(ROUTES, cc, type, k, m, n, 0);
                        }
                    }
                }
            }
        }

        // upstream's ranges, the same on every compute capability
        struct range { ggml_type type; int64_t n_min; };
        static const range upstream_ranges[] = {
            { GGML_TYPE_Q3_K, 3 }, { GGML_TYPE_Q5_K, 3 }, { GGML_TYPE_Q4_K, 4 }, { GGML_TYPE_IQ4_NL, 4 },
            { GGML_TYPE_Q6_K, 4 }, { GGML_TYPE_Q8_0, 5 }, { GGML_TYPE_IQ3_S, 5 }, { GGML_TYPE_IQ4_XS, 6 },
        };
        for (int cc : { 800, 890, 1200, gb10 }) {
            for (const range & r : upstream_ranges) {
                for (int64_t n = 1; n <= 33; ++n) {
                    const int64_t want = n >= r.n_min && n <= 24;
                    expect(UPSTREAM, cc, r.type, 5120, 5120, n, want);
                    expect(UPSTREAM, cc, r.type, 17408, 1, n, want);
                    expect(UPSTREAM, cc, r.type, 1792, 5120, n, 0);
                }
            }
            expect(UPSTREAM, cc, GGML_TYPE_Q4_0, 5120, 5120, 8, 0);
        }

        // off and all
        for (int cc : { 890, 1200, gb10 }) {
            for (ggml_type type : kernel_types) {
                for (int64_t n : { 1, 2, 8, 24, 32 }) {
                    expect(OFF, cc, type, 5120, 5120, n, 0);
                    expect(ALL, cc, type, 5120, 5120, n, n >= 2);
                }
            }
        }

        // GGML_CUDA_MMQ_FEW values: exact tokens only, anything else is not a mode (the backend warns and keeps the default)
        {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            using parse_t = int (*)(const char *);
            auto parse = reg ? (parse_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_parse_mode") : nullptr;
            struct value { const char * text; int want; };
            static const value values[] = {
                { nullptr, ROUTES }, { "", ROUTES }, { "0", OFF }, { "off", OFF }, { "OFF", OFF }, { "false", OFF },
                { "False", OFF }, { "all", ALL }, { "ALL", ALL }, { "upstream", UPSTREAM }, { "0 ", -1 }, { " 0", -1 },
                { "no", -1 }, { "disable", -1 }, { "none", -1 }, { "1", -1 }, { "on", -1 }, { "all ", -1 }, { "00", -1 },
            };
            for (const value & v : values) {
                const int got = parse ? parse(v.text) : -2;
                if (got != v.want) {
                    printf("[GGML_CUDA_MMQ_FEW='%s' parses as %d, expected %d] ", v.text ? v.text : "(unset)", got, v.want);
                    ok = false;
                }
            }
        }

        // the backend's own device follows the table of its class: off DGX Spark nothing is routed by default
        const int prev = cuda_mmq_few_set_mode(backend, ROUTES);
        const bool is_gb10 = cuda_kq_route_counter(backend, "gb10") == 1;
        for (ggml_type type : kernel_types) {
            for (int64_t k : { 2048, 5120, 17408 }) {
                for (int64_t n = 1; n <= 33; ++n) {
                    const int64_t got = cuda_mmq_few_routed(backend, type, k, 5120, n);
                    if (!is_gb10 && got != 0) {
                        printf("[few-row MMQ routes %s k=%lld n=%lld by default off DGX Spark] ", ggml_type_name(type), (long long) k, (long long) n);
                        ok = false;
                    }
                    if (is_gb10 && got == 1 && cuda_mmq_few_route_table(backend, ROUTES, gb10, type, k, 5120, n) != 1) {
                        printf("[few-row MMQ routes %s k=%lld n=%lld outside the DGX Spark table] ", ggml_type_name(type), (long long) k, (long long) n);
                        ok = false;
                    }
                }
            }
        }
        cuda_mmq_few_set_mode(backend, prev);

        // a quantized weight with an F16 src1: the backend does not take the op and the kernel declines it, while it
        // supports the same mat-mul with an F32 src1 wherever the device has the kernel
        ggml_init_params params = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context_ptr tmp(ggml_init(params));
        ggml_tensor * w   = ggml_new_tensor_2d(tmp.get(), GGML_TYPE_Q4_K, 2048, 256);
        ggml_tensor * x32 = ggml_new_tensor_2d(tmp.get(), GGML_TYPE_F32, 2048, 4);
        ggml_tensor * x16 = ggml_new_tensor_2d(tmp.get(), GGML_TYPE_F16, 2048, 4);
        ggml_tensor * y32 = ggml_mul_mat(tmp.get(), w, x32);
        ggml_tensor * y16 = ggml_mul_mat(tmp.get(), w, x16);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(tmp.get(), backend));
        if (!buf) {
            printf("[few-row MMQ: no buffer for the src1 type check] ");
            return false;
        }
        if (ggml_backend_supports_op(backend, y16)) {
            printf("[the backend takes a quantized MUL_MAT with an F16 src1] ");
            ok = false;
        }
        if (cuda_mmq_few_supported(backend, y16) != 0) {
            printf("[few-row MMQ supports an F16 src1] ");
            ok = false;
        }
        // with every supported mat-mul routed, the device query is 1 exactly when the device has the kernel
        const int prev_all = cuda_mmq_few_set_mode(backend, ALL);
        const int64_t device_has_kernel = cuda_mmq_few_routed(backend, GGML_TYPE_Q4_K, 2048, 256, 4);
        cuda_mmq_few_set_mode(backend, prev_all);
        if (cuda_mmq_few_supported(backend, y32) != device_has_kernel) {
            printf("[few-row MMQ does not support the F32 twin of the F16 case] ");
            ok = false;
        }
        return ok;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// A weight the kernel declines for its alignment: a view of a Q4_K weight that starts 8 bytes into its base (the kernel
// loads rows in 16-byte pieces). The case is routed to the kernel on DGX Spark and with GGML_CUDA_MMQ_FEW=all or
// upstream, and must keep MMVQ (4 columns) or MMQ (13) in every mode: no kernel launch, bitwise equal to the kernel-off
// path.
struct test_mul_mat_few_unaligned_view : public test_case {
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmq_few_unaligned_view," + VARS_TO_STR3(m, n, k);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k;
    }

    test_mul_mat_few_unaligned_view(int64_t m, int64_t n, int64_t k) : m(m), n(n), k(k) {}

    bool use_weight_context() override { return true; }

    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_mmq_few_route_table(backend, 1, 1210, GGML_TYPE_Q4_K, 5120, 5120, 4) < 0 ? "few-row MMQ: needs a CUDA build with the kernel" : nullptr;
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "mmq_few", 0 }; }

    void initialize_tensors(ggml_context * ctx) override {
        if (ggml_tensor * b = ggml_get_tensor(ctx, "b")) {
            init_tensor_uniform(b);
        }
        if (ggml_tensor * w_base = ggml_get_tensor(ctx, "w_base")) {
            std::vector<float> wf((size_t) m * k);
            std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
            std::default_random_engine gen(2718);
            for (float & v : wf) {
                v = distribution(gen);
            }
            std::vector<uint8_t> wq(ggml_nbytes(w_base), 0);
            ggml_quantize_chunk(GGML_TYPE_Q4_K, wf.data(), wq.data() + 8, 0, m, k, nullptr);
            ggml_backend_tensor_set(w_base, wq.data(), 0, wq.size());
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w_base = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, m + 1);
        ggml_set_name(w_base, "w_base");
        ggml_tensor * a = ggml_view_2d(ctx, w_base, k, m, w_base->nb[1], 8);
        ggml_set_name(a, "a");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(b, "b");
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        ggml_tensor * out = ggml_get_tensor(ctx, "out");
        if (cuda_mmq_few_supported(backend, out) != 0) {
            printf("[few-row MMQ supports a weight view that is not 16-byte aligned] ");
            return false;
        }
        std::vector<float> on(ggml_nelements(out));
        ggml_backend_tensor_get(out, on.data(), 0, ggml_nbytes(out));
        const int prev = cuda_mmq_few_set_mode(backend, 0);
        const ggml_status status = ggml_backend_graph_compute(backend, gf);
        cuda_mmq_few_set_mode(backend, prev);
        if (status != GGML_STATUS_SUCCESS) {
            printf("[few-row MMQ off: compute failed] ");
            return false;
        }
        std::vector<float> off(on.size());
        ggml_backend_tensor_get(out, off.data(), 0, ggml_nbytes(out));
        if (memcmp(on.data(), off.data(), on.size() * sizeof(float)) != 0) {
            printf("[a mat-mul few-row MMQ does not take differs from the kernel-off path] ");
            return false;
        }
        return true;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// Two few-row mat-muls of one input: when the kernel takes both and their weight types share a src1 layout (with or
// without block sums), the second reuses the first one's src1 image, and never otherwise (a Q4_K and a Q6_K reader
// each quantize). The stale-image and replay hazards are covered by the shared_input cases at few-row batch sizes.
struct test_mul_mat_few_shared : public test_case {
    const ggml_type type_w1;
    const ggml_type type_w2;
    const int64_t n;
    const int64_t k;
    const int64_t t;
    int64_t expected = 0;

    std::string vars() override {
        return "mmq_few_shared," + VARS_TO_STR5(type_w1, type_w2, n, k, t);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * t;
    }

    test_mul_mat_few_shared(ggml_type type_w1, ggml_type type_w2, int64_t n, int64_t k, int64_t t)
        : type_w1(type_w1), type_w2(type_w2), n(n), k(k), t(t) {}

    const char * unsupported_reason(ggml_backend_t backend) override {
        const auto takes = [&](ggml_type type) {
            return cuda_mmq_few_routed(backend, type, k, n, t) == 1 && cuda_mmq_few_shape_supported(backend, type, n, t, k);
        };
        const auto sums = [](ggml_type type) { return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K; };
        expected = takes(type_w1) && takes(type_w2) && sums(type_w1) == sums(type_w2) ? 1 : 0;
        return nullptr;
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "mmq_few_quant_hit", expected }; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w1, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w2, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * out = ggml_add(ctx, ggml_mul_mat(ctx, w1, x), ggml_mul_mat(ctx, w2, x));
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// Q8_0 SoA weight layout (CUDA: default on sm_120 and GB10, off with GGML_CUDA_Q8_0_SOA=0; ggml-cuda/soa.cuh).
//
// The CUDA backend repacks a contiguous Q8_0 weight in a USAGE_WEIGHTS buffer into a per-row
// SoA layout on the first MUL_MAT that reads it. Every case below names the SoA paths it
// must exercise (soa_paths): it fails when one of them did not run, and it is reported as
// not supported when the backend has no enabled SoA path, so it cannot pass vacuously.

// Fills w with the Q8_0 quantization of a fixed pseudo-random n x k matrix (seed picks it).
static std::vector<uint8_t> soa_test_q8_0_bytes(int64_t n, int64_t k, unsigned seed) {
    std::vector<float> wf((size_t) n * k);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::default_random_engine gen(seed);
    for (auto & v : wf) {
        v = distribution(gen);
    }
    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q8_0, k) * n);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, n, k, nullptr);
    return wq;
}

// Largest absolute difference: the bitwise cases compare an all-zero reference, whose
// NMSE would be 0/0.
static double soa_test_max_abs_diff(const float * a, const float * b, size_t n) {
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, fabs((double) a[i] - (double) b[i]));
    }
    return max_abs;
}

// SoA readers (MMVQ for t <= 8, MMQ otherwise) against the GGUF readers, bit for bit: the
// same product through w_plain (repacked) and through a row view of a byte-identical
// GGUF base (views are never repacked), subtracted. With `few` the GGUF weight is a plain compute-buffer tensor (never
// repacked either), which the few-row MMQ kernel takes where a view is left to MMVQ / MMQ: where the kernel is routed
// the case compares its SoA reader with its GGUF reader, elsewhere the MMVQ / MMQ readers as before.
struct test_mul_mat_q8_0_soa_bitwise : public test_case {
    const int64_t n; // output columns per weight
    const int64_t k; // reduction dim (must be a multiple of 256 for the repack)
    const int64_t t; // input rows (1..8 -> MMVQ, >=9 -> MMQ on sm_120)
    const bool few;

    std::string vars() override {
        return (few ? "mmq_few_soa," : "") + VARS_TO_STR3(n, k, t);
    }

    double max_nmse_err() override {
        return 0.0;
    }

    double err(const float * a, const float * b, size_t n) override {
        return soa_test_max_abs_diff(a, b, n);
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * t;
    }

    test_mul_mat_q8_0_soa_bitwise(int64_t n = 1024, int64_t k = 5120, int64_t t = 1, bool few = false)
        : n(n), k(k), t(t), few(few) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        if (few && cuda_mmq_few_routed(backend, GGML_TYPE_Q8_0, k, n, t) == 1 &&
                cuda_mmq_few_shape_supported(backend, GGML_TYPE_Q8_0, n, t, k)) {
            return { "repack", "mmq_few" };
        }
        return { "repack", t <= 8 ? "mmvq" : "mmq" };
    }

    void initialize_tensors(ggml_context * ctx) override {
        const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 1234);
        if (ggml_tensor * a = ggml_get_tensor(ctx, "a")) {
            init_tensor_uniform(a);
        }
        if (ggml_tensor * w_plain = ggml_get_tensor(ctx, "w_plain")) {
            ggml_backend_tensor_set(w_plain, wq.data(), 0, wq.size());
        }
        // the view skips the last 32 rows of w_base, which never enter the product
        if (ggml_tensor * w_base = ggml_get_tensor(ctx, "w_base")) {
            std::vector<uint8_t> wbq(ggml_nbytes(w_base), 0);
            memcpy(wbq.data(), wq.data(), wq.size());
            ggml_backend_tensor_set(w_base, wbq.data(), 0, wbq.size());
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");

        ggml_tensor * w_plain = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w_plain, "w_plain");

        ggml_tensor * w_base = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, few ? n : n + 32);
        ggml_set_name(w_base, "w_base");
        ggml_tensor * w_view = few ? w_base : ggml_view_2d(ctx, w_base, k, n, w_base->nb[1], 0);
        if (!few) {
            ggml_set_name(w_view, "w_view");
        }

        ggml_tensor * y1 = ggml_mul_mat(ctx, w_plain, a);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w_view, a);
        ggml_set_name(y2, "y2");

        ggml_tensor * out = ggml_sub(ctx, y1, y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// SoA GEMM (mmq-soa-gemm.cu) against the CPU reference. t at or above the device's minimum (sm_120: 2048 with
// t % 128 == 0; GB10: 256 on weights of 2048+ rows and 2048 below, any t padded to whole token tiles) selects the GEMM
// (sliced in 2048-token pieces above 2048, split-K for narrow outputs such as n = 1024); any other t reads the
// repacked weight through the SoA MMQ loader (soa_gemm_expected). The GEMM
// computes MMQ's int32 per-32 dots and differs only in the fp32 accumulation order.
struct test_mul_mat_q8_0_soa_gemm : public test_case {
    const int64_t n; // weight rows (output columns); multiple of 256 for the GEMM
    const int64_t k; // reduction dim; multiple of 512 for the GEMM
    const int64_t t; // tokens

    std::string vars() override {
        return VARS_TO_STR3(n, k, t);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * n * k * t;
    }

    test_mul_mat_q8_0_soa_gemm(int64_t n = 5120, int64_t k = 5120, int64_t t = 2048)
        : n(n), k(k), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        return { "repack", soa_gemm_expected(backend, n, k, t) == 1 ? "gemm" : "mmq" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * out = ggml_mul_mat(ctx, w, a);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// mbarrier-ring main loop of the Q8_0 SoA and int8 Q4_K GEMMs (bitwise to their CTA-barrier loop): every GEMM launch
// of a slice padded to at least the arch's minimum must take it, no smaller one may, and GGML_CUDA_GEMM_RING=0 turns
// it off. Minimums (ggml-cuda/gemm-ring-gate.h): GB10 1024 (Q8_0) / 512 (Q4_K), sm_120 256 for both. rings /
// rings_sm120 are the expected launch counts with the ring on (one per 2048-token slice at or above the minimum;
// split-K slices are one launch); rings_sm120 < 0 means the GEMM does not take the batch on sm_120 (the SoA GEMM needs
// whole tiles of >= 2048 tokens there, the int8 Q4_K GEMM whole 2048-token slices).
struct test_mul_mat_gemm_ring : public test_case {
    const ggml_type type;
    const int64_t n, k, t, rings, rings_sm120;
    bool on_sm120 = false;

    std::string vars() override { return "gemm_ring," + VARS_TO_STR5(type, n, k, t, rings); }
    double max_nmse_err() override { return 5e-4; }

    test_mul_mat_gemm_ring(ggml_type type, int64_t n, int64_t k, int64_t t, int64_t rings, int64_t rings_sm120)
        : type(type), n(n), k(k), t(t), rings(rings), rings_sm120(rings_sm120) {}

    bool use_weight_context() override { return true; }

    const char * unsupported_reason(ggml_backend_t backend) override {
        on_sm120 = false;
        if (cuda_kq_route_counter(backend, "gb10") == 1) {
            return nullptr;
        }
        if (cuda_kq_route_counter(backend, "sm120") == 1 && rings_sm120 >= 0) {
            const bool takes = type == GGML_TYPE_Q8_0 ? soa_gemm_expected(backend, n, k, t) == 1 :
                q4k_path_counter(backend, "gemm") >= 0 && q4k_takes_batch(backend, t);
            if (takes) {
                on_sm120 = true;
                return nullptr;
            }
        }
        return "needs GB10, or sm_120 with the GEMM taking the batch";
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override {
        std::string env = getenv("GGML_CUDA_GEMM_RING") ? getenv("GGML_CUDA_GEMM_RING") : "";
        for (char & c : env) {
            c = (char) std::tolower((unsigned char) c);
        }
        const bool off = env == "0" || env == "off" || env == "false";
        return { type == GGML_TYPE_Q8_0 ? "soa_ring" : "q4k_ring", off ? 0 : on_sm120 ? rings_sm120 : rings };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, type, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * out = ggml_mul_mat(ctx, w, a);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// SoA GEMM batch invariance: the last 3072 of 4096 tokens computed as a 3072-token batch
// (a 2048 slice and a 1024 tail) must equal, bit for bit, the same rows of the 4096-token
// batch (two 2048 slices). n = 1024, k = 5120 picks a split-K count that depends on the
// slice size, so the tail must use the full slice's count.
struct test_mul_mat_q8_0_soa_batch_invariance : public test_case {
    const int64_t n;
    const int64_t k;
    const int64_t t;
    const int64_t skip;

    std::string vars() override {
        return VARS_TO_STR4(n, k, t, skip);
    }

    double max_nmse_err() override {
        return 0.0;
    }

    double err(const float * a, const float * b, size_t n) override {
        return soa_test_max_abs_diff(a, b, n);
    }

    test_mul_mat_q8_0_soa_batch_invariance(int64_t n = 1024, int64_t k = 5120, int64_t t = 4096, int64_t skip = 1024)
        : n(n), k(k), t(t), skip(skip) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        // a tail that does not take the GEMM here (e.g. ragged on sm_120) has nothing to compare
        return { soa_gemm_expected(backend, n, k, t - skip) == 1 ? "gemm" : "gemm_tail_not_taken" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");

        ggml_tensor * y_full = ggml_mul_mat(ctx, w, a);
        ggml_set_name(y_full, "y_full");
        ggml_tensor * a_tail = ggml_view_2d(ctx, a, k, t - skip, a->nb[1], skip*a->nb[1]);
        ggml_set_name(a_tail, "a_tail");
        ggml_tensor * y_tail = ggml_mul_mat(ctx, w, a_tail);
        ggml_set_name(y_tail, "y_tail");

        ggml_tensor * y_full_tail = ggml_view_2d(ctx, y_full, n, t - skip, y_full->nb[1], skip*y_full->nb[1]);
        ggml_set_name(y_full_tail, "y_full_tail");
        ggml_tensor * out = ggml_sub(ctx, y_full_tail, y_tail);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// Two plain SoA GEMMs on one computed input, not adjacent (no pair fusion), run as a whole graph: the second
// consumer reads the X image the first one published to the shared cache (soa_x_quant). At a ragged t the image is
// padded to whole token tiles, so publisher and consumer must agree on the padded layout.
struct test_mul_mat_q8_0_soa_shared_x : public test_case {
    const int64_t n;
    const int64_t k;
    const int64_t t;

    std::string vars() override {
        return VARS_TO_STR3(n, k, t) + ",shared_x=1";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_q8_0_soa_shared_x(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        return { "repack", soa_gemm_expected(backend, n, k, t) == 1 ? "gemm" : "mmq" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * x = ggml_scale(ctx, a, 0.5f);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_tensor * s1 = ggml_scale(ctx, y1, 0.25f);
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x);
        ggml_tensor * out = ggml_add(ctx, s1, y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// FFN block on Q8_0 SoA weights: gate/up on one input, swiglu, down. On CUDA the gate/up
// pair and the swiglu -> down pair fuse; t picks the readers: t == 1 the fused-gate MMVQ,
// 2..8 plain MMVQ, below the device's SoA GEMM minimum (GB10: 256 tokens, sm_120: 2048) the fused-gate MMQ (which
// needs a row count that fills the SMs, e.g. n_ff = 12032 on 188 SMs or 8960 on 70; plain MMQ otherwise), at or
// above it the SoA FFN arm (dual gate/up
// tile emitting the down projection's X), or with gate_out (gate also a graph output, so the four nodes cannot
// fuse) the SoA GEMM pair and swiglu arms.
struct test_mul_mat_q8_0_soa_ffn : public test_case {
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t t;
    const bool gate_out;

    std::string vars() override {
        return VARS_TO_STR4(n_embd, n_ff, t, gate_out);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_q8_0_soa_ffn(int64_t n_embd, int64_t n_ff, int64_t t, bool gate_out = false)
        : n_embd(n_embd), n_ff(n_ff), t(t), gate_out(gate_out) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        if (t == 1) {
            return { "repack", "mmvq_gate", "mmvq" };
        }
        if (t > 1 && cuda_mmq_few_routed(backend, GGML_TYPE_Q8_0, n_embd, n_ff, t) == 1 &&
                cuda_mmq_few_shape_supported(backend, GGML_TYPE_Q8_0, n_ff, t, n_embd)) {
            return { "repack", "mmq_few" };
        }
        if (t <= 8) {
            return { "repack", "mmvq" };
        }
        if (soa_gemm_expected(backend, n_ff, n_embd, t) != 1) {
            const int64_t ntiles = cuda_mmq_fusion_tiles(backend, GGML_TYPE_Q8_0, n_ff, t);
            if (!mmq_fusion_fills_waves(ntiles, cuda_kq_route_counter(backend, "nsm"))) {
                return { "repack", "mmq" };
            }
            return { "repack", "mmq_gate", "mmq" };
        }
        if (gate_out) {
            return { "repack", "gemm_pair", "gemm_swiglu" };
        }
        return { "repack", "gemm_ffn" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_set_name(w_gate, "w_gate");
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_set_name(w_up, "w_up");
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_ff, n_embd);
        ggml_set_name(w_down, "w_down");

        ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
        ggml_set_name(gate, "gate");
        if (gate_out) {
            ggml_set_output(gate);
        }
        ggml_tensor * up = ggml_mul_mat(ctx, w_up, x);
        ggml_set_name(up, "up");
        ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
        ggml_set_name(h, "h");
        ggml_tensor * out = ggml_mul_mat(ctx, w_down, h);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// int8 Q4_K GEMM (CUDA GB10 default; mmq-q4k-gemm.cu) against the CPU reference: a plain Q4_K MUL_MAT
// of n >= 2048 rows at t >= the minimum batch must take the GEMM (ragged t is padded to 128-token tiles, t > 2048
// runs as 2048-token slices). In perf mode it is also the crossover probe against MMQ / kqf16 (flag unset).
struct test_mul_mat_q4k_gemm : public test_case {
    const int64_t n, k, t;

    std::string vars() override { return "q4k_gemm," + VARS_TO_STR3(n, k, t); }
    double max_nmse_err() override { return 5e-4; }
    uint64_t op_flops(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return 2 * n * k * t; }

    test_mul_mat_q4k_gemm(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> q4k_paths(ggml_backend_t backend) override {
        return n >= 2048 && q4k_takes_batch(backend, t) ? std::vector<std::string>{ "gemm" } : std::vector<std::string>{};
    }

    // a batch the GEMM declines here (on sm_120: below 2048 tokens or with a ragged tail slice) must not reach it
    std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) override {
        return n >= 2048 && !q4k_takes_batch(backend, t) ? std::vector<std::pair<std::string, int64_t>>{ { "gemm", 0 } }
                                                         : std::vector<std::pair<std::string, int64_t>>{};
    }

    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * out = ggml_mul_mat(ctx, w, a);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// A view of a Q4_K weight that passes every other gate of the int8 Q4_K GEMM (rows 256..256+n of an (n+256)-row weight,
// 2048+ rows, 16-B aligned) must not take it: it keeps master's GB10 route, MMQ (views never take kqf16), with the
// GEMM on or off, against the CPU reference.
struct test_mul_mat_q4k_view : public test_case {
    const int64_t n, k, t;

    std::string vars() override { return "q4k_view," + VARS_TO_STR3(n, k, t); }
    double max_nmse_err() override { return 5e-4; }

    test_mul_mat_q4k_view(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) override { GGML_UNUSED(backend); return { { "gemm", 0 } }; }
    const char * cuda_kq_route() override { return "mmq"; }

    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, n + 256);
        ggml_set_name(w, "w");
        ggml_tensor * w_view = ggml_view_2d(ctx, w, k, n, w->nb[1], 256 * w->nb[1]);
        ggml_set_name(w_view, "w_view");
        ggml_tensor * out = ggml_mul_mat(ctx, w_view, a);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// int8 Q4_K FFN arm: Q4_K gate/up -> swiglu -> ffn_down (Q4_K: int8 X image, Q6_K: f16 rows for kqf16) against the
// CPU reference. gate_out marks gate as a graph output, which forces the plain GEMMs (and the swiglu arm for Q4_K).
struct test_mul_mat_q4k_ffn : public test_case {
    const int64_t n_embd, n_ff, t;
    const ggml_type down_type;
    const bool gate_out;
    int64_t kqf16_min = 0;

    std::string vars() override { return "q4k_ffn," + VARS_TO_STR5(n_embd, n_ff, t, down_type, gate_out); }
    double max_nmse_err() override { return 5e-4; }
    uint64_t op_flops(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return 6 * n_embd * n_ff * t; }

    test_mul_mat_q4k_ffn(int64_t n_embd, int64_t n_ff, int64_t t, ggml_type down_type, bool gate_out = false)
        : n_embd(n_embd), n_ff(n_ff), t(t), down_type(down_type), gate_out(gate_out) {}

    bool use_weight_context() override { return true; }

    // the Q6_K ffn_down's fused f16 GEMM minimum on this arch: kqf16_gb10_min_ne11 on GB10, 2048 on sm_120
    const char * unsupported_reason(ggml_backend_t backend) override {
        kqf16_min = cuda_kq_route_counter(backend, "sm120") == 1 ? 2048 : kqf16_gb10_min_ne11(down_type, n_embd);
        return nullptr;
    }

    std::vector<std::string> q4k_paths(ggml_backend_t backend) override {
        if (!q4k_takes_batch(backend, t)) {
            return {};
        }
        if (gate_out) {
            return down_type == GGML_TYPE_Q4_K ? std::vector<std::string>{ "gemm", "swiglu" } : std::vector<std::string>{ "gemm" };
        }
        // a Q6_K ffn_down below kqf16's minimum batch stays on MMQ: the GLU arm writes the f32 GLU output for it
        return { down_type == GGML_TYPE_Q4_K ? "ffn" : t >= kqf16_min ? "ffn_f16" : "ffn_f32" };
    }

    // a batch the GEMM declines here (on sm_120: below 2048 tokens or with a ragged tail slice) runs none of its arms
    std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) override {
        if (t < q4k_min_ne11() || q4k_takes_batch(backend, t)) {
            return {};
        }
        return { { "gemm", 0 }, { "ffn", 0 }, { "ffn_f16", 0 }, { "ffn_f32", 0 }, { "swiglu", 0 } };
    }


    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_set_name(w_gate, "w_gate");
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_set_name(w_up, "w_up");
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx_weights, down_type, n_ff, n_embd);
        ggml_set_name(w_down, "w_down");
        ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
        ggml_set_name(gate, "gate");
        if (gate_out) {
            ggml_set_output(gate);
        }
        ggml_tensor * up = ggml_mul_mat(ctx, w_up, x);
        ggml_set_name(up, "up");
        ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
        ggml_set_name(h, "h");
        ggml_tensor * out = ggml_mul_mat(ctx, w_down, h);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// int8 Q4_K FFN arm against the unfused arms, bit for bit (Q4_K ffn_down): copy 1 fuses into the dual gate/up tile
// that emits down's int8 X image; copy 2 marks its gate as an output, which forces two plain GEMMs, the swiglu
// quantizer and a plain down GEMM. out = y1 - y2 must be exactly 0. t = 3072 is a 2048 slice plus a 1024 tail.
// The Q6_K variant compares the dual tile's f16 rows with the GLU kernel + f16 conversion feeding the same kqf16 GEMM.
// Metal decode fusions against their unfused form, bit for bit: two copies of the same chain on the same inputs,
// the second with an intermediate marked as a graph output (which refuses the fusion); out = y1 - y2 must be 0.
// mode "mm_add": MUL_MAT + residual ADD (the few-row MMA store adds the residual), rows = src1 rows.
// mode "add_rms" / "add_rms_mul" / "add_rms_mul_add": ADD + RMS_NORM (+ MUL by a row weight shared by every row and
// both copies, + a bias ADD), k = row length. type_x is the type of the ADD's first operand, inplace makes the ADD (and the norm) in place, and fused is
// how many times the Metal fusion must fire (copy 1 only, or 0 where the chain must not fuse; mm_add rows > 16 are
// checked in metal_fusion_runs).
struct test_fuse_exact : public test_case {
    const std::string mode;
    const ggml_type type_a;
    const int64_t k, n, rows;
    const ggml_type type_x;
    const bool inplace;
    const int64_t fused;

    std::string vars() override { return VARS_TO_STR7(mode, type_a, k, n, rows, type_x, inplace); }
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "FUSE_EXACT"; }
    double max_nmse_err() override { return 0.0; }
    double err(const float * a, const float * b, size_t nel) override {
        double e = 0.0;
        for (size_t i = 0; i < nel; ++i) {
            if (std::isnan(a[i]) || std::isnan(b[i])) {
                return INFINITY;
            }
            e = std::max(e, (double) std::fabs(a[i] - b[i]));
        }
        return e;
    }
    bool run_whole_graph() override { return true; }
    std::pair<const char *, int64_t> metal_fusion_runs(ggml_backend_t backend) override {
        // more than 16 rows go to the tensor GEMM where it is on; elsewhere the MMA row limit is a tuning choice
        if (mode == "mm_add" && rows > 16) {
            return { "mm_add", metal_q4kt_counter(backend, type_a) >= 0 ? 0 : -1 };
        }
        return { mode == "add_rms_mul_add" ? "add_rms_mul" : mode.c_str(), fused };
    }

    test_fuse_exact(std::string mode, ggml_type type_a, int64_t k, int64_t n, int64_t rows, int64_t fused,
                    ggml_type type_x = GGML_TYPE_F32, bool inplace = false)
        : mode(std::move(mode)), type_a(type_a), k(k), n(n), rows(rows), type_x(type_x), inplace(inplace), fused(fused) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * y[2] = { nullptr, nullptr };
        if (mode == "mm_add") {
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, type_a, k, n);
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
            ggml_tensor * res = ggml_new_tensor_2d(ctx, type_x, n, rows);
            ggml_set_name(w, "w");
            for (int c = 0; c < 2; ++c) {
                // copy 2 reads x + 0*y1[0] (== x) so the graph reorder cannot move it between copy 1's nodes
                ggml_tensor * xc = c == 0 ? x : ggml_add(ctx, x, ggml_scale(ctx, ggml_view_1d(ctx, y[0], 1, 0), 0.0f));
                ggml_tensor * mm = ggml_mul_mat(ctx, w, xc);
                if (c == 1) {
                    ggml_set_output(mm);
                }
                if (inplace) {
                    y[c] = ggml_add_inplace(ctx, mm, res);
                } else {
                    y[c] = c == 0 ? ggml_add(ctx, mm, res) : ggml_add(ctx, res, mm);
                }
            }
        } else if (mode == "add_rms" || mode == "add_rms_mul" || mode == "add_rms_mul_add") {
            // s = a + b, y = rms_norm(s) (* w); out = (y1 - y2) + (s1 - s2)
            ggml_tensor * a = ggml_new_tensor_2d(ctx, type_x, k, rows);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
            ggml_tensor * sc[2] = { nullptr, nullptr };
            for (int c = 0; c < 2; ++c) {
                ggml_tensor * ac = c == 0 ? a : ggml_add(ctx, a, ggml_scale(ctx, ggml_view_1d(ctx, y[0], 1, 0), 0.0f));
                if (inplace && c == 0) {
                    // an in-place ADD must not overwrite the leaf copy 2 reads
                    ac = ggml_scale(ctx, a, 1.0f);
                }
                sc[c] = inplace ? ggml_add_inplace(ctx, ac, b) : ggml_add(ctx, ac, b);
                ggml_tensor * nrm = ggml_rms_norm(ctx, sc[c], 1e-6f);
                // master's RMS_NORM + MUL + ADD kernel is not bitwise its unfused form, so that chain is checked by the
                // fusion count alone with both copies left fusable
                if (c == 1 && mode != "add_rms_mul_add") {
                    ggml_set_output(nrm);
                }
                y[c] = mode == "add_rms" ? nrm : ggml_mul(ctx, nrm, w);
                if (mode == "add_rms_mul_add") {
                    y[c] = ggml_add(ctx, y[c], bias);
                }
            }
            ggml_tensor * out = ggml_add(ctx, ggml_sub(ctx, y[0], y[1]), ggml_sub(ctx, sc[0], sc[1]));
            ggml_set_name(out, "out");
            return out;
        } else {
            GGML_ABORT("unknown mode");
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_mul_mat_q4k_ffn_exact : public test_case {
    const int64_t n_embd, n_ff, t;
    const ggml_type down_type;

    std::string vars() override { return "q4k_ffn_exact," + VARS_TO_STR4(n_embd, n_ff, t, down_type); }
    double max_nmse_err() override { return 0.0; }
    double err(const float * a, const float * b, size_t n) override { return soa_test_max_abs_diff(a, b, n); }

    test_mul_mat_q4k_ffn_exact(int64_t n_embd, int64_t n_ff, int64_t t, ggml_type down_type)
        : n_embd(n_embd), n_ff(n_ff), t(t), down_type(down_type) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> q4k_paths(ggml_backend_t backend) override {
        if (!q4k_takes_batch(backend, t)) {
            return {};
        }
        return down_type == GGML_TYPE_Q4_K ? std::vector<std::string>{ "ffn", "gemm", "swiglu" }
                                           : std::vector<std::string>{ "ffn_f16", "gemm" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx_weights, down_type, n_ff, n_embd);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
            if (c == 1) {
                ggml_set_output(gate);
            }
            ggml_tensor * up = ggml_mul_mat(ctx, w_up, x);
            ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
            y[c] = ggml_mul_mat(ctx, w_down, h);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// SoA FFN arm against the unfused arms, bit for bit: two copies of the FFN block on the same
// x and weights. Copy 1 (gate, up, swiglu, down) fuses into the dual gate/up tile that emits
// down's X; copy 2 marks its gate as a graph output, which forces the GEMM pair, the swiglu
// quantizer and a plain down GEMM. out = y1 - y2 must be exactly 0. t = 3072 is a 2048
// slice plus a 1024 tail. post_compute_check then puts an Inf into a few rows of x, which
// makes those rows of gate/up all NaN (Xd = inf, q = 0, 0 * inf), and requires the two
// copies to agree there too (the swiglu quantizer maps an all-NaN 32-block to d = 0).
struct test_mul_mat_q8_0_soa_ffn_exact : public test_case {
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t t;

    std::string vars() override {
        return "soa_ffn_exact," + VARS_TO_STR3(n_embd, n_ff, t);
    }

    double max_nmse_err() override {
        return 0.0;
    }

    double err(const float * a, const float * b, size_t n) override {
        return soa_test_max_abs_diff(a, b, n);
    }

    test_mul_mat_q8_0_soa_ffn_exact(int64_t n_embd, int64_t n_ff, int64_t t)
        : n_embd(n_embd), n_ff(n_ff), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "repack", "gemm_ffn", "gemm_pair", "gemm_swiglu" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_set_name(w_gate, "w_gate");
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_set_name(w_up, "w_up");
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_ff, n_embd);
        ggml_set_name(w_down, "w_down");

        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
            ggml_set_name(gate, c == 0 ? "gate1" : "gate2");
            if (c == 1) {
                ggml_set_output(gate);
            }
            ggml_tensor * up = ggml_mul_mat(ctx, w_up, x);
            ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
            y[c] = ggml_mul_mat(ctx, w_down, h);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        ggml_tensor * x     = ggml_get_tensor(ctx, "x");
        ggml_tensor * gate2 = ggml_get_tensor(ctx, "gate2");
        ggml_tensor * out   = ggml_get_tensor(ctx, "out");
        const std::vector<int64_t> rows = { 5, std::min<int64_t>(2047, t - 1), t - 1 };
        for (int64_t r : rows) {
            const float inf = INFINITY;
            ggml_backend_tensor_set(x, &inf, r * x->nb[1] + 37 * sizeof(float), sizeof(float));
        }
        const int64_t ffn_before = soa_path_counter(backend, "gemm_ffn");
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            printf("[Inf rows: compute failed] ");
            return false;
        }
        if (soa_path_counter(backend, "gemm_ffn") <= ffn_before) {
            printf("[Inf rows: gemm_ffn did not run] ");
            return false;
        }
        const std::vector<float> g = tensor_to_float(gate2);
        for (int64_t r : rows) {
            for (int64_t i = 0; i < n_ff; ++i) {
                if (!std::isnan(g[r * n_ff + i])) {
                    printf("[Inf rows: gate row %" PRId64 " is not all NaN] ", r);
                    return false;
                }
            }
        }
        const std::vector<float> o = tensor_to_float(out);
        for (size_t i = 0; i < o.size(); ++i) {
            if (!(o[i] == 0.0f)) {
                printf("[Inf rows: fused and unfused differ at %zu (%f)] ", i, o[i]);
                return false;
            }
        }
        return true;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// GET_ROWS from a Q8_0 weight that a MUL_MAT earlier in the same graph repacked: the SoA
// get_rows kernel must return the same rows as the CPU reads from the GGUF bytes.
struct test_get_rows_q8_0_soa : public test_case {
    const int64_t n;
    const int64_t k;
    const int64_t n_rows;

    std::string vars() override {
        return VARS_TO_STR3(n, k, n_rows);
    }

    test_get_rows_q8_0_soa(int64_t n = 512, int64_t k = 1024, int64_t n_rows = 7) : n(n), k(k), n_rows(n_rows) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "repack", "get_rows" };
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> ids(ggml_nelements(t));
                for (size_t i = 0; i < ids.size(); ++i) {
                    ids[i] = (int32_t) ((i * 37 + 5) % n);
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ids.size() * sizeof(int32_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows);
        ggml_set_name(ids, "ids");

        // the MUL_MAT (which repacks w) runs before the GET_ROWS
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_set_name(y, "y");
        if (gf) {
            ggml_build_forward_expand(gf, y);
        }

        ggml_tensor * rows = ggml_get_rows(ctx, w, ids);
        ggml_set_name(rows, "rows");
        ggml_tensor * out = ggml_add(ctx, rows, ggml_sum(ctx, y));
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_GET_ROWS);
    }
};

// Host byte paths on a repacked Q8_0 weight: after a MUL_MAT repacked it, get_tensor (full,
// partial, through a row view, 2-D) must return the original GGUF bytes, and partial and
// full set_tensor must leave a tensor that reads back as what was written.
struct test_q8_0_soa_tensor_io : public test_case {
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return VARS_TO_STR2(n, k);
    }

    test_q8_0_soa_tensor_io(int64_t n = 64, int64_t k = 512) : n(n), k(k) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "repack" };
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "w") == 0) {
                const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 99);
                ggml_backend_tensor_set(t, wq.data(), 0, wq.size());
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * w_rows = ggml_view_2d(ctx_weights, w, k, 4, w->nb[1], 7*w->nb[1]);
        ggml_set_name(w_rows, "w_rows");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx);
        ggml_tensor * w      = ggml_get_tensor(ctx_weights, "w");
        ggml_tensor * w_rows = ggml_get_tensor(ctx_weights, "w_rows");
        const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 99);
        const size_t row = w->nb[1];
        bool ok = true;
        auto check = [&](bool cond, const char * what) {
            if (!cond) {
                printf("[%s] ", what);
                ok = false;
            }
        };

        std::vector<uint8_t> got(wq.size());
        ggml_backend_tensor_get(w, got.data(), 0, got.size());
        check(got == wq, "full get_tensor differs from the GGUF bytes");

        const size_t off = 3*row + 5, size = 2*row + 11;
        std::vector<uint8_t> part(size);
        ggml_backend_tensor_get(w, part.data(), off, size);
        check(memcmp(part.data(), wq.data() + off, size) == 0, "partial get_tensor differs");

        std::vector<uint8_t> view_bytes(ggml_nbytes(w_rows));
        ggml_backend_tensor_get(w_rows, view_bytes.data(), 0, view_bytes.size());
        check(memcmp(view_bytes.data(), wq.data() + 7*row, view_bytes.size()) == 0, "row-view get_tensor differs");

        const size_t n_copies = 5, size_2d = 40, stride = 2*row + 3;
        std::vector<uint8_t> got_2d(n_copies * size_2d);
        ggml_backend_tensor_get_2d(w, got_2d.data(), 17, size_2d, n_copies, stride, size_2d);
        for (size_t i = 0; i < n_copies; ++i) {
            check(memcmp(got_2d.data() + i*size_2d, wq.data() + 17 + i*stride, size_2d) == 0, "get_tensor_2d differs");
        }

        // partial write: the rest of the tensor must keep its values
        std::vector<uint8_t> expect = wq;
        for (size_t i = 0; i < 100; ++i) {
            expect[row + i] = (uint8_t) (expect[row + i] ^ 0x5a);
        }
        ggml_backend_tensor_set(w, expect.data() + row, row, 100);
        ggml_backend_tensor_get(w, got.data(), 0, got.size());
        check(got == expect, "partial set_tensor + get_tensor differs");

        // full write of a repacked tensor: repack again, then overwrite everything
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        const int64_t repacks = soa_path_counter(backend, "repack");
        check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "recompute failed");
        check(soa_path_counter(backend, "repack") > repacks, "recompute did not repack");
        ggml_backend_tensor_set(w, expect.data(), 0, expect.size());
        ggml_backend_tensor_get(w, got.data(), 0, got.size());
        check(got == expect, "full set_tensor + get_tensor differs");
        return ok;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// Computes gf once on backend (a replay when a CUDA graph is active) and compares the
// output node against a fresh CPU graph whose tensors hold the backend's CURRENT bytes
// (a marked Q8_0 SoA weight is converted back to GGUF bytes by get_tensor). Returns
// false and prints when the outputs differ.
static bool soa_test_verify_vs_cpu(ggml_backend_t backend, ggml_cgraph * gf, ggml_context * ctx, const char * what) {
    ggml_tensor * out = ggml_get_tensor(ctx, "out");
    if (out == nullptr) {
        return false;
    }
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL));
    if (cpu == nullptr) {
        return false;
    }
    struct soa_verify_ud {
        double       max_nmse;
        bool         ok;
        const char * what;
    } ud = { 5e-4, true, what };
    auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
        GGML_UNUSED(index);
        soa_verify_ud * ud = (soa_verify_ud *) user_data;
        std::vector<float> f1 = tensor_to_float(t1);
        std::vector<float> f2 = tensor_to_float(t2);
        double err = nmse(f1.data(), f2.data(), f1.size());
        for (size_t i = 0; i < f1.size(); ++i) {
            if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                err = 1e100;
                break;
            }
        }
        if (err > ud->max_nmse) {
            printf("[%s: output differs from CPU, NMSE = %.3e > %.0e] ", ud->what, err, ud->max_nmse);
            ud->ok = false;
        }
        return true;
    };
    const bool cmp = ggml_backend_compare_graph_backend(backend, cpu.get(), gf, callback, &ud, &out, 1);
    return cmp && ud.ok;
}

// the layout-epoch term in ggml_cuda_graph_update_required is
// the only guard against replaying a CUDA graph that was captured before a Q8_0 weight
// changed layout. This case builds a decode-shape graph (ne11 = 1, the shape CUDA
// graphs capture) over a repacked weight, runs it until the backend captures and replays,
// then rewrites the weight with a partial and a full set_tensor. After each rewrite it
// recomputes until the backend captures and replays the NEW layout, and every verified
// compute is compared against a CPU reference built from the bytes written last, so a
// stale replay of the pre-rewrite graph fails. Requires CUDA graphs to be enabled.
struct test_q8_0_soa_graph_replay : public test_case {
    const int64_t n; // weight rows (output features); > 5 so the partial write misses some
    const int64_t k; // reduction dim; multiple of 256

    std::string vars() override {
        return "soa_replay," + VARS_TO_STR2(n, k);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k;
    }

    test_q8_0_soa_graph_replay(int64_t n = 256, int64_t k = 512) : n(n), k(k) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "repack", "mmvq" };
    }

    // 6 computes: direct (repack), direct (stable), capture, then three replays
    int graph_replay_reps() override { return 6; }

    bool run_whole_graph() override { return true; }

    bool w_written = false;

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "w") == 0) {
                // written once, before the first compute; later calls must not touch w,
                // because every write to the marked tensor bumps the layout epoch and
                // would itself force the rebuild this case is there to test
                if (!w_written) {
                    w_written = true;
                    const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 1234);
                    ggml_backend_tensor_set(t, wq.data(), 0, wq.size());
                }
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx);
        ggml_tensor * w = ggml_get_tensor(ctx_weights, "w");
        const size_t row = w->nb[1];
        bool ok = true;
        auto check = [&](bool cond, const char * what) {
            if (!cond) {
                printf("[%s] ", what);
                ok = false;
            }
        };
        auto run_graph = [&]() {
            return ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        };

        const int64_t repacks = soa_path_counter(backend, "repack");
        const int64_t refuses = soa_path_counter(backend, "refuse");

        // partial rewrite between replays: prepare_write restores GGUF bytes on the
        // device and bumps the epoch; the next compute must run directly and repack,
        // and the capture after it must bake in the new layout
        const std::vector<uint8_t> wq2 = soa_test_q8_0_bytes(n, k, 4242);
        ggml_backend_tensor_set(w, wq2.data() + 2*row, 2*row, 3*row);
        check(run_graph(), "compute after the partial write failed");
        check(soa_path_counter(backend, "repack") == repacks + 1, "the partial write was not repacked");
        check(run_graph(), "compute failed");
        check(run_graph(), "compute failed");
        check(run_graph(), "compute failed");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "partial-write replay"), "replay after the partial write differs from the CPU reference");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "partial-write replay 2"), "replay after the partial write differs from the CPU reference (2)");
        check(soa_path_counter(backend, "repack") == repacks + 1, "unexpected extra repack after the partial write");
        check(soa_path_counter(backend, "refuse") == refuses, "capture refused a repack of a marked weight");

        // full rewrite: clears the mark without unpacking, same re-sequence
        const std::vector<uint8_t> wq3 = soa_test_q8_0_bytes(n, k, 777);
        ggml_backend_tensor_set(w, wq3.data(), 0, wq3.size());
        check(run_graph(), "compute after the full write failed");
        check(soa_path_counter(backend, "repack") == repacks + 2, "the full write was not repacked");
        check(run_graph(), "compute failed");
        check(run_graph(), "compute failed");
        check(run_graph(), "compute failed");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "full-write replay"), "replay after the full write differs from the CPU reference");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "full-write replay 2"), "replay after the full write differs from the CPU reference (2)");
        check(soa_path_counter(backend, "repack") == repacks + 2, "unexpected extra repack after the full write");
        check(soa_path_counter(backend, "refuse") == refuses, "capture refused a repack of a marked weight (2)");
        return ok;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// a weight whose FIRST use happens while the stream is
// capturing must not be repacked (a repack recorded into the graph would rerun on every
// replay); the captured graph keeps the GGUF readers and the output must still match
// the CPU reference, on the capturing call and on every later replay. The weight buffer
// is held at USAGE_COMPUTE (ineligible) for the first compute and switched to
// USAGE_WEIGHTS right before the capturing call, so ensure() meets an eligible,
// unmarked weight exactly while capturing and refuses. Requires CUDA graphs enabled;
// with graphs disabled the 'refuse' path cannot run and the case fails loudly.
struct test_q8_0_soa_capture_refusal : public test_case {
    const int64_t n;
    const int64_t k;
    int w_inits = 0;

    std::string vars() override {
        return "soa_refuse," + VARS_TO_STR2(n, k);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k;
    }

    test_q8_0_soa_capture_refusal(int64_t n = 512, int64_t k = 512) : n(n), k(k) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "refuse" };
    }

    // 4 computes: direct (GGUF readers, weight ineligible), capture (repack refused,
    // GGUF kernel captured), then two replays of the refused-repack graph
    int graph_replay_reps() override { return 4; }

    bool run_whole_graph() override { return true; }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "w") == 0) {
                // the first compute runs with the weight ineligible; the second (the
                // capturing one, warmup needs two stable calls) meets it eligible and
                // unmarked. Later calls must not write w: that would change the path.
                if (++w_inits == 1) {
                    ggml_backend_buffer_set_usage(t->buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                    const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 555);
                    ggml_backend_tensor_set(t, wq.data(), 0, wq.size());
                } else if (w_inits == 2) {
                    ggml_backend_buffer_set_usage(t->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                }
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        bool ok = true;
        auto check = [&](bool cond, const char * what) {
            if (!cond) {
                printf("[%s] ", what);
                ok = false;
            }
        };
        const int64_t repacks = soa_path_counter(backend, "repack");
        const int64_t refuses = soa_path_counter(backend, "refuse");
        check(refuses > 0, "no repack was refused during capture");
        // later replays of the graph captured at the refused repack
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "capture-refusal replay"), "replay after the refused repack differs from the CPU reference");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "capture-refusal replay 2"), "replay after the refused repack differs from the CPU reference (2)");
        check(soa_path_counter(backend, "repack") == repacks, "the weight was repacked despite the capture refusal");
        check(soa_path_counter(backend, "refuse") == refuses, "the refusal count changed after capture");
        return ok;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

struct test_mul_mat_shared_input : public test_case {
    const int64_t n; // output columns per weight
    const int64_t k; // reduction dim
    const int64_t t; // input rows (src1 rows)

    std::string vars() override {
        return VARS_TO_STR3(n, k, t);
    }

    double max_nmse_err() override {
        // see test_mul_mat_shared_input_inplace: only correct-byte rounding
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 4 * 2 * n * k * t; // four MUL_MATs
    }

    test_mul_mat_shared_input(int64_t n = 1024, int64_t k = 5120, int64_t t = 512)
        : n(n), k(k), t(t) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // x: publishable f32 MUL_MAT input; four consumers in cgraph order:
        //   y1 = mul_mat(w8a, x)  — publishes the q8_1 bytes for Q8_0 layout
        //   y2 = mul_mat(w8b, x)  — same weight type: must reuse them
        //   y3 = mul_mat(w4k, x)  — Q4_K needs a different q8_1 layout: must
        //                           quantize again, never reuse the Q8_0 bytes
        //   y4 = mul_mat(w6k, x)  — Q6_K: yet another layout
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * x   = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w8a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w8a, "w8a");
        ggml_tensor * w8b = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w8b, "w8b");
        ggml_tensor * w4k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w4k, "w4k");
        ggml_tensor * w6k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_set_name(w6k, "w6k");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w8a, x);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w8b, x);
        ggml_set_name(y2, "y2");
        ggml_tensor * y3 = ggml_mul_mat(ctx, w4k, x);
        ggml_set_name(y3, "y3");
        ggml_tensor * y4 = ggml_mul_mat(ctx, w6k, x);
        ggml_set_name(y4, "y4");
        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, ggml_add(ctx, y1, y2), y3), y4);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// GGML_OP_MUL_MAT — MMVQ (decode-path) shared activation quantization.
//
// The CUDA backend may also quantize a contiguous f32 MUL_MAT input to q8_1
// once and reuse the bytes for every later MMVQ on the same input tensor
// within a single graph evaluation (see ggml_cuda_mul_mat_vec_q_shared in
// mmvq.cu) -- unlike the MMQ cache above, the MMVQ q8_1 layout does not depend
// on the weight type, so consumers of ANY quantized weight type share the same
// bytes. The same two failure modes need coverage (in-graph write into the
// input's byte range between two MMVQs; reuse of stale bytes across graph
// evaluations), plus an exactness case: a cache-hit matmul must be BITWISE
// identical to a fresh quantization of the same input bytes.

// shared input across consumers with different quantized weight types (decode shapes: t = 1)
struct test_mul_mat_mmvq_shared_input : public test_case {
    const int64_t n; // output columns per weight
    const int64_t k; // reduction dim

    std::string vars() override {
        return "mmvq_shared," + VARS_TO_STR2(n, k);
    }

    double max_nmse_err() override {
        // see test_mul_mat_shared_input_inplace: only correct-byte rounding
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 3 * 2 * n * k; // three MUL_MATs
    }

    test_mul_mat_mmvq_shared_input(int64_t n = 1024, int64_t k = 5120)
        : n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // x: publishable f32 MMVQ input (fresh contiguous tensor, written once);
        // three consumers in cgraph order:
        //   y1 = mul_mat(w4k, x) — publishes the q8_1 bytes
        //   y2 = mul_mat(w8, x)  — different weight type, same layout: must reuse them
        //   y3 = mul_mat(w6k, x) — another weight type: must reuse them too
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(a, "a");
        ggml_tensor * x   = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w4k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w4k, "w4k");
        ggml_tensor * w8  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w8, "w8");
        ggml_tensor * w6k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_set_name(w6k, "w6k");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w4k, x);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w8, x);
        ggml_set_name(y2, "y2");
        ggml_tensor * y3 = ggml_mul_mat(ctx, w6k, x);
        ggml_set_name(y3, "y3");
        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, y1, y2), y3);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// MMVQ shared quantization exactness: the cache-hit matmul must be BITWISE
// identical to a fresh quantization of byte-identical input. y_hit consumes
// the cached q8_1 (second consumer of x); y_fresh consumes a fresh CPY of x
// (first consumer of xc, own quantization). Both backends compute
// 0*y_pub + (y_hit - y_fresh), which is exactly 0 iff the shared bytes equal
// a fresh quantization (CPU: identical f32 matmuls; CUDA: identical q8_1).
struct test_mul_mat_mmvq_shared_exact : public test_case {
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmvq_shared_exact," + VARS_TO_STR2(n, k);
    }

    // exact comparison, not NMSE: any byte difference in the shared q8_1 is O(1)
    double max_err() override {
        return 1e-6;
    }

    double err(const float * a, const float * b, size_t) override {
        // compare against an exactly-zero reference on both backends
        double result = 0.0;
        for (int64_t i = 0; i < n_out; ++i) {
            result = std::max(result, (double) fabsf(a[i]));
            result = std::max(result, (double) fabsf(b[i]));
        }
        return result;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 3 * 2 * n * k; // three MUL_MATs
    }

    test_mul_mat_mmvq_shared_exact(int64_t n = 1024, int64_t k = 5120)
        : n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * xc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(xc, "xc");
        // x and xc are byte-identical; a different tensor object and allocation.
        // Expanded explicitly: y_fresh alone would not pull the CPY into the graph.
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, ggml_cpy(ctx, x, xc));
        }
        ggml_tensor * y_fresh = ggml_mul_mat(ctx, w, xc);
        ggml_set_name(y_fresh, "y_fresh");
        ggml_tensor * y_pub = ggml_mul_mat(ctx, w, x);
        ggml_set_name(y_pub, "y_pub");
        // y_pub must precede y_hit in node order, otherwise y_hit publishes and
        // the compare never sees a cache hit
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, y_pub);
        }
        // hit: second consumer of x reuses the shared q8_1 bytes
        ggml_tensor * y_hit = ggml_mul_mat(ctx, w, x);
        ggml_set_name(y_hit, "y_hit");
        // keep the publisher in the graph without polluting the exact compare
        ggml_tensor * zero = ggml_scale(ctx, y_pub, 0.0f);
        ggml_set_name(zero, "zero");
        out = ggml_add(ctx, ggml_sub(ctx, y_hit, y_fresh), zero);
        ggml_set_name(out, "out");
        n_out = n;
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }

  private:
    ggml_tensor * out = nullptr;
    int64_t n_out = 0;
};

// MMVQ shared quantization must not key on the per-expert stack slices of the
// CUDA MUL_MAT_ID fallback loop (taken when MMQ declines the expert type, e.g.
// IQ1_M, or in GGML_CUDA_FORCE_CUBLAS builds). With every token routed to
// expert 0, two MUL_MAT_ID nodes present the same stack slice address, the same
// sorted-buffer address and the same ne11 to MMVQ, so a keyed hit in the second
// node would read the first node's q8_1 bytes. The stale-hit shape needs
// n_tokens above the direct MMVQ-with-ids limit for the type and at most
// MMVQ_MAX_BATCH_SIZE (Q3_K on Turing+: 6..8), so it only reaches the fallback
// in FORCE_CUBLAS builds; default builds run the same graph through MMQ.
struct test_mul_mat_id_mmvq_shared_fallback : public test_case {
    const ggml_type type_a;
    const int n_mats;
    const int n_used;
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmvq_shared_id_fallback," + VARS_TO_STR6(type_a, n_mats, n_used, m, n, k);
    }

    // the output node is a CONCAT; report under MUL_MAT_ID so `-o MUL_MAT_ID` selects it
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_id_mmvq_shared_fallback(ggml_type type_a = GGML_TYPE_Q3_K, int n_mats = 4, int n_used = 1,
            int64_t m = 512, int64_t n = 6, int64_t k = 256)
        : type_a(type_a), n_mats(n_mats), n_used(n_used), m(m), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
        ggml_set_name(ids, "view_of_ids");
        ggml_tensor * b0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, n);
        ggml_set_name(b0, "b0");
        ggml_tensor * b1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, n);
        ggml_set_name(b1, "b1");
        ggml_tensor * y0 = ggml_mul_mat_id(ctx, as, b0, ids);
        ggml_set_name(y0, "y0");
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, y0);
        }
        ggml_tensor * y1 = ggml_mul_mat_id(ctx, as, b1, ids);
        ggml_set_name(y1, "y1");
        ggml_tensor * out = ggml_concat(ctx, y0, y1, 1);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                // route every token to expert 0 first, the rest in order
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i % n_mats;
                    }
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    bool run_whole_graph() override { return true; }
};

// MMVQ shared quantization, in-graph write into the input's byte range between
// two consumers (decode twin of test_mul_mat_shared_input_inplace): a CPY into
// a strided VIEW of x between the two matvecs must invalidate the shared q8_1.
struct test_mul_mat_mmvq_shared_inplace : public test_case {
    const ggml_type type_w;
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmvq_shared_inplace," + VARS_TO_STR3(type_w, n, k);
    }

    double max_nmse_err() override {
        // stale q8_1 bytes come from a different input (NMSE ~ O(1))
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k; // two MUL_MATs
    }

    test_mul_mat_mmvq_shared_inplace(ggml_type type_w = GGML_TYPE_Q4_K,
            int64_t n = 1024, int64_t k = 5120)
        : type_w(type_w), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x); // publisher: quantizes x
        ggml_set_name(y1, "y1");
        // in-graph write INTO x's byte range, between the two MUL_MATs
        ggml_tensor * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
        ggml_set_name(z, "z");
        ggml_tensor * v = ggml_view_2d(ctx, x, n, 1, x->nb[1], 0);
        ggml_set_name(v, "v");
        ggml_tensor * c = ggml_cpy(ctx, z, v);
        ggml_set_name(c, "c");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x); // must NOT reuse stale q8_1
        ggml_set_name(y2, "y2");
        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, y1, c), y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// MMVQ shared quantization across graph evaluations (decode twin of
// test_mul_mat_shared_input_replay): graph_replay_reps re-randomizes x between
// evaluations, so an entry that survives an evaluation boundary produces stale
// outputs.
struct test_mul_mat_mmvq_shared_replay : public test_case {
    const ggml_type type_w;
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmvq_shared_replay," + VARS_TO_STR3(type_w, n, k);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k; // two MUL_MATs
    }

    test_mul_mat_mmvq_shared_replay(ggml_type type_w = GGML_TYPE_Q4_K,
            int64_t n = 1024, int64_t k = 5120)
        : type_w(type_w), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x);
        ggml_set_name(y2, "y2");
        ggml_tensor * out = ggml_add(ctx, y1, y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};
// decode-stack adjacent Q4_K matvec pair: two MUL_MATs reading the same src1
// back to back (activation-reuse pair path), plus a variant where src1 is
// overwritten in place between the two matvecs, which must not reuse the
// stale activation. Geometry matches ggml_cuda_try_mul_mat_vec_q_pair:
// f32 contiguous src1 with 5 rows, Q4_K weights in a USAGE_WEIGHTS buffer.
struct test_mul_mat_vec_pair : public test_case {
    const int64_t k;  // reduction dim
    const int64_t n;  // weight rows (odd: matvec row tail)
    const int mode;   // 0: plain adjacent pair, 1: src1 overwritten in place between the matvecs

    std::string vars() override {
        return "mmvq_pair," + VARS_TO_STR3(k, n, mode);
    }

    double max_nmse_err() override {
        // quantized-weight matvec tolerance; a stale-activation reuse is O(1) NMSE
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * 5; // two MUL_MATs over a 5-row input
    }

    bool run_whole_graph() override { return true; }

    bool use_weight_context() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return "MUL_MAT_VEC_PAIR";
    }

    test_mul_mat_vec_pair(int64_t k = 5120, int64_t n = 129, int mode = 0) : k(k), n(n), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_ASSERT(ctx_weights);
        // x: publishable f32 matvec input with 5 rows, produced by the graph
        // so it is written exactly once before the matvecs
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 5);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        // Q4_K weights in the weight context so the buffer is USAGE_WEIGHTS
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_name(y1, "y1");
        if (mode == 1) {
            // overwrite x in place between the two matvecs: the second matvec
            // reads the updated bytes and must never see a stale quantized
            // activation of the pre-write values
            ggml_tensor * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 5);
            ggml_set_name(z, "z");
            ggml_tensor * s = ggml_add_inplace(ctx, x, z);
            ggml_set_name(s, "s");
            ggml_tensor * y2 = ggml_mul_mat(ctx, w2, s);
            ggml_set_name(y2, "y2");
            return ggml_add(ctx, y1, y2);
        }
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x);
        ggml_set_name(y2, "y2");
        return ggml_add(ctx, y1, y2);
    }
};

// GGML_OP_MUL_MAT_ID
struct test_mul_mat_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t m_v; // rows of as in memory, the experts of as are strided for m_v > m, no view for m_v == 0
    const bool ids_offset;
    const bool skip; // set some ids to a negative value

    std::string vars() override {
        return VARS_TO_STR11(type_a, type_b, n_mats, n_used, b, m, n, k, m_v, ids_offset, skip);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) && backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            int64_t m_v = 0, bool ids_offset = false, bool skip = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), m_v(m_v), ids_offset(ids_offset), skip(skip) {
            GGML_ASSERT(n_used <= n_mats);
            GGML_ASSERT(m_v == 0 || m_v > m);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m_v == 0 ? m : m_v, n_mats);
        if (m_v != 0) {
            as = ggml_view_3d(ctx, as, k, m, n_mats, as->nb[1], as->nb[2], 0);
        }
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats + int(ids_offset), n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats || ids_offset) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], ids_offset ? sizeof(int32_t) : 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
    }
};

// GGML_OP_MUL_MAT_ID + GGML_OP_ADD or GGML_OP_MUL
struct test_mul_mat_id_fusion : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const uint32_t o; // number of outputs
    const bool mul;

    std::string vars() override {
        return VARS_TO_STR10(type_a, type_b, n_mats, n_used, b, m, n, k, o, mul);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id_fusion(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32, uint32_t o = 1, bool mul = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), o(o), mul(mul) {
            GGML_ASSERT(n_used <= n_mats);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
        ggml_set_name(out, "out");

        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * a2 = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
            ggml_tensor * out2 = ggml_mul_mat_id(ctx, a2, b, ids);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        if (mul) {
            std::array<int64_t, 4> ne { 1, out->ne[1], out->ne[2], out->ne[3] };
            ne[0] = 1;
            ggml_tensor * m = ggml_new_tensor(ctx, out->type, 4, ne.data());
            out = ggml_mul(ctx, out, m);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats);
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_FUSION";
    }
};

// GGML_OP_OUT_PROD
struct test_out_prod : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs; // dims 3 and 4
    const std::array<int64_t, 2> nr; // repeat in dims 3 and 4
    const bool trans_b;

    std::string vars() override {
        return VARS_TO_STR8(type_a, type_b, m, n, k, bs, nr, trans_b);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_out_prod(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            bool trans_b = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), trans_b(trans_b) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, m, k, bs[0], bs[1]);
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (trans_b) {
            b = ggml_new_tensor_4d(ctx, type_b, k, n, bs[0]*nr[0], bs[1]*nr[1]);
            b = ggml_transpose(ctx, b);
        } else {
            b = ggml_new_tensor_4d(ctx, type_b, n, k, bs[0]*nr[0], bs[1]*nr[1]);
        }
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_out_prod(ctx, a, b);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SQR
struct test_sqr : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sqr(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sqr(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 0.1f * 0.25f*ne[0]*ne[1]*ne[2]*ne[3]; // 10% of expected value of sum.
    }
};

// GGML_OP_SQRT
struct test_sqrt : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sqrt(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 3, 3, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sqrt(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // fill with positive values
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, 50.0f, 100.0f);
        }
    }

    float grad_eps() override {
        return 20.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_LOG
struct test_log : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_log(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_log(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // log(1) == 0, cluster values there to keep the sum low for better precision in the backward pass:
            init_tensor_uniform(t, 0.9f, 1.1f);
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_SIN
struct test_sin : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sin(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sin(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -6.5f, 6.5f); // Covers interval [-2*pi, 2*pi].
        }
    }

    double max_maa_err() override {
        return 1e-3;
    }

    float grad_eps() override {
        return 0.2f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_COS
struct test_cos : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_cos(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_cos(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -6.5f, 6.5f); // Covers interval [-2*pi, 2*pi].
        }
    }

    double max_maa_err() override {
        return 1e-3;
    }

    float grad_eps() override {
        return 0.2f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CLAMP
struct test_clamp : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float min;
    float max;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, min, max);
    }

    test_clamp(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            float min = -0.5f, float max = 0.5f)
        : type(type), ne(ne), min(min), max(max) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_clamp(ctx, a, min, max);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 1e-2f;
    }

    std::vector<float> grad_expect() override {
        return {0.0f, 1.0f};
    }
};

// GGML_OP_FLOOR
struct test_floor : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_floor(ggml_type type = GGML_TYPE_F32,
               std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_floor(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_CEIL
struct test_ceil : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_ceil(ggml_type type = GGML_TYPE_F32,
              std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_ceil(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_ROUND
struct test_round : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_round(ggml_type type = GGML_TYPE_F32,
               std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_round(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_TRUNC
struct test_trunc : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_trunc(ggml_type type = GGML_TYPE_F32,
               std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_trunc(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_DIAG_MASK_INF
struct test_diag_mask_inf : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int n_past;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, n_past);
    }

    test_diag_mask_inf(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 3, 2},
            int n_past = 5)
        : type(type), ne(ne), n_past(n_past) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_diag_mask_inf(ctx, a, n_past);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SOFT_MAX
struct test_soft_max : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool mask;
    const bool sinks;
    const ggml_type m_prec;
    const std::array<int64_t, 2> nr23; // broadcast only dims 2 and 3
    const float scale;
    const float max_bias;
    const bool inplace;

    std::string vars() override {
        return VARS_TO_STR9(type, ne, mask, sinks, m_prec, nr23, scale, max_bias, inplace);
    }

    // the 1024 test with bias occasionally fails:
    // SOFT_MAX(type=f32,ne=[1024,16,1,1],mask=1,scale=1.000000,max_bias=8.000000): [SOFT_MAX] NMSE = 0.000000103 > 0.000000100 FAIL
    virtual double max_nmse_err() override {
        return 1e-6;
    }

    test_soft_max(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool mask = false,
            bool sinks = false,
            ggml_type m_prec = GGML_TYPE_F32,
            std::array<int64_t, 2> nr23 = {1, 1},
            float scale = 1.0f,
            float max_bias = 0.0f,
            bool inplace = false)
        : type(type), ne(ne), mask(mask), sinks(sinks), m_prec(m_prec), nr23(nr23), scale(scale), max_bias(max_bias), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * mask = nullptr;
        if (this->mask) {
            mask = ggml_new_tensor_4d(ctx, m_prec, ne[0], ne[1], ne[2], ne[3]);
            ggml_set_name(mask, "mask");
        }

        ggml_tensor * sinks = nullptr;
        if (this->sinks) {
            sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[2]*nr23[0]);
            ggml_set_name(sinks, "sinks");
        }

        ggml_tensor * out;
        if (inplace) {
            out = ggml_soft_max_ext_inplace(ctx, a, mask, scale, max_bias);
        } else {
            out = ggml_soft_max_ext(ctx, a, mask, scale, max_bias);
        }
        ggml_soft_max_add_sinks(out, sinks);
        ggml_set_name(out, "out");

        return out;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_SOFT_MAX_BACK
struct test_soft_max_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float scale;
    const float max_bias;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, scale, max_bias);
    }

    test_soft_max_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            float scale = 1.0f,
            float max_bias = 0.0f)
        : type(type), ne(ne), scale(scale), max_bias(max_bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_soft_max_ext_back(ctx, a, b, scale, max_bias);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ROPE + GGML_OP_ROPE_BACK
struct test_rope : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int n_dims;
    int mode;
    int n_ctx; // used to generate positions
    float fs; // freq_scale
    float ef; // ext_factor
    float af; // attn_factor
    bool ff;
    int v; // view (1 : non-contiguous a)
    bool forward;
    bool inplace;
    int n_offs; // offset of the rotated dims window, set via ggml_rope_set_offset()

    std::string vars() override {
        // forward can be inferred from the op, does not need to be printed
        return VARS_TO_STR12(type, ne_a, n_dims, mode, n_ctx, fs, ef, af, ff, v, inplace, n_offs);
    }

    test_rope(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 3, 1},
            int n_dims = 10, int mode = GGML_ROPE_TYPE_NORMAL, int n_ctx = 512, float fs = 1.0f,
            float ef = 0.0f, float af = 0.0f, bool ff = false, int v = 0, bool forward = true, bool inplace = false,
            int n_offs = 0)
        : type(type), ne_a(ne_a), n_dims(n_dims), mode(mode), n_ctx(n_ctx), fs(fs), ef(ef), af(af), ff(ff), v(v), forward(forward), inplace(inplace), n_offs(n_offs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 2; ne[1] *= 4; ne[2] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else if (v == 2) {
            // second-half slice along dim 0 (mimics build_rope_2d in clip.cpp).
            // The non-zero view offset (ne_a[0] * elem_size) often produces a
            // non-aligned buffer offset, which exercises backends' alignment paths.
            auto ne = ne_a; ne[0] *= 2;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3],
                             a->nb[1], a->nb[2], a->nb[3],
                             ne_a[0] * ggml_element_size(a));
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");
        }

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        ggml_tensor * freq = nullptr;
        if (ff) {
            freq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2);
            ggml_set_name(freq, "freq");
        }

        ggml_tensor * out;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims/2, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims/2, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                }
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                }
            }
        } else {
            if (forward) {
                if (inplace) {
                    out = ggml_rope_ext_inplace(ctx, a, pos, freq, n_dims, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                } else {
                    out = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                }
            } else {
                out = ggml_rope_ext_back(ctx, a, pos, freq, n_dims, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
            }
        }
        if (n_offs != 0) {
            out = ggml_rope_set_offset(out, n_offs);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // pos
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = rand() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, num_pos_ids * sizeof(int));
            } else {
                if (t->ne[0] == n_dims/2) {
                    // frequency factors in the range [0.9f, 1.1f]
                    init_tensor_uniform(t, 0.9f, 1.1f);
                } else {
                    init_tensor_uniform(t);
                }
            }
        }
    }

    double max_maa_err() override {
        return 1e-3;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_POOL2D
struct test_pool2d : public test_case {
    enum ggml_op_pool pool_type;
    const ggml_type type_input;
    const std::array<int64_t, 4> ne_input;
    // kernel size
    const int k0;
    const int k1;
    // stride
    const int s0;
    const int s1;
    // padding
    const int p0;
    const int p1;

    std::string vars() override {
        return VARS_TO_STR9(pool_type, type_input, ne_input, k0, k1, s0, s1, p0, p1);
    }

    test_pool2d(ggml_op_pool pool_type = GGML_OP_POOL_AVG,
            ggml_type type_input = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_input = {10, 10, 3, 1}, // [input_width, input_height, input_channels, 1]
            int k0 = 3, int k1 = 3,
            int s0 = 1, int s1 = 1,
            int p0 = 1, int p1 = 1)
        : pool_type(pool_type), type_input(type_input), ne_input(ne_input), k0(k0), k1(k1), s0(s0), s1(s1), p0(p0), p1(p1) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        ggml_tensor * out = ggml_pool_2d(ctx, input, pool_type, k0, k1, s0, s1, p0, p1);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_POOL1D
struct test_pool1d : public test_case {
    enum ggml_op_pool pool_type;
    const ggml_type type_input;
    const std::array<int64_t, 4> ne_input;
    const int k0;
    const int s0;
    const int p0;

    std::string vars() override {
        return VARS_TO_STR6(pool_type, type_input, ne_input, k0, s0, p0);
    }

    test_pool1d(ggml_op_pool pool_type = GGML_OP_POOL_AVG,
                ggml_type type_input = GGML_TYPE_F32,
                std::array<int64_t,4> ne_input = {10, 1, 1, 1},
                int k0 = 3, int s0 = 3, int p0 = 0)
        : pool_type(pool_type), type_input(type_input), ne_input(ne_input), k0(k0), s0(s0), p0(p0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        ggml_tensor * out = ggml_pool_1d(ctx, input, pool_type, k0, s0, p0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CONV_TRANSPOSE_1D
struct test_conv_transpose_1d : public test_case {
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;

    const int s0; // stride
    const int p0; // padding
    const int d0; // dilation

    std::string vars() override {
        return VARS_TO_STR5(ne_input, ne_kernel, s0, p0, d0);
    }

    test_conv_transpose_1d(std::array<int64_t, 4> ne_input = {197, 32, 1, 1}, // [input_width, input_channels, 1 /* assert in cpu kernel*/, 1 (should be batch)]
                           std::array<int64_t, 4> ne_kernel = {16, 32, 32, 1}, // [kernel_width, output_channels, input_channels, 1 (should be batch)]
                           int s0 = 1, int p0 = 0, int d0 = 1)
        : ne_input(ne_input), ne_kernel(ne_kernel), s0(s0), p0(p0), d0(d0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_transpose_1d(ctx, kernel, input, s0, p0, d0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_COL2IM_1D
struct test_col2im_1d : public test_case {
    const ggml_type type;
    const int64_t K;    // kernel size
    const int64_t OC;   // output channels
    const int64_t T_in; // input length (number of columns)
    const int s0;       // stride
    const int p0;       // padding cropped from both sides

    std::string vars() override {
        return VARS_TO_STR6(type, K, OC, T_in, s0, p0);
    }

    double max_nmse_err() override {
        return type == GGML_TYPE_F32 ? 1e-7 : 5e-4;
    }

    test_col2im_1d(ggml_type type = GGML_TYPE_F32,
            int64_t K = 4, int64_t OC = 3, int64_t T_in = 7,
            int s0 = 2, int p0 = 0)
        : type(type), K(K), OC(OC), T_in(T_in), s0(s0), p0(p0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cols = ggml_new_tensor_2d(ctx, type, K*OC, T_in);
        ggml_set_name(cols, "cols");

        ggml_tensor * out = ggml_col2im_1d(ctx, cols, s0, (int) OC, p0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CONV_TRANSPOSE_2D
struct test_conv_transpose_2d : public test_case {
    // Dimensions
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    const int stride;
    // Types
    const ggml_type kernel_type;

    std::string vars() override {
        return VARS_TO_STR4(kernel_type, ne_input, ne_kernel, stride);
    }

    double max_nmse_err() override {
        return 5e-4; // The default 1e-7 is too small for Vulkan.
    }

    test_conv_transpose_2d(
        std::array<int64_t, 4> ne_input = {10, 10, 3, 1}, // [input_width, input_height, input_channels, 1]
        std::array<int64_t, 4> ne_kernel = {3, 3, 3, 1}, // [kernel_width, kernel_height, input_channels, 1]
        int stride = 1,
        ggml_type kernel_type = GGML_TYPE_F16
    ) : ne_input(ne_input), ne_kernel(ne_kernel), stride(stride), kernel_type(kernel_type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, kernel_type, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_transpose_2d_p0(ctx, kernel, input, stride);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_IM2COL
struct test_im2col : public test_case {
    const ggml_type type_input;
    const ggml_type type_kernel;
    const ggml_type dst_type;
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    // stride
    const int s0;
    const int s1;
    // padding
    const int p0;
    const int p1;
    // dilation
    const int d0;
    const int d1;
    // mode
    const bool is_2D;

    std::string vars() override {
        return VARS_TO_STR12(type_input, type_kernel, dst_type, ne_input, ne_kernel, s0, s1, p0, p1, d0, d1, is_2D);
    }

    test_im2col(ggml_type type_input = GGML_TYPE_F32, ggml_type type_kernel = GGML_TYPE_F16, ggml_type dst_type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_input = {10, 10, 3, 1}, // [input_width, input_height, input_channels, 1]
            std::array<int64_t, 4> ne_kernel = {3, 3, 3, 1}, // [kernel_width, kernel_height, input_channels, 1]
            int s0 = 1, int s1 = 1,
            int p0 = 1, int p1 = 1,
            int d0 = 1, int d1 = 1,
            bool is_2D = true)
        : type_input(type_input), type_kernel(type_kernel), dst_type(dst_type), ne_input(ne_input), ne_kernel(ne_kernel), s0(s0), s1(s1), p0(p0), p1(p1), d0(d0), d1(d1), is_2D(is_2D) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_im2col(ctx, kernel, input, s0, s1, p0, p1, d0, d1, is_2D, dst_type);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_IM2COL_3D
struct test_im2col_3d : public test_case {
    const ggml_type type_input;
    const ggml_type type_kernel;
    const ggml_type dst_type;
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    // stride
    const int s0;
    const int s1;
    const int s2;
    // padding
    const int p0;
    const int p1;
    const int p2;
    // dilation
    const int d0;
    const int d1;
    const int d2;

    const int64_t IC;
    const bool v;

    std::string vars() override {
        return VARS_TO_STR16(type_input, type_kernel, dst_type, ne_input, ne_kernel, IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, v);
    }

    test_im2col_3d(ggml_type type_input = GGML_TYPE_F32, ggml_type type_kernel = GGML_TYPE_F16, ggml_type dst_type = GGML_TYPE_F32,
                std::array<int64_t, 4> ne_input = {10, 10, 10, 9}, // [OC*IC, KD, KH, KW]
                std::array<int64_t, 4> ne_kernel = {3, 3, 3, 1}, // [N*IC, ID, IH, IW]
                int64_t IC = 3,
                int s0 = 1, int s1 = 1, int s2 = 1,
                int p0 = 1, int p1 = 1, int p2 = 1,
                int d0 = 1, int d1 = 1, int d2 = 1,
                bool v = false)
        : type_input(type_input), type_kernel(type_kernel), dst_type(dst_type), ne_input(ne_input), ne_kernel(ne_kernel), s0(s0), s1(s1), s2(s2), p0(p0), p1(p1), p2(p2), d0(d0), d1(d1), d2(d2), IC(IC), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        if (v) {
            input = ggml_view_4d(ctx, input, ne_input[0] - 2, ne_input[1] - 2, ne_input[2] - 2, ne_input[3] - 2, input->nb[1], input->nb[2], input->nb[3], 0);
            ggml_set_name(input, "view_of_input");
        }

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_im2col_3d(ctx, kernel, input, IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, dst_type);
        ggml_set_name(out, "out");

        return out;
    }
};

// CONV_2D
struct test_conv_2d : public test_case {
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    const ggml_type              type_kernel;
    const int                    stride0;
    const int                    stride1;
    const int                    padding0;
    const int                    padding1;
    const int                    dilation0;
    const int                    dilation1;
    // Whether the inputs are contiguous in the channel dim or the width dim
    const bool                   cwhn;

    // If true, the direct CONV_2D will be used in the graph, otherwise it
    // uses ggml_conv_2d:
    // * if the program is called with -o CONV_2D_DIRECT_IMPL, the
    // CONV_2D graph will be built, while
    // * if the program is called with -o CONV_2D_INDIRECT_IMPL, the
    // IM2COL -> MUL_MM graph will be built.

    std::string vars() override {
        return VARS_TO_STR10(ne_input, ne_kernel, type_kernel, stride0, stride1, padding0, padding1, dilation0, dilation1, cwhn);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        // Just counting matmul costs:
        // KxCRS @ CRSxNPQ = KxNPQ --> KxNPQx(CRS+CRS-1) flops

        // Copied from ggml.c: int64_t ggml_calc_conv_output_size(int64_t ins, int64_t ks, int s, int p, int d)
        auto calc_conv_output_size = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
            return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
        };

        int64_t W    = ne_input[0];
        int64_t H    = ne_input[1];
        int64_t KW   = ne_kernel[0];
        int64_t KH   = ne_kernel[1];
        int64_t Cin  = ne_kernel[2];
        int64_t Cout = ne_kernel[3];
        int64_t N    = ne_input[3];
        int64_t OH   = calc_conv_output_size(H, KH, stride0, padding0, dilation0);
        int64_t OW   = calc_conv_output_size(W, KW, stride0, padding0, dilation0);

        int64_t K   = Cout;
        int64_t CRS = Cin * KH * KW;
        int64_t NPQ = N * OH * OW;

        return K * NPQ * (2 * CRS - 1);
    }

    test_conv_2d(std::array<int64_t, 4> ne_input  = { 64, 64, 16, 1 },
                 std::array<int64_t, 4> ne_kernel = { 3, 3, 1, 16 }, ggml_type type_kernel = GGML_TYPE_F32, int stride0 = 1,
                 int stride1 = 1, int padding0 = 0, int padding1 = 0, int dilation0 = 1, int dilation1 = 1, bool cwhn = false) :
        ne_input(ne_input),
        ne_kernel(ne_kernel),
        type_kernel(type_kernel),
        stride0(stride0),
        stride1(stride1),
        padding0(padding0),
        padding1(padding1),
        dilation0(dilation0),
        dilation1(dilation1),
        cwhn(cwhn) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        if (cwhn) {
            // change memory layout to channel-most-contiguous (CWHN),
            // then permute it back so NE matches the original input
            input  = ggml_cont(ctx, ggml_permute(ctx, input, 1, 2, 0, 3));
            input  = ggml_permute(ctx, input, 2, 0, 1, 3);
            kernel = ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0));
            kernel = ggml_permute(ctx, kernel, 3, 2, 0, 1);
        }

        ggml_tensor * out =
            ggml_conv_2d_direct(ctx, kernel, input, stride0, stride1, padding0, padding1, dilation0, dilation1);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONV_2D_DW
struct test_conv_2d_dw : public test_case {
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    const ggml_type type_kernel;
    const int stride;
    const int padding;
    const int dilation;
    const bool cwhn;

    std::string vars() override {
        return VARS_TO_STR7(ne_input, ne_kernel, type_kernel, stride, padding, dilation, cwhn);
    }

    test_conv_2d_dw(
            std::array<int64_t, 4> ne_input = {64, 64, 16, 1},
            std::array<int64_t, 4> ne_kernel = {3, 3, 1, 16},
            ggml_type type_kernel = GGML_TYPE_F32,
            int stride = 1, int padding = 0, int dilation = 1, bool cwhn = false)
        : ne_input(ne_input), ne_kernel(ne_kernel), type_kernel(type_kernel), stride(stride), padding(padding), dilation(dilation), cwhn(cwhn) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        if (cwhn) {
            // change memory layout to channel-most-contiguous (CWHN),
            // then permute it back so NE matches the original input
            input = ggml_cont(ctx, ggml_permute(ctx, input, 1, 2, 0, 3));
            input = ggml_permute(ctx, input, 2, 0, 1, 3);
            kernel = ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0));
            kernel = ggml_permute(ctx, kernel, 3, 2, 0, 1);
        }

        ggml_tensor * out = ggml_conv_2d_dw_direct(
            ctx, kernel, input,
            stride, stride, padding, padding, dilation, dilation);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONV_3D
struct test_conv_3d : public test_case {
    // Logical 5D dimensions
    const int64_t N, IC, ID, IH, IW;
    const int64_t OC, KD, KH, KW;
    // Conv params
    const int s0, s1, s2;
    const int p0, p1, p2;
    const int d0, d1, d2;
    // Types
    const ggml_type type_kernel;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CONV_3D";
    }

    std::string vars() override {
        return VARS_TO_STR11(N, IC, ID, IH, IW, OC, KD, KH, KW, s0, s1) + "," +
               VARS_TO_STR8(s2, p0, p1, p2, d0, d1, d2, type_kernel);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        auto calc_conv_output_size = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
            return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
        };
        const int64_t OD = calc_conv_output_size(ID, KD, s2, p2, d2);
        const int64_t OH = calc_conv_output_size(IH, KH, s1, p1, d1);
        const int64_t OW = calc_conv_output_size(IW, KW, s0, p0, d0);

        return (uint64_t)N * OC * OD * OH * OW * (2 * IC * KD * KH * KW - 1);
    }

    test_conv_3d(
        int64_t N, int64_t IC, int64_t ID, int64_t IH, int64_t IW,
        int64_t OC, int64_t KD, int64_t KH, int64_t KW,
        int s0, int s1, int s2,
        int p0, int p1, int p2,
        int d0, int d1, int d2,
        ggml_type type_kernel
    ) : N(N), IC(IC), ID(ID), IH(IH), IW(IW),
        OC(OC), KD(KD), KH(KH), KW(KW),
        s0(s0), s1(s1), s2(s2),
        p0(p0), p1(p1), p2(p2),
        d0(d0), d1(d1), d2(d2),
        type_kernel(type_kernel) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // GGML input tensor is packed as [W, H, D, C*N]
        const int64_t ne_input[] = {IW, IH, ID, IC * N};
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input);
        ggml_set_name(input, "input");

        // GGML kernel tensor is packed as [KW, KH, KD, IC*OC]
        const int64_t ne_kernel[] = {KW, KH, KD, IC * OC};
        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel);
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_3d_direct(ctx, kernel, input, s0, s1, s2, p0, p1, p2, d0, d1, d2, (int)IC, (int)N, (int)OC);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONCAT
struct test_concat : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int64_t ne_b_d;
    const int dim;
    const int v; // view (1 << 4: transpose b dimensions 0/1, 1 << 0: non-cont a (first 3 dim), 1 << 1: non-cont b (first 3 dim), 1 << 2: non-cont a (last 2 dim), 1 << 3: non-cont b (last 2 dim))

    double max_nmse_err() override { return 0.0; }

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, ne_b_d, dim, v);
    }

    test_concat(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 5, 5},
            int64_t ne_b_d = 5,
            int dim = 2, int v = 0)
        : type(type), ne_a(ne_a), ne_b_d(ne_b_d), dim(dim), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto ne_b = ne_a;
        ne_b[dim] = ne_b_d;
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 2; ne[1] *= 4; ne[2] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else if (v & 4) {
            auto ne = ne_a; ne[2] *= 2; ne[3] *= 4;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_name(a, "a");
        }
        ggml_tensor * b;
        if (v & 16) {
            b = ggml_new_tensor_4d(ctx, type, ne_b[1], ne_b[0], ne_b[2], ne_b[3]);
            b = ggml_permute(ctx, b, 1, 0, 2, 3);
            ggml_set_name(b, "transposed_b");
        } else if (v & 2) {
            auto ne = ne_b; ne[0] *= 3; ne[1] *= 2; ne[2] *= 4;
            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_b[0], ne_b[1], ne_b[2], ne_b[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(b, "view_of_b");
        } else if (v & 8) {
            auto ne = ne_b; ne[2] *= 3; ne[3] *= 2;
            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_b[0], ne_b[1], ne_b[2], ne_b[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(b, "view_of_b");
        } else {
            b = ggml_new_tensor(ctx, type, 4, ne_b.data());
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_concat(ctx, a, b, dim);
        ggml_set_name(out, "out");

        return out;
    }
};

struct test_rms_silu_projection : public test_case {
    const int64_t cols, tokens;
    const int mode;
    test_rms_silu_projection(int64_t cols, int64_t tokens, int mode) : cols(cols), tokens(tokens), mode(mode) {}
    std::string vars() override { return "rms_silu_projection," + VARS_TO_STR3(cols, tokens, mode); }
    bool run_whole_graph() override { return true; }
    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            if (name != "norm_input" && name != "norm_weight" && name != "projection_input" && name != "projection_weight") {
                continue;
            }
            if ((name == "norm_input" || name == "norm_weight") && mode != 6 && mode != 12) {
                continue;
            }
            std::vector<float> data(ggml_nelements(t));
            for (size_t i = 0; i < data.size(); ++i) {
                // Unit Q8 scales keep this fusion oracle independent of matmul dequantization rounding.
                data[i] = name == "projection_weight" ? (i%32 == 0 ? 127.0f : float(int((i*17)%255) - 127)) :
                    ((i*13 + i/7)%3 == 0 ? -1.0f : 1.0f);
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                std::vector<uint8_t> packed(ggml_nbytes(t));
                ggml_quantize_chunk(t->type, data.data(), packed.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
                ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
            }
        }
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, mode == 1 ? 2*cols : cols, 4, tokens);
        ggml_set_name(x, "norm_input");
        if (mode == 1) {
            x = ggml_view_3d(ctx, x, cols, 4, tokens, x->nb[1], x->nb[2], 0);
        }
        ggml_tensor * norm = ggml_rms_norm(ctx, x, mode == 6 || mode == 12 ? 0.0f : 1e-6f);
        if (mode == 7) {
            ggml_set_output(norm);
        }
        ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 3 ? 1 : cols, mode == 11 ? 4 : 1);
        ggml_set_name(weight, "norm_weight");
        ggml_tensor * weighted = ggml_mul(ctx, norm, weight);
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, tokens);
        ggml_set_name(input, "projection_input");
        if (mode == 6 || mode == 12) {
            input = ggml_view_2d(ctx, weighted, 256, tokens, mode == 12 ? 256*sizeof(float) : weighted->nb[2], 0);
        }
        ggml_tensor * matrix = ggml_new_tensor_2d(ctx, mode == 10 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0, 256, cols*4);
        ggml_set_name(matrix, "projection_weight");
        ggml_tensor * projection = ggml_mul_mat(ctx, matrix, input);
        if (mode == 10) {
            ggml_mul_mat_set_prec(projection, GGML_PREC_F32);
        }
        if (mode == 8) {
            ggml_set_output(projection);
        }
        ggml_tensor * gate = ggml_reshape_3d(ctx, projection, cols, 4, tokens);
        ggml_tensor * activation = mode == 9 ? ggml_sigmoid(ctx, gate) : ggml_silu(ctx, gate);
        ggml_tensor * out = mode == 5 ? ggml_mul_inplace(ctx, weighted, activation) : ggml_mul(ctx, weighted, activation);
        if (mode == 2 || mode == 7) {
            out = ggml_add(ctx, out, norm);
        }
        if (mode == 4) {
            out = ggml_add(ctx, out, weighted);
        }
        if (mode == 8) {
            out = ggml_add(ctx, out, gate);
        }
        return out;
    }
};

// GB10 prefill activation-format fusions (ggml-cuda pf_fusion_counters), each checked as fused minus master's unfused
// chain on identical inputs with max |diff| = 0 and a required fusion count. The unfused twin reads its own `cont`
// copies of the activations and marks the intermediates that the fusions consume as outputs, so none of them applies.
// Not supported off GB10 or with the fused Q4_K/Q6_K GEMM disabled.
static const char * pf_fusion_unsupported(ggml_backend_t backend) {
    return cuda_kq_route_counter(backend, "gb10") == 1 && cuda_kq_route_counter(backend, "kqf16_on") == 1 ? nullptr :
        "needs the GB10 fused Q4_K/Q6_K GEMM";
}

struct test_pf_fusion_exact : public test_case {
    double max_nmse_err() override { return 0.0; }
    double err(const float * a, const float * b, size_t n) override {
        double e = 0.0;
        for (size_t i = 0; i < n; i++) {
            const double d = std::fabs((double) a[i] - (double) b[i]);
            e = std::isnan(d) ? INFINITY : std::max(e, d);
        }
        return e;
    }
    bool run_whole_graph() override { return true; }
    const char * unsupported_reason(ggml_backend_t backend) override { return pf_fusion_unsupported(backend); }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }
};

// Two MUL_MATs on one f32 activation (q/k/v, gate/up, qkv/z) convert it to f16 once: the second one reads the first
// one's image (f16_shared_hit). Two such activations in one graph, so a reader served a stale image of the other fails.
struct test_pf_shared_f16 : public test_pf_fusion_exact {
    const int64_t n, k, t;
    test_pf_shared_f16(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}
    std::string vars() override { return "pf_shared_f16," + VARS_TO_STR3(n, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "f16_shared_hit", 2 }; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_tensor * out = nullptr;
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
            ggml_tensor * a = ggml_sub(ctx, ggml_mul_mat(ctx, wa, x), ggml_mul_mat(ctx, wa, ggml_cont(ctx, x)));
            ggml_tensor * b = ggml_sub(ctx, ggml_mul_mat(ctx, wb, x), ggml_mul_mat(ctx, wb, ggml_cont(ctx, x)));
            ggml_tensor * ab = ggml_concat(ctx, a, b, 1);
            out = out ? ggml_concat(ctx, out, ab, 1) : ab;
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// ADD + RMS_NORM + MUL feeding two f16-GEMM MUL_MATs writes their shared f16 input image itself (f16_norm_emit).
struct test_pf_norm_f16 : public test_pf_fusion_exact {
    const int64_t n, k, t;
    test_pf_norm_f16(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}
    std::string vars() override { return "pf_norm_f16," + VARS_TO_STR3(n, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "f16_norm_emit", 1 }; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_tensor * r = ggml_add(ctx, a, b);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, r, 1e-6f), w);
        ggml_tensor * ya = ggml_mul_mat(ctx, wa, x);
        ggml_tensor * yb = ggml_mul_mat(ctx, wb, x);
        ggml_tensor * ya2 = ggml_mul_mat(ctx, wa, ggml_cont(ctx, x));
        ggml_tensor * yb2 = ggml_mul_mat(ctx, wb, ggml_cont(ctx, x));
        ggml_tensor * out = ggml_concat(ctx, ggml_sub(ctx, ya, ya2), ggml_sub(ctx, yb, yb2), 1);
        ggml_set_name(out, "out");
        return out;
    }
};

// Q8_0 counterpart on the SoA GEMM (GB10): ADD + RMS_NORM + MUL writes the SoA X image of its output, read by two
// plain SoA GEMMs that are not adjacent (ffn = false: both read the cached image, soa_x_hit = 2) or by the SoA FFN arm
// (ffn = true, soa_ffn_x_hit). t = 2044 (actual-server's last prompt chunk) pads the image to 2048 rows; batches above one
// 2048-token slice keep the quantizer.
struct test_pf_norm_soa : public test_pf_fusion_exact {
    const int64_t n, k, t;
    const bool ffn;
    test_pf_norm_soa(int64_t n, int64_t k, int64_t t, bool ffn) : n(n), k(k), t(t), ffn(ffn) {}
    std::string vars() override { return "pf_norm_soa," + VARS_TO_STR4(n, k, t, ffn); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override {
        return ffn ? std::pair<const char *, int64_t>{ "soa_ffn_x_hit", 1 } : std::pair<const char *, int64_t>{ "soa_x_hit", 2 };
    }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_kq_route_counter(backend, "gb10") == 1 && soa_gemm_expected(backend, n, k, t) == 1 ? nullptr :
            "needs the GB10 Q8_0 SoA GEMM";
    }
    bool use_weight_context() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n, k);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f), w);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * xi = c == 0 ? x : ggml_cont(ctx, x);
            ggml_tensor * ya = ggml_mul_mat(ctx, wa, xi);
            ggml_tensor * yb = ggml_mul_mat(ctx, wb, c == 0 ? x : ggml_cont(ctx, x));
            if (ffn) {
                ggml_tensor * h = ggml_swiglu_split(ctx, ya, yb);
                if (c == 1) {
                    ggml_set_output(h);
                }
                y[c] = ggml_mul_mat(ctx, wd, h);
            } else {
                y[c] = ggml_concat(ctx, ggml_scale(ctx, ya, 1.0f), yb, 1);
            }
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// GB10: an MMQ MUL_MAT (ns rows: 48 takes the fallback kernel, 1024 the plain one) on an activation whose fused norm
// already wrote the int8 GEMM X image for an earlier reader reads that image instead of quantizing the activation
// (mmq_x_hit). The twin reads a copy of the activation and quantizes it with quantize_mmq_q8_1, so a zero difference
// proves the tiles built from the image. t = 2044 pads the image to 2048 rows and leaves the last tile ragged.
struct test_pf_mmq_ximage : public test_pf_fusion_exact {
    const ggml_type type;
    const int64_t n, ns, k, t;
    test_pf_mmq_ximage(ggml_type type, int64_t n, int64_t ns, int64_t k, int64_t t) : type(type), n(n), ns(ns), k(k), t(t) {}
    std::string vars() override { return "pf_mmq_ximage," + VARS_TO_STR5(type, n, ns, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "mmq_x_hit", 1 }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        if (cuda_kq_route_counter(backend, "gb10") != 1 || cuda_fusion_counter(backend, "mmq_x_hit") < 0) {
            return "needs the GB10 int8 GEMM X image";
        }
        if (const char * env = getenv("GGML_CUDA_MMQ_XIMAGE"); env != nullptr && (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "false") == 0)) {
            return "GGML_CUDA_MMQ_XIMAGE is off";
        }
        if (type == GGML_TYPE_Q8_0) {
            return soa_gemm_expected(backend, n, k, t) == 1 ? nullptr : "needs the GB10 Q8_0 SoA GEMM";
        }
        return q4k_path_counter(backend, "gemm") >= 0 && t >= q4k_min_ne11() ? nullptr : "needs the GB10 int8 Q4_K GEMM";
    }
    bool use_weight_context() override { return type == GGML_TYPE_Q8_0; }
    ggml_tensor * build_graph(ggml_context * ctx) override { return build_graph(ctx, nullptr); }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_context * cw = ctx_weights != nullptr ? ctx_weights : ctx;
        ggml_tensor * wa = ggml_new_tensor_2d(cw, type, k, n);
        ggml_tensor * ws = ggml_new_tensor_2d(cw, type, k, ns);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f), w);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * ya = ggml_mul_mat(ctx, wa, c == 0 ? x : ggml_cont(ctx, x));
            ggml_tensor * ys = ggml_mul_mat(ctx, ws, c == 0 ? x : ggml_cont(ctx, x));
            y[c] = ggml_concat(ctx, ggml_scale(ctx, ya, 1.0f), ys, 0);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// GB10: an activation read first by a Q6_K weight (fused f16 GEMM) and then by Q4_K weights (int8 Q4_K GEMM, and a 48-row
// one on MMQ): the fused norm writes the f16 image and the int8 X image, so the Q4_K GEMM reads the cached X image
// (q4k_x_hit = 1; without the second image it would quantize the activation itself). The twin reads copies.
struct test_pf_norm_f16_q4k : public test_pf_fusion_exact {
    const int64_t n, k, t;
    test_pf_norm_f16_q4k(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}
    std::string vars() override { return "pf_norm_f16_q4k," + VARS_TO_STR3(n, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "q4k_x_hit", 1 }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_kq_route_counter(backend, "gb10") == 1 && cuda_kq_route_counter(backend, "kqf16_on") == 1 &&
            q4k_path_counter(backend, "gemm") >= 0 && t >= q4k_min_ne11() ? nullptr : "needs the GB10 f16 and int8 Q4_K GEMMs";
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * ws = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, 48);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f), w);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * ya = ggml_mul_mat(ctx, wa, c == 0 ? x : ggml_cont(ctx, x));
            ggml_tensor * yb = ggml_mul_mat(ctx, wb, c == 0 ? x : ggml_cont(ctx, x));
            ggml_tensor * ys = ggml_mul_mat(ctx, ws, c == 0 ? x : ggml_cont(ctx, x));
            y[c] = ggml_concat(ctx, ggml_concat(ctx, ggml_scale(ctx, ya, 1.0f), yb, 0), ys, 0);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// Q4_K counterpart on the int8 Q4_K GEMM (GB10): ADD + RMS_NORM + MUL writes the GEMM's X image with its block-sum plane,
// read by two plain int8 Q4_K GEMMs (ffn = false, q4k_x_hit = 2) or by the int8 Q4_K FFN arm (ffn = true, q4k_x_hit =
// 1). The unfused twin quantizes its own copies with quantize_row_q8_x_q4g, so a zero difference proves the emitted
// bytes. t = 2044 pads the image to 2048 rows.
struct test_pf_norm_q4k : public test_pf_fusion_exact {
    const int64_t n, k, t;
    const bool ffn;
    test_pf_norm_q4k(int64_t n, int64_t k, int64_t t, bool ffn) : n(n), k(k), t(t), ffn(ffn) {}
    std::string vars() override { return "pf_norm_q4k,q4k," + VARS_TO_STR4(n, k, t, ffn); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "q4k_x_hit", ffn ? 1 : 2 }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_kq_route_counter(backend, "gb10") == 1 && q4k_path_counter(backend, "gemm") >= 0 &&
            t >= q4k_min_ne11() ? nullptr : "needs the GB10 int8 Q4_K GEMM";
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n, k);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f), w);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * ya = ggml_mul_mat(ctx, wa, c == 0 ? x : ggml_cont(ctx, x));
            ggml_tensor * yb = ggml_mul_mat(ctx, wb, c == 0 ? x : ggml_cont(ctx, x));
            if (ffn) {
                ggml_tensor * h = ggml_swiglu_split(ctx, ya, yb);
                if (c == 1) {
                    ggml_set_output(h);
                }
                y[c] = ggml_mul_mat(ctx, wd, h);
            } else {
                y[c] = ggml_concat(ctx, ggml_scale(ctx, ya, 1.0f), yb, 1);
            }
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// The SoA FFN arm's X cache key (GB10): another activation's image with the same shape is live in the cache (two plain
// SoA GEMMs read x1, which stays alive until the end) when the FFN arm runs on x2, which no fused producer wrote. The arm
// must quantize x2; a key that accepts any live entry of the right shape reads x1's image and the difference to the
// unfused twin is not zero.
struct test_pf_soa_foreign_entry : public test_pf_fusion_exact {
    const int64_t n, k, t;
    test_pf_soa_foreign_entry(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}
    std::string vars() override { return "pf_soa_foreign_entry," + VARS_TO_STR3(n, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "soa_ffn_x_hit", 0 }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_kq_route_counter(backend, "gb10") == 1 && soa_gemm_expected(backend, n, k, t) == 1 ? nullptr :
            "needs the GB10 Q8_0 SoA GEMM";
    }
    bool use_weight_context() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, k);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, k);
        ggml_tensor * wg = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_tensor * wu = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n, k);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * xc = c == 0 ? x : ggml_cont(ctx, x);
            ggml_tensor * x1 = ggml_scale(ctx, xc, 0.5f);
            // the scale keeps the two x1 readers apart, so they run as plain SoA GEMMs (publish, then hit) and not as the
            // pair arm, which quantizes into its own scratch
            ggml_tensor * m = ggml_add(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, wa, x1), 1.0f), ggml_mul_mat(ctx, wb, x1));
            ggml_tensor * x2 = ggml_scale(ctx, xc, 2.0f);
            ggml_tensor * h = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, x2), ggml_mul_mat(ctx, wu, x2));
            if (c == 1) {
                ggml_set_output(h);
            }
            // x1 is read again last, so its memory (and the cached image of it) stays live across the FFN block
            y[c] = ggml_add(ctx, ggml_add(ctx, m, ggml_mul_mat(ctx, wd, h)), x1);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// Q4_K gate/up + swiglu + ffn_down: one GEMM writes ffn_down's f16 input (kqf16_glu), bit-identical to the four
// unfused nodes. gate_output: gate has a reader outside the chain, so the fusion must refuse. t picks the token
// tail; n_ff with a stream-K unfused plan must also refuse (expect_fused = 0).
struct test_kqf16_ffn_exact : public test_pf_fusion_exact {
    const ggml_type type_down;
    const int64_t n_embd, n_ff, t;
    const bool gate_output;
    const int64_t expect_fused;
    test_kqf16_ffn_exact(ggml_type type_down, int64_t n_embd, int64_t n_ff, int64_t t, bool gate_output, int64_t expect_fused)
        : type_down(type_down), n_embd(n_embd), n_ff(n_ff), t(t), gate_output(gate_output), expect_fused(expect_fused) {}
    std::string vars() override {
        return "kqf16_ffn," + VARS_TO_STR4(type_down, n_embd, n_ff, t) + "," + VARS_TO_STR2(gate_output, expect_fused);
    }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "kqf16_glu", expect_fused }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        // the int8 Q4_K FFN arm takes Q4_K gate/up blocks first; test-backend-ops-cuda-pf-q4k-off covers this one
        return q4k_path_counter(backend, "ffn") >= 0 ? "int8 Q4_K GEMM enabled" : pf_fusion_unsupported(backend);
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, type_down, n_ff, n_embd);
        ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
        if (gate_output) {
            ggml_set_output(gate);
        }
        ggml_tensor * y = ggml_mul_mat(ctx, w_down, ggml_swiglu_split(ctx, gate, ggml_mul_mat(ctx, w_up, x)));
        ggml_tensor * h2 = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w_gate, ggml_cont(ctx, x)),
                                             ggml_mul_mat(ctx, w_up, ggml_cont(ctx, x)));
        ggml_set_output(h2);
        ggml_tensor * out = ggml_sub(ctx, y, ggml_mul_mat(ctx, w_down, h2));
        ggml_set_name(out, "out");
        return out;
    }
};

// perf: the FFN block (gate, up, swiglu, ffn_down) fused (kqf16_glu on GB10) or with the swiglu output marked as an
// output so it runs unfused.
struct test_kqf16_ffn_block : public test_case {
    const ggml_type type_down;
    const int64_t n_embd, n_ff, t;
    const bool fused;
    test_kqf16_ffn_block(ggml_type type_down, int64_t n_embd, int64_t n_ff, int64_t t, bool fused)
        : type_down(type_down), n_embd(n_embd), n_ff(n_ff), t(t), fused(fused) {}
    std::string vars() override { return "kqf16_ffn_block," + VARS_TO_STR5(type_down, n_embd, n_ff, t, fused); }
    bool run_whole_graph() override { return true; }
    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return "MUL_MAT";
    }
    double max_nmse_err() override { return 5e-4; }
    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 3 * (uint64_t) n_embd * n_ff * t;
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, type_down, n_ff, n_embd);
        ggml_tensor * h = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w_gate, x), ggml_mul_mat(ctx, w_up, x));
        if (!fused) {
            ggml_set_output(h);
        }
        ggml_tensor * out = ggml_mul_mat(ctx, w_down, h);
        ggml_set_name(out, "out");
        return out;
    }
};

// RMS_NORM * w * silu(projection) with a K-quant projection on the fused f16 GEMM (rms_silu_projection).
struct test_rms_silu_projection_exact : public test_pf_fusion_exact {
    const ggml_type type_w;
    const int64_t t;
    test_rms_silu_projection_exact(ggml_type type_w, int64_t t) : type_w(type_w), t(t) {}
    std::string vars() override { return "rms_silu_projection_exact," + VARS_TO_STR2(type_w, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "rms_silu_projection", 1 }; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t cols = 128, heads = 4;
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, heads, t);
        ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, t);
        ggml_tensor * matrix = ggml_new_tensor_2d(ctx, type_w, 1024, cols * heads);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * weighted = ggml_mul(ctx, ggml_rms_norm(ctx, c == 0 ? x : ggml_cont(ctx, x), 1e-6f), weight);
            if (c == 1) {
                ggml_set_output(weighted);
            }
            ggml_tensor * gate = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, matrix, c == 0 ? input : ggml_cont(ctx, input)),
                                                 cols, heads, t);
            y[c] = ggml_mul(ctx, weighted, ggml_silu(ctx, gate));
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// General RMS_NORM * weight * sigmoid(gate) fusion, including the GDN output gate's 128-wide rows.
struct test_rms_sigmoid_gate_exact : public test_pf_fusion_exact {
    const int64_t cols;
    const int64_t tokens;
    const bool with_view;
    test_rms_sigmoid_gate_exact(int64_t cols, int64_t tokens, bool with_view = false) :
        cols(cols), tokens(tokens), with_view(with_view) {}
    std::string vars() override { return "rms_sigmoid_gate_exact," + VARS_TO_STR3(cols, tokens, with_view); }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_fusion_counter(backend, "rms_sigmoid_gate") >= 0 ? nullptr : "needs CUDA";
    }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "rms_sigmoid_gate", 1 }; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, 4, tokens);
        ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
        ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, 4, tokens);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * weighted = ggml_mul(ctx, ggml_rms_norm(ctx, c == 0 ? x : ggml_cont(ctx, x), 1e-6f), weight);
            if (c == 1) {
                ggml_set_output(weighted);
            }
            ggml_tensor * sigmoid = ggml_sigmoid(ctx, c == 0 ? gate : ggml_cont(ctx, gate));
            if (c == 0 && with_view) {
                sigmoid = ggml_view_3d(ctx, sigmoid, cols, 4, tokens, sigmoid->nb[1], sigmoid->nb[2], 0);
            }
            y[c] = ggml_mul(ctx, weighted, sigmoid);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// RMS_NORM * w * silu(projection) feeding one MUL_MAT through a RESHAPE (the GDN ssm_out input): the fused norm writes
// the reader's f16 image (Q4_K reader) or SoA X image (Q8_0 reader) and the reader skips its own conversion. The second
// chain is unfused (its norm output is a graph output), so the hit count must be exactly 1.
struct test_pf_silu_emit : public test_pf_fusion_exact {
    const ggml_type type_w;
    const int64_t t;
    test_pf_silu_emit(ggml_type type_w, int64_t t) : type_w(type_w), t(t) {}
    std::string vars() override { return "pf_silu_emit," + VARS_TO_STR2(type_w, t); }
    bool q4k = false;
    std::pair<const char *, int64_t> cuda_fusion_runs() override {
        // the int8 Q4_K image is emitted for one 2048-token slice only
        return { type_w == GGML_TYPE_Q8_0 ? "soa_x_hit" : q4k ? "q4k_x_hit" : "f16_shared_hit", q4k && t > 2048 ? 0 : 1 };
    }
    const char * unsupported_reason(ggml_backend_t backend) override {
        if (type_w == GGML_TYPE_Q8_0) {
            return cuda_kq_route_counter(backend, "gb10") == 1 && soa_gemm_expected(backend, 2048, 2048, t) == 1 ?
                nullptr : "needs the GB10 Q8_0 SoA GEMM";
        }
        q4k = q4k_path_counter(backend, "gemm") >= 0 && q4k_takes_batch(backend, t);
        return pf_fusion_unsupported(backend);
    }
    bool use_weight_context() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        const int64_t cols = 128, heads = 16;
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, heads, t);
        ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, t);
        ggml_tensor * matrix = ggml_new_tensor_2d(ctx_weights, type_w, 1024, cols * heads);
        ggml_tensor * w_out = ggml_new_tensor_2d(ctx_weights, type_w, cols * heads, 2048);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * weighted = ggml_mul(ctx, ggml_rms_norm(ctx, c == 0 ? x : ggml_cont(ctx, x), 1e-6f), weight);
            if (c == 1) {
                ggml_set_output(weighted);
            }
            ggml_tensor * gate = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, matrix, c == 0 ? input : ggml_cont(ctx, input)),
                                                 cols, heads, t);
            ggml_tensor * g = ggml_mul(ctx, weighted, ggml_silu(ctx, gate));
            y[c] = ggml_mul_mat(ctx, w_out, ggml_reshape_2d(ctx, g, cols * heads, t));
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_residual_rms_mul : public test_case {
    const int64_t cols, rows;
    const int mode;
    test_residual_rms_mul(int64_t cols, int64_t rows, int mode) : cols(cols), rows(rows), mode(mode) {}
    std::string vars() override { return "residual_rms," + VARS_TO_STR3(cols, rows, mode); }
    bool run_whole_graph() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 1 ? 2*cols : cols, rows);
        if (mode == 1) {
            x = ggml_view_2d(ctx, x, cols, rows, x->nb[1], 0);
        }
        ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        ggml_tensor * residual = mode == 4 ? ggml_add_inplace(ctx, x, y) : ggml_add(ctx, x, y);
        ggml_tensor * norm = ggml_rms_norm(ctx, residual, 1e-5f);
        if (mode == 6) {
            ggml_set_output(norm);
        }
        ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 2 ? 1 : cols, mode == 5 ? rows : 1);
        ggml_tensor * weighted = ggml_mul(ctx, norm, weight);
        ggml_tensor * result = ggml_add(ctx, weighted, residual);
        return mode == 3 ? ggml_add(ctx, result, norm) : result;
    }
};

struct test_q8_mmq_pair : public test_case {
    const int64_t m, n, k;
    const int mode;
    test_q8_mmq_pair(int64_t m, int64_t n, int64_t k, int mode) : m(m), n(n), k(k), mode(mode) {}
    std::string vars() override { return "q8_pair," + VARS_TO_STR4(m, n, k, mode); }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 2 ? 2*k : k, n);
        if (mode == 2) {
            input = ggml_view_2d(ctx, input, k, n, input->nb[1], 0);
        }
        ggml_tensor * other = mode == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n) : input;
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, mode == 3 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0, k, m);
        return ggml_add(ctx, ggml_mul_mat(ctx, w1, input), ggml_mul_mat(ctx, w2, other));
    }
};

struct test_q8_swiglu_mmq : public test_case {
    const int64_t m, n, k;
    const int mode;
    const ggml_type type_w;

    test_q8_swiglu_mmq(int64_t m, int64_t n, int64_t k, int mode, ggml_type type_w = GGML_TYPE_Q8_0)
        : m(m), n(n), k(k), mode(mode), type_w(type_w) {}

    std::string vars() override { return "q8_glu," + VARS_TO_STR5(m, n, k, mode, type_w); }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x;
        if (mode == 1 || mode == 2) {
            ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*k, n);
            x = ggml_glu(ctx, input, GGML_GLU_OP_SWIGLU, mode == 2);
        } else {
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 4 ? 2*k : k, n);
            ggml_tensor * up = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            if (mode == 4) {
                gate = ggml_view_2d(ctx, gate, k, n, gate->nb[1], 0);
            }
            x = ggml_swiglu_split(ctx, gate, up);
        }
        ggml_tensor * weight = ggml_new_tensor_2d(ctx, type_w, k, m);
        ggml_tensor * out = ggml_mul_mat(ctx, weight, x);
        if (mode == 3) {
            ggml_tensor * weight2 = ggml_new_tensor_2d(ctx, type_w, k, m);
            out = ggml_add(ctx, out, ggml_mul_mat(ctx, weight2, x));
        }
        return out;
    }
};

// GGML_OP_ARGSORT
struct test_argsort : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    ggml_sort_order order;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, order);
    }

    test_argsort(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {16, 10, 10, 10},
            ggml_sort_order order = GGML_SORT_ORDER_ASC)
        : type(type), ne(ne), order(order) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_argsort(ctx, a, order);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // indices
                std::vector<int> data(ggml_nelements(t));
                for (int i = 0; i < ggml_nelements(t); i++) {
                    data[i] = rand();
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), 0, ne[0]*ne[1]*ne[2]*ne[3] * sizeof(int));
            } else if (t->type == GGML_TYPE_F32) {
                // initialize with unique values to avoid ties
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<float> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
                }
            } else {
                GGML_ABORT("fatal error");
            }
        }
    }
};

// GGML_OP_TOP_K
struct test_top_k : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int k;
    const bool ties;
    ggml_tensor * input {};

    std::string vars() override {
        return VARS_TO_STR4(type, ne, k, ties);
    }

    test_top_k(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {16, 10, 10, 10},
            int k = 4, bool ties = false)
        : type(type), ne(ne), k(k), ties(ties) {}

    double max_err() override {
        return 0.0;
    }

    // When there are ties, only validate the final result.
    // The logic in err can't handle the sentinel tensors.
    bool run_whole_graph() override { return ties; }

    double err(const float * a, const float * b, size_t n) override {
        // When there are no ties, we expect the exact same set of indices,
        // but possibly in a different order. When there are ties, the indices
        // can be different but the input values they correspond to should be
        // the same. The logic for ties could work for non-ties, but only for
        // the output tensor, not for the sentinel tensors.
        if (ties) {
            std::vector<float> src(ggml_nelements(input));

            ggml_backend_tensor_get(input, src.data(), 0, ggml_nelements(input) * ggml_type_size(type));

            double diff = 0.0f;

            GGML_ASSERT(n == (size_t)(ggml_nrows(input) * k));
            int64_t cols = input->ne[0];
            std::vector<int32_t> ia(k);
            std::vector<int32_t> ib(k);
            std::vector<float> asrc(k);
            std::vector<float> bsrc(k);
            for (int64_t r = 0; r < ggml_nrows(input); r++) {
                // Convert indices for the row back to integer
                for (int64_t c = 0; c < k; c++) {
                    ia[c] = (int32_t)a[r * k + c];
                    ib[c] = (int32_t)b[r * k + c];
                }
                // The src values for each row should match.
                for (int64_t c = 0; c < k; c++) {
                    asrc[c] = src[r * cols + ia[c]];
                    bsrc[c] = src[r * cols + ib[c]];
                }
                diff += jdst(asrc.data(), bsrc.data(), k);
                // There should be no duplicate indices
                std::sort(ia.begin(), ia.end());
                std::sort(ib.begin(), ib.end());
                if (std::adjacent_find(ia.begin(), ia.end()) != ia.end()) {
                    diff += 1;
                }
                if (std::adjacent_find(ib.begin(), ib.end()) != ib.end()) {
                    diff += 1;
                }
            }
            return diff;
        } else {
            std::vector<int32_t> ia(n);
            std::vector<int32_t> ib(n);

            double diff = 0.0f;

            for (size_t i = 0; i < n; i++) {
                ia[i] = (int32_t) a[i];
                ib[i] = (int32_t) b[i];

                // penalize the result if the data is not integer valued
                diff += std::fabs(a[i] - ia[i]);
                diff += std::fabs(b[i] - ib[i]);
            }

            return diff + jdst(ia.data(), ib.data(), n);
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        // Save 'a' for err()
        input = a;

        ggml_tensor * out = ggml_top_k(ctx, a, k);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            int tie_denom = std::max(1, std::min(10, k / 2));
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                std::vector<float> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    if (ties) {
                        // integer division to introduce duplicates
                        data[i] = i / tie_denom;
                    } else {
                        data[i] = i;
                    }
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
            }
        }
    }
};

enum MoeGatingFunc {
    GATING_FUNC_SOFTMAX,
    GATING_FUNC_SIGMOID,
    GATING_FUNC_SOFTMAX_WEIGHT,
    GATING_FUNC_SQRT_SOFTPLUS,
};

struct test_topk_moe : public test_case {
    const std::array<int64_t, 4> ne;
    const int n_expert_used;
    const bool with_norm;
    const bool bias_probs;
    const MoeGatingFunc gating_func;
    const float scale_w;
    ggml_tensor * weights {};
    ggml_tensor * selected_experts {};

    test_topk_moe(std::array<int64_t, 4> ne              = { 10, 5, 1, 1 },
                  int                    n_expert_used   = 1,
                  bool                   with_norm       = false,
                  bool                   bias_probs      = false,
                  MoeGatingFunc          gating_func     = GATING_FUNC_SOFTMAX,
                  float                  scale_w         = 0.0f) :
        ne(ne),
        n_expert_used(n_expert_used),
        with_norm(with_norm),
        bias_probs(bias_probs),
        gating_func(gating_func),
        scale_w(scale_w) {
        GGML_ASSERT(n_expert_used <= ne[0]);
    }

    std::string vars() override { return VARS_TO_STR6(ne, n_expert_used, with_norm, bias_probs, gating_func, scale_w); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "TOPK_MOE";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int n_expert = ne[0];
        const int n_tokens = ne[1];

        ggml_tensor * logits = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * probs            =
            (gating_func == GATING_FUNC_SOFTMAX) ? ggml_soft_max(ctx, logits) :
            (gating_func == GATING_FUNC_SIGMOID) ? ggml_sigmoid(ctx, logits) :
            (gating_func == GATING_FUNC_SQRT_SOFTPLUS) ? ggml_sqrt(ctx, ggml_softplus(ctx, logits)) : logits;
        ggml_set_name(probs, "probs");

        ggml_tensor * selection_probs = probs;
        if (bias_probs) {
            ggml_tensor * exp_probs_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
            ggml_set_name(exp_probs_b, "exp_probs_b");
            selection_probs = ggml_add(ctx, probs, exp_probs_b);
            ggml_set_name(selection_probs, "selection_probs");
        }

        selected_experts = ggml_argsort_top_k(ctx, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        ggml_set_name(selected_experts, "selected_experts");

        weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), selected_experts); // [1, n_expert_used, n_tokens]
        ggml_set_name(weights, "weights");

        if (gating_func == GATING_FUNC_SOFTMAX_WEIGHT) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            weights = ggml_soft_max(ctx, weights);  // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (with_norm) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights); // [1, n_tokens]
            ggml_set_name(weights_sum, "weights_sum");

            weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5, INFINITY);
            weights = ggml_div(ctx, weights, weights_sum); // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (scale_w) {
            weights = ggml_scale(ctx, weights, scale_w);
        }

        ggml_set_name(weights, "weights");
        return weights;
    }
    // Verify two outputs
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { selected_experts, weights }; }

    // allow output in arbitrary order
    double err(const float * a, const float * b, size_t n) override {
        std::vector<float> a2(n);
        std::vector<float> b2(n);
        for (size_t i = 0; i < n; ++i) {
            a2[i] = a[i];
            b2[i] = b[i];
        }
        std::sort(a2.begin(), a2.end());
        std::sort(b2.begin(), b2.end());
        return nmse(a2.data(), b2.data(), n);
    }
};

// mul_mat with src1 in [0, 1]: a zero-mean src1 hides errors in the zero point or the min of a quantized src0
struct test_mul_mat_pos : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=[0,1]";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_moe_weighted_reduction : public test_case {
    const int64_t n_embd;
    const int64_t n_expert_used;
    const int64_t n_tokens;
    const bool unaligned_experts;
    const bool with_expert_scale;
    const bool interleaved_views_adds;

    test_moe_weighted_reduction(
            int64_t n_embd, int64_t n_expert_used, int64_t n_tokens,
            bool unaligned_experts = false, bool with_expert_scale = false, bool interleaved_views_adds = false) :
        n_embd(n_embd), n_expert_used(n_expert_used), n_tokens(n_tokens),
        unaligned_experts(unaligned_experts), with_expert_scale(with_expert_scale),
        interleaved_views_adds(interleaved_views_adds) {}

    std::string vars() override {
        return VARS_TO_STR6(n_embd, n_expert_used, n_tokens, unaligned_experts, with_expert_scale, interleaved_views_adds);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_WEIGHTED_REDUCTION";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * experts;
        if (unaligned_experts) {
            ggml_tensor * storage = ggml_new_tensor_1d(
                ctx, GGML_TYPE_F32, n_embd * n_expert_used * n_tokens + 1);
            ggml_set_name(storage, "experts_storage");
            experts = ggml_view_3d(ctx, storage, n_embd, n_expert_used, n_tokens,
                n_embd * sizeof(float), n_embd * n_expert_used * sizeof(float), sizeof(float));
        } else {
            experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_expert_used, n_tokens);
        }
        ggml_set_name(experts, "experts");
        ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
        ggml_set_name(weights, "weights");

        ggml_tensor * scaled = experts;
        if (with_expert_scale) {
            ggml_tensor * expert_scale = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
            ggml_set_name(expert_scale, "expert_scale");
            scaled = ggml_mul(ctx, experts, expert_scale);
            ggml_set_name(scaled, "scaled_experts");
        }

        ggml_tensor * weighted = ggml_mul(ctx, scaled, weights);
        ggml_set_name(weighted, "weighted_experts");

        std::vector<ggml_tensor *> views(n_expert_used);
        for (int64_t expert = 0; expert < n_expert_used; ++expert) {
            views[expert] = ggml_view_2d(
                ctx, weighted, n_embd, n_tokens, weighted->nb[2], expert * weighted->nb[1]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, views[expert]);
            }
        }

        ggml_tensor * out = views[0];
        for (int64_t expert = 1; expert < n_expert_used; ++expert) {
            out = ggml_add(ctx, out, views[expert]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, out);
            }
        }
        ggml_set_name(out, "moe_weighted_reduction");
        return out;
    }
};

struct test_mul_mat_vec_fusion : public test_case {
    const ggml_type type;
    const ggml_glu_op glu_op;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const bool use_id;
    const int n_mats;
    const int n_used;
    const bool b;        // broadcast b matrix (only for use_id)
    const bool with_bias;
    const bool with_gate;
    const bool with_lane_scale;
    std::array<int64_t, 2> batch_dims;

    test_mul_mat_vec_fusion(ggml_type type, ggml_glu_op op, int64_t m, int64_t n, int64_t k,
                        bool use_id = false, int n_mats = 1, int n_used = 1, bool b = false, bool with_bias = false, bool with_gate = true,
                        bool with_lane_scale = false, std::array<int64_t, 2> batch_dims = {4, 2})
    : type(type), glu_op(op), m(m), n(n), k(k), use_id(use_id), n_mats(n_mats), n_used(n_used), b(b), with_bias(with_bias),
        with_gate(with_gate), with_lane_scale(with_lane_scale), batch_dims(batch_dims) {
        if (use_id) {
            GGML_ASSERT(n_used <= n_mats);
        }
    }

    std::string vars() override {
        return VARS_TO_STR13(type, glu_op, m, n, k, use_id, n_mats, n_used, b, with_bias, with_gate, with_lane_scale, batch_dims);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_VEC_FUSION";
    }

    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return use_id && with_lane_scale; }

    ggml_tensor * build_gate(ggml_context * ctx, ggml_tensor * ffn_gate, ggml_tensor * ffn_up) {
        ggml_tensor * out = nullptr;
        if (with_gate) {
            if (glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                out = ggml_swiglu_oai(ctx, ffn_gate, ffn_up, alpha, limit);
            } else {
                out = ggml_glu_split(ctx, ffn_gate, ffn_up, glu_op);
            }
        }
        return out;
    }

    ggml_tensor * build_lane_scale_dense(ggml_context * ctx, ggml_tensor * out) {
        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        return ggml_mul(ctx, out, scale);
    }

    ggml_tensor * build_lane_scale_id(ggml_context * ctx, ggml_context * ctx_weights, ggml_tensor * out, ggml_tensor * ids) {
        GGML_ASSERT(ctx_weights);
        ggml_tensor * scale = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_mats);
        ggml_tensor * s = ggml_reshape_3d(ctx, scale, 1, n_mats, 1);
        s = ggml_repeat_4d(ctx, s, 1, n_mats, m, 1);
        s = ggml_get_rows(ctx, s, ids);
        return ggml_mul(ctx, out, s);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        if (!use_id) {
            const int              channels = batch_dims[0];
            const int              samples  = batch_dims[1];
            std::array<int64_t, 4> ne       = { k, m, channels, samples };
            std::array<int64_t, 4> ne0      = { k, n, channels, samples };

            ggml_tensor * cur  = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
            ggml_tensor * gate = with_gate ? ggml_new_tensor(ctx, type, 4, ne0.data()) : nullptr;
            ggml_tensor * up   = ggml_new_tensor(ctx, type, 4, ne0.data());

            auto build_lane_up = [&]() {
                ggml_tensor * ffn_up = ggml_mul_mat(ctx, up, cur);
                if (with_lane_scale) {
                    ffn_up = build_lane_scale_dense(ctx, ffn_up);
                }
                if (with_bias) {
                    std::array<int64_t, 4> bias_ne = { ffn_up->ne[0], 1, channels, samples };
                    ggml_tensor * up_bias = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias_ne.data());
                    ffn_up = ggml_add(ctx, ffn_up, up_bias);
                }
                return ffn_up;
            };

            auto build_lane_gate = [&]() {
                ggml_tensor * ffn_gate = ggml_mul_mat(ctx, gate, cur);
                if (with_lane_scale) {
                    ffn_gate = build_lane_scale_dense(ctx, ffn_gate);
                }
                if (with_bias) {
                    std::array<int64_t, 4> bias_ne   = { ffn_gate->ne[0], 1, channels, samples };
                    ggml_tensor * gate_bias = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias_ne.data());
                    ffn_gate = ggml_add(ctx, ffn_gate, gate_bias);
                }
                return ffn_gate;
            };

            ggml_tensor * ffn_up = build_lane_up();
            ggml_tensor * ffn_gate = with_gate ? build_lane_gate() : nullptr;

            ggml_tensor * out = with_gate ? build_gate(ctx, ffn_gate, ffn_up) : ffn_up;

            std::array<int64_t, 4> bias2_ne   = { out->ne[0], 1, channels, samples };
            ggml_tensor * bias2 = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias2_ne.data());
            out = ggml_add(ctx, out, bias2);

            ggml_set_name(out, "out");
            return out;
        } else {
            ggml_tensor * gates = ggml_new_tensor_3d(ctx, type, k, n, n_mats);
            ggml_tensor * ups   = ggml_new_tensor_3d(ctx, type, k, n, n_mats);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, m);

            if (n_used != n_mats) {
                ids = ggml_view_2d(ctx, ids, n_used, m, ids->nb[1], 0);
            }

            ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, this->b ? 1 : n_used, m);
            ggml_set_name(cur, "cur");

            auto build_lane_up = [&]() {
                ggml_tensor * ffn_up = ggml_mul_mat_id(ctx, ups, cur, ids);
                if (with_lane_scale) {
                    ffn_up = build_lane_scale_id(ctx, ctx_weights, ffn_up, ids);
                }
                if (with_bias) {
                    ggml_tensor * up_bias_param = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ffn_up->ne[0], n_mats);
                    ffn_up = ggml_add_id(ctx, ffn_up, up_bias_param, ids);
                }
                return ffn_up;
            };

            auto build_lane_gate = [&]() {
                ggml_tensor * ffn_gate = ggml_mul_mat_id(ctx, gates, cur, ids);
                if (with_lane_scale) {
                    ffn_gate = build_lane_scale_id(ctx, ctx_weights, ffn_gate, ids);
                }
                if (with_bias) {
                    ggml_tensor * gate_bias_param = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ffn_gate->ne[0], n_mats);
                    ffn_gate = ggml_add_id(ctx, ffn_gate, gate_bias_param, ids);
                }
                return ffn_gate;
            };

            ggml_tensor * ffn_up = build_lane_up();
            ggml_tensor * ffn_gate = with_gate ? build_lane_gate() : nullptr;

            ggml_tensor * out = with_gate ? build_gate(ctx, ffn_gate, ffn_up) : ffn_up;

            std::array<int64_t, 4> scale_ne { 1, out->ne[1], out->ne[2], out->ne[3] };
            ggml_tensor * scale = ggml_new_tensor(ctx, out->type, 4, scale_ne.data());
            out = ggml_mul(ctx, out, scale);

            ggml_set_name(out, "out");
            return out;
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        if (!use_id) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
                init_tensor_uniform(t);
            }
        } else {
            init_mul_mat_id_tensors(ctx, n_mats);
        }
    }

    double max_nmse_err() override {
        return 5e-3;
    }
};

// GGML_OP_SUM
struct test_sum : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> permute;
    bool _use_permute;

    std::string vars() override {
        std::string v = VARS_TO_STR2(type, ne);
        if (_use_permute) v += "," + VAR_TO_STR(permute);
        return v;
    }

    test_sum(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            std::array<int64_t, 4> permute = {0, 0, 0, 0})
        : type(type), ne(ne), permute(permute),
            _use_permute(permute[0] + permute[1] + permute[2] + permute[3] > 0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (_use_permute) {
            a = ggml_permute(ctx, a, permute[0], permute[1], permute[2], permute[3]);
            ggml_set_name(a, "a_permuted");
        }

        ggml_tensor * out = ggml_sum(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 0.1f * sqrtf(ne[0]*ne[1]*ne[2]*ne[3]);
    }

    // Don't center the distribution around zero. Helps to avoid catastrophic cancellation.
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.9f, 1.1f);
        }
    }
};

// GGML_OP_SUM_ROWS
struct test_sum_rows : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool permute;
    const bool slice;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, permute, slice);
    }

    test_sum_rows(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool permute = false, bool slice = false)
        : type(type), ne(ne), permute(permute), slice(slice) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (slice) {
            a = ggml_view_4d(ctx, a,
                             ne[0], ne[1], ne[2] / 2, ne[3] - 1,
                             a->nb[1], a->nb[2] * 2, a->nb[3], /*offset=*/a->nb[3]);
        }
        if (permute) {
            a = ggml_permute(ctx, a, 0, 2, 3, 1);
        }

        ggml_tensor * out = ggml_sum_rows(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_MEAN
struct test_mean : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_mean(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_mean(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 0.1f * ne[0]*ne[1]*ne[2]*ne[3];
    }

    // Don't center the distribution around zero. Helps to avoid catastrophic cancellation.
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.9f, 1.1f);
        }
    }
};

// GGML_OP_UPSCALE
struct test_upscale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int32_t scale_factor;
    const bool transpose;
    const ggml_scale_mode mode;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, scale_factor, mode, transpose);
    }

    test_upscale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {512, 512, 3, 1},
            int32_t scale_factor = 2, ggml_scale_mode mode = GGML_SCALE_MODE_NEAREST, bool transpose = false)
        : type(type), ne(ne), scale_factor(scale_factor), transpose(transpose), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        if (transpose) {
            a = ggml_transpose(ctx, a);
            ggml_set_name(a, "a_transposed");
        }

        ggml_tensor * out = ggml_upscale(ctx, a, scale_factor, mode);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_UPSCALE (via ggml_interpolate)
struct test_interpolate : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> ne_tgt;
    const ggml_scale_mode mode = GGML_SCALE_MODE_NEAREST;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, ne_tgt, mode);
    }

    test_interpolate(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne     = {2, 5,  7, 11},
            std::array<int64_t, 4> ne_tgt = {5, 7, 11, 13},
            ggml_scale_mode mode = GGML_SCALE_MODE_NEAREST)
        : type(type), ne(ne), ne_tgt(ne_tgt), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_interpolate(ctx, a, ne_tgt[0], ne_tgt[1],ne_tgt[2], ne_tgt[3], mode);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_GROUP_NORM
struct test_group_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int32_t num_groups;
    const float eps;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, num_groups, eps);
    }

    test_group_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 64, 320, 1},
            int32_t num_groups = 32,
            float eps = 1e-6f)
        : type(type), ne(ne), num_groups(num_groups), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_group_norm(ctx, a, num_groups, eps);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_GROUP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_group_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    int num_groups;
    float eps;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GROUP_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, num_groups, eps);
    }

    test_group_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 1, 1, 1},
            int num_groups = 4,
            float eps = 1e-5f)
        : type(type), ne(ne), num_groups(num_groups), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * w = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");
        ggml_tensor * n = ggml_group_norm(ctx, a, num_groups, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = ggml_add(ctx, m, b);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_L2_NORM
struct test_l2_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    bool v;
    bool noncontig_rows;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, v, noncontig_rows);
    }

    test_l2_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 64, 320, 1},
            float eps = 1e-12f,
            bool v = false,
            bool noncontig_rows = false)
        : type(type), ne(ne), eps(eps), v(v), noncontig_rows(noncontig_rows) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const std::array<int64_t, 4> ne_a = noncontig_rows ?
            std::array<int64_t, 4>{ ne[1], ne[0], ne[2], ne[3] } : ne;
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (noncontig_rows) {
            a = ggml_permute(ctx, a, 1, 0, 2, 3);
            ggml_set_name(a, "permuted a");
        }
        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out = ggml_l2_norm(ctx, a, eps);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ACC
struct test_acc : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const int64_t stride_dim;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, ne_b, stride_dim);
    }

    test_acc(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {256, 17, 2, 3},
            std::array<int64_t, 4> ne_b = {256, 16, 2, 3},
            uint64_t stride_dim = -1)
        : type(type), ne_a(ne_a), ne_b(ne_b), stride_dim(stride_dim) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (stride_dim == 1 || stride_dim == 2 || stride_dim == 3) {
            // Create a larger tensor and take a view at a non-zero offset.
            // This tests that the backend correctly handles b's data offset
            std::array<int64_t, 4> ne_b_pad = {ne_b[0], ne_b[1], ne_b[2], ne_b[3]};
            ne_b_pad[stride_dim] += 1;
            ggml_tensor * b_pad = ggml_new_tensor(ctx, type, 4, ne_b_pad.data());
            ggml_set_param(b_pad);
            ggml_set_name(b_pad, "b_pad");
            // View that skips the first row, so b has a non-zero byte offset
            b = ggml_view_4d(ctx, b_pad,
                ne_b[0], ne_b[1], ne_b[2], ne_b[3],
                b_pad->nb[1], b_pad->nb[2], b_pad->nb[3],
                b_pad->nb[1]);
        } else {
            b = ggml_new_tensor(ctx, type, 4, ne_b.data());
            ggml_set_param(b);
        }
        ggml_set_name(b, "b");

        // When ne_b[0] < ne_a[0], a->nb[1] != b->nb[1], so the stride
        // parameters to ggml_acc don't match b's natural stride.
        ggml_tensor * out = ggml_acc(ctx, a, b, a->nb[1], a->nb[2], a->nb[3], 0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_PAD
struct test_pad : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int pad_0;
    const int pad_1;
    const bool circular;

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, pad_0, pad_1, circular);
    }

    test_pad(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {512, 512, 1, 1},
            int pad_0 = 1, int pad_1 = 1, bool circular = false)
        : type(type), ne_a(ne_a), pad_0(pad_0), pad_1(pad_1), circular(circular) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = circular
            ? ggml_pad_circular(ctx, a, pad_0, pad_1, 0, 0)
            : ggml_pad(ctx, a, pad_0, pad_1, 0, 0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_PAD (with extension)
struct test_pad_ext : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int lp0;
    const int rp0;
    const int lp1;
    const int rp1;
    const int lp2;
    const int rp2;
    const int lp3;
    const int rp3;
    const int tfrm; // 0 - none, 1 - non-cont, 2 - perm
    const bool circular;

    std::string vars() override {
        return VARS_TO_STR12(type, ne_a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, tfrm, circular);
    }

    test_pad_ext(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {512, 512, 3, 1},
            int lp0 = 1, int rp0 = 1, int lp1 = 1, int rp1 = 1,
            int lp2 = 1, int rp2 = 1, int lp3 = 1, int rp3 = 1,
            int tfrm = 0, bool circular = false)
        : type(type), ne_a(ne_a), lp0(lp0), rp0(rp0), lp1(lp1), rp1(rp1), lp2(lp2), rp2(rp2), lp3(lp3), rp3(rp3),
          tfrm(tfrm), circular(circular) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (tfrm == 1) {
            a = ggml_view_4d(ctx, a, (a->ne[0] + 1) / 2, (a->ne[1] + 1) / 2, (a->ne[2] + 1) / 2, (a->ne[3] + 1) / 2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        } else if (tfrm == 2) {
            a = ggml_permute(ctx, a, 2, 1, 0, 3);
            ggml_set_name(a, "permuted a");
        }

        ggml_tensor * out = circular
            ? ggml_pad_ext_circular(ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3)
            : ggml_pad_ext         (ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_PAD_REFLECT_1D
struct test_pad_reflect_1d : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int pad_0;
    const int pad_1;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, pad_0, pad_1);
    }

    test_pad_reflect_1d(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {512, 34, 2, 1},
            int pad_0 = 10, int pad_1 = 9)
        : type(type), ne_a(ne_a), pad_0(pad_0), pad_1(pad_1)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 2, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_pad_reflect_1d(ctx, a, pad_0, pad_1);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ROLL
struct test_roll : public test_case {
    const int shift0;
    const int shift1;
    const int shift3;
    const int shift4;
    const bool permute;

    std::string vars() override {
        return VARS_TO_STR5(shift0, shift1, shift3, shift4, permute);
    }

    test_roll(int shift0 = 3, int shift1 = -2, int shift3 = 1, int shift4 = -1, bool permute = false)
        : shift0(shift0), shift1(shift1), shift3(shift3), shift4(shift4), permute(permute) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        int64_t ne[4] = {10, 5, 4, 3};
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
        ggml_set_name(a, "a");

        if (permute) {
            // ggml_roll only requires nb[0] == type size, so a permuted src is valid
            a = ggml_permute(ctx, a, 0, 2, 1, 3);
            ggml_set_name(a, "a_permuted");
        }

        ggml_tensor * out = ggml_roll(ctx, a, shift0, shift1, shift3, shift4);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ARANGE
struct test_arange : public test_case {
    const ggml_type type;
    const float start;
    const float stop;
    const float step;

    std::string vars() override {
        return VARS_TO_STR4(type, start, stop, step);
    }

    test_arange(ggml_type type = GGML_TYPE_F32,
            float start = 0.f, float stop = 10.f, float step = 1.f)
        : type(type), start(start), stop(stop), step(step)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = ggml_arange(ctx, start, stop, step);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_TIMESTEP_EMBEDDING
struct test_timestep_embedding : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int dim;
    const int max_period;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, dim, max_period);
    }

    test_timestep_embedding(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {2, 1, 1, 1},
            int dim = 320, int max_period=10000)
        : type(type), ne_a(ne_a), dim(dim), max_period(max_period)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_timestep_embedding(ctx, a, dim, max_period);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_LEAKY_RELU
struct test_leaky_relu : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const float negative_slope;

    std::string vars() override {
        return VARS_TO_STR3(type, ne_a, negative_slope);
    }

    test_leaky_relu(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 4, 3},
            float negative_slope = 0.1f)
        : type(type), ne_a(ne_a), negative_slope(negative_slope)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_leaky_relu(ctx, a, negative_slope, true);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_FLASH_ATTN_EXT
struct test_flash_attn_ext : public test_case {
    const int64_t hsk; // K head size
    const int64_t hsv; // V head size
    const int64_t nh; // num heads
    const std::array<int64_t, 2> nr23; // repeat in dim 2 and 3, tests for grouped-query attention
    const int64_t kv; // kv size
    const int64_t nb; // batch size

    const bool mask; // use mask
    const bool sinks; // use sinks

    const float max_bias; // ALiBi
    const float logit_softcap; // Gemma 2

    const ggml_prec prec;
    const ggml_type type_K;
    const ggml_type type_V;
    std::array<int32_t, 4> permute;
    const bool kv_view; // create K/V as views of a larger buffer (like a KV cache)
    const bool v_is_view_of_k;
    const int64_t mask_heads; // mask->ne[2], a per-head mask when > 1

    std::string vars() override {
        std::string res = VARS_TO_STR16(hsk, hsv, nh, nr23, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_K, type_V, permute, kv_view, v_is_view_of_k);
        if (mask_heads > 1) {
            res += ",mask_heads=" + std::to_string(mask_heads);
        }
        return res;
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        // Just counting matmul costs:
        // Q*K^T is nb x hsk x kv, P*V is nb x kv x hsv, per head
        return (2 * nh*nr23[0] * nb * (hsk + hsv) * kv)*nr23[1];
    }

    test_flash_attn_ext(int64_t hsk = 128, int64_t hsv = 128, int64_t nh = 32, std::array<int64_t, 2> nr23 = {1, 1}, int64_t kv = 96, int64_t nb = 8,
                        bool mask = true, bool sinks = false, float max_bias = 0.0f, float logit_softcap = 0.0f, ggml_prec prec = GGML_PREC_F32,
                        ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, std::array<int32_t, 4> permute = {0, 1, 2, 3},
                        bool kv_view = true, bool v_is_view_of_k = false, int64_t mask_heads = 1)
        : hsk(hsk), hsv(hsv), nh(nh), nr23(nr23), kv(kv), nb(nb), mask(mask), sinks(sinks), max_bias(max_bias), logit_softcap(logit_softcap), prec(prec),
          type_K(type_K), type_V(type_V), permute(permute), kv_view(kv_view), v_is_view_of_k(v_is_view_of_k), mask_heads(mask_heads) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t hsk_padded = GGML_PAD(hsk, ggml_blck_size(type_K));
        const int64_t hsv_padded = GGML_PAD(hsv, ggml_blck_size(type_V));

        auto const &create_permuted = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, bool is_view) -> ggml_tensor * {
            int64_t ne[4] = {ne0, ne1, ne2, ne3};
            int64_t ne_perm[4];
            for (int i = 0; i < 4; ++i) {
                ne_perm[permute[i]] = ne[i];
            }
            ggml_tensor * t;
            if (is_view) {
                ggml_tensor * t0 = ggml_new_tensor_4d(ctx, type, ne_perm[0], 2*ne_perm[1], ne_perm[2], ne_perm[3]);
                t = ggml_view_4d(ctx, t0, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3], t0->nb[1], t0->nb[2], t0->nb[3], 0);
            } else {
                t = ggml_new_tensor_4d(ctx, type, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3]);
            }
            if (permute != std::array<int32_t, 4>{0, 1, 2, 3}) {
                t = ggml_permute(ctx, t, permute[0], permute[1], permute[2], permute[3]);
            }
            return t;
        };

        ggml_tensor * q = create_permuted(GGML_TYPE_F32, hsk_padded, nb, nh*nr23[0], nr23[1], false);
        ggml_set_name(q, "q");

        ggml_tensor * k = create_permuted(type_K,        hsk_padded, kv, nh,         nr23[1], kv_view); // the K tensor is usually a view of the K cache
        ggml_set_name(k, "k");

        ggml_tensor * v = nullptr;
        if (v_is_view_of_k) {
            // the V cache is a sub-view of the K cache. this is used by some MLA-based models
            // for more info:
            //   - https://github.com/ggml-org/llama.cpp/pull/13435
            //   - https://github.com/ggml-org/llama.cpp/pull/18953#issuecomment-3774948392
            //   - https://github.com/ggml-org/llama.cpp/pull/18986
            GGML_ASSERT(type_K == type_V && hsv_padded <= hsk_padded);

            v = ggml_view_4d(ctx, k, hsv_padded, kv, nh, nr23[1], k->nb[1], k->nb[2], k->nb[3], 0);
        } else {
            v = create_permuted(type_V,        hsv_padded, kv, nh,         nr23[1], kv_view); // the V tensor is usually a view of the V cache
        }
        ggml_set_name(v, "v");

        ggml_tensor * m = nullptr;
        if (mask) {
            m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, mask_heads, nr23[1]);
            ggml_set_name(m, "m");
        }

        ggml_tensor * s = nullptr;
        if (sinks) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q->ne[2]);
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_flash_attn_ext_add_sinks(out, s);
        ggml_flash_attn_ext_set_prec (out, prec);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s") == 0) {
                // make the sink values more noticeable in order to trigger a test failure when the implementation is wrong
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else if (strcmp(t->name, "m") == 0) {
                if (mask_heads > 1) {
                    std::vector<ggml_fp16_t> data(ggml_nelements(t));
                    for (int64_t b = 0; b < t->ne[3]; ++b) {
                        for (int64_t h = 0; h < t->ne[2]; ++h) {
                            for (int64_t q = 0; q < t->ne[1]; ++q) {
                                for (int64_t k = 0; k < t->ne[0]; ++k) {
                                    const int64_t i = ((b*t->ne[2] + h)*t->ne[1] + q)*t->ne[0] + k;
                                    const float bias = 0.125f*((k + 3*q + 5*h + 7*b) % 17 - 8);
                                    data[i] = ggml_fp32_to_fp16(k < (h + 1)*kv/mask_heads ? bias : -INFINITY);
                                }
                            }
                        }
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
                } else {
                    init_tensor_kq_mask(t);
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// Sets whether CUDA FLASH_ATTN_EXT may take the GB10 unpadded GQA tiles (0 no, 1 yes, -1 back to GGML_CUDA_FA_GQA_NOPAD);
// returns the previous override, or -2 when the backend has no such hook.
static int cuda_fa_gqa_nopad_set(ggml_backend_t backend, int mode) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using set_t = int (*)(int);
    auto fn = reg ? (set_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fa_gqa_nopad_set") : nullptr;
    return fn ? fn(mode) : -2;
}

// Head 256 at GQA ratio 6 on GB10: post_compute_check runs the op again with the unpadded GQA tiles allowed and with
// them off, requires byte-identical outputs, and requires the route (fattn_gqa_nopad) to be taken exactly when
// `route` says so. The route needs whole tiles for both tilings, which launch_fattn only runs with a scanned mask
// (a mask with one head and KV a multiple of 256), so the mask-less and KV = 2049 cases must decline it.
struct test_flash_attn_ext_gqa_nopad : public test_flash_attn_ext {
    const bool route;

    test_flash_attn_ext_gqa_nopad(int64_t kv, int64_t nb, bool mask, int64_t n_seq, bool route)
        : test_flash_attn_ext(256, 256, 4, {6, n_seq}, kv, nb, mask, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16),
          route(route) {}

    std::string vars() override { return test_flash_attn_ext::vars() + ",gqa_nopad_route=" + (route ? "1" : "0"); }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        if (cuda_fusion_counter(backend, "fattn_gqa_nopad") < 0) {
            return true;
        }
        const bool gb10 = cuda_fusion_counter(backend, "fattn_align_build") == 1;
        ggml_tensor * out = ggml_get_tensor(ctx, "out");
        std::vector<uint8_t> on(ggml_nbytes(out)), off(ggml_nbytes(out));

        const int prev = cuda_fa_gqa_nopad_set(backend, 1);
        const int64_t before = cuda_fusion_counter(backend, "fattn_gqa_nopad");
        ggml_status status = ggml_backend_graph_compute(backend, gf);
        const int64_t taken = cuda_fusion_counter(backend, "fattn_gqa_nopad") - before;
        ggml_backend_tensor_get(out, on.data(), 0, on.size());
        if (status == GGML_STATUS_SUCCESS) {
            cuda_fa_gqa_nopad_set(backend, 0);
            status = ggml_backend_graph_compute(backend, gf);
            ggml_backend_tensor_get(out, off.data(), 0, off.size());
        }
        cuda_fa_gqa_nopad_set(backend, prev);
        if (status != GGML_STATUS_SUCCESS) {
            printf("[GQA nopad twin: compute failed] ");
            return false;
        }
        const int64_t want = route && gb10 ? 1 : 0;
        if (taken != want) {
            printf("[unpadded GQA tiles taken %lld times, expected %lld] ", (long long) taken, (long long) want);
            return false;
        }
        if (memcmp(on.data(), off.data(), on.size()) != 0) {
            printf("[unpadded GQA tiles differ from the padded ones] ");
            return false;
        }
        return true;
    }
};

// GGML_OP_FLASH_ATTN_EXT with kv_rows: each q slice attends to its own list of K/V cache rows
struct test_flash_attn_ext_kv_rows : public test_case {
    const int64_t hs;
    const int64_t nh;
    const int64_t gqa;
    const int64_t n_cells;
    const int64_t kv;
    const int64_t nb;
    const int64_t n_slices;
    const ggml_type type_KV;

    std::vector<int32_t> rows;

    std::string vars() override {
        return VARS_TO_STR8(hs, nh, gqa, n_cells, kv, nb, n_slices, type_KV);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_kv_rows(int64_t hs = 256, int64_t nh = 2, int64_t gqa = 8, int64_t n_cells = 2048, int64_t kv = 512,
                                int64_t nb = 8, int64_t n_slices = 4, ggml_type type_KV = GGML_TYPE_F16)
        : hs(hs), nh(nh), gqa(gqa), n_cells(n_cells), kv(kv), nb(nb), n_slices(n_slices), type_KV(type_KV) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*gqa, n_slices);
        ggml_set_name(q, "q");

        ggml_tensor * k0 = ggml_new_tensor_3d(ctx, type_KV, hs, nh, n_cells);
        ggml_tensor * v0 = ggml_new_tensor_3d(ctx, type_KV, hs, nh, n_cells);
        ggml_set_name(k0, "k0");
        ggml_set_name(v0, "v0");

        ggml_tensor * k = ggml_permute(ctx, k0, 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx, v0, 0, 2, 1, 3);
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, n_slices);
        ggml_set_name(m, "m");
        ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, n_slices);
        ggml_set_name(r, "r");

        ggml_tensor * out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x6B76);
        rows.assign(kv*n_slices, -1);
        std::vector<int32_t> order(n_cells);
        for (int64_t s = 0; s < n_slices; ++s) {
            for (int64_t i = 0; i < n_cells; ++i) {
                order[i] = i;
            }
            std::shuffle(order.begin(), order.end(), gen);
            const int64_t n_used = std::min<int64_t>(n_cells, kv - (s*37) % std::max<int64_t>(1, kv/2));
            for (int64_t i = 0; i < n_used; ++i) {
                rows[s*kv + i] = order[i];
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src) {
                continue;
            }
            if (strcmp(t->name, "r") == 0) {
                ggml_backend_tensor_set(t, rows.data(), 0, rows.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                std::vector<float> f(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (int64_t s = 0; s < n_slices; ++s) {
                    for (int64_t j = 0; j < nb; ++j) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const bool pad = rows[s*kv + i] < 0;
                            const bool drop = (i + 3*j + 5*s) % 11 == 0;
                            f[(s*nb + j)*kv + i] = pad || drop ? -INFINITY : dis(gen);
                        }
                    }
                }
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_FLASH_ATTN_EXT with ggml_flash_attn_ext_set_kv_streams: K and V are views over the first ns streams of a
// cache of n_streams sequences, and sequence i attends over stream streams[i], which can lie outside of the views
struct test_flash_attn_ext_kv_streams : public test_case {
    const int64_t hs;  // head size
    const int64_t nh;  // num KV heads
    const int64_t gqa; // Q heads per KV head
    const int64_t kv;  // attended cells
    const int64_t nb;  // tokens per sequence
    const std::vector<int32_t> streams;
    const int64_t n_streams; // sequences in the cache
    const int64_t kv_size;   // cells per sequence in the cache

    std::string vars() override {
        std::string s = VARS_TO_STR7(hs, nh, gqa, kv, nb, n_streams, kv_size);
        s += ",streams=";
        for (size_t i = 0; i < streams.size(); i++) {
            s += (i ? ";" : "") + std::to_string(streams[i]);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "FLASH_ATTN_EXT_KV_STREAMS";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_kv_streams(int64_t hs, int64_t nh, int64_t gqa, int64_t kv, int64_t nb, std::vector<int32_t> streams,
                                   int64_t n_streams = 8, int64_t kv_size = 0)
        : hs(hs), nh(nh), gqa(gqa), kv(kv), nb(nb), streams(std::move(streams)), n_streams(n_streams), kv_size(kv_size ? kv_size : kv + 64) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t ns = streams.size();

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*gqa, ns);
        ggml_set_name(q, "q");

        // laid out like the KV cache of llama_kv_cache: [head size, heads, cells, streams]
        ggml_tensor * k_cache = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, nh, kv_size, n_streams);
        ggml_set_name(k_cache, "k");
        ggml_tensor * v_cache = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, nh, kv_size, n_streams);
        ggml_set_name(v_cache, "v");

        ggml_tensor * k = ggml_view_4d(ctx, k_cache, hs, nh, kv, ns, k_cache->nb[1], k_cache->nb[2], k_cache->nb[3], 0);
        ggml_tensor * v = ggml_view_4d(ctx, v_cache, hs, nh, kv, ns, v_cache->nb[1], v_cache->nb[2], v_cache->nb[3], 0);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, ns);
        ggml_set_name(m, "m");

        ggml_tensor * strm = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ns);
        ggml_set_name(strm, "streams");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        ggml_flash_attn_ext_set_kv_streams(out, strm);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "streams") == 0) {
                ggml_backend_tensor_set(t, streams.data(), 0, streams.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_CROSS_ENTROPY_LOSS
struct test_cross_entropy_loss : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_cross_entropy_loss(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * logits = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(logits);
        ggml_set_name(logits, "logits");

        ggml_tensor * labels = ggml_new_tensor(ctx, type, 4, ne.data());
        // The labels are assumed to be constant -> no gradients.
        ggml_set_name(labels, "labels");

        // Ensure labels add up to 1:
        labels = ggml_soft_max(ctx, labels);
        ggml_set_name(labels, "labels_normalized");

        ggml_tensor * out = ggml_cross_entropy_loss(ctx, logits, labels);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // For larger abs. diffs between logits softmax is more linear, therefore more precise num. gradients.
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -100.0f, 100.0f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CROSS_ENTROPY_LOSS_BACK
struct test_cross_entropy_loss_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_cross_entropy_loss_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * grad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_name(grad, "grad");

        ggml_tensor * logits = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(logits, "logits");

        ggml_tensor * labels = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(labels, "labels");

        // Ensure labels add up to 1:
        labels = ggml_soft_max(ctx, labels);
        ggml_set_name(labels, "labels_normalized");

        ggml_tensor * out = ggml_cross_entropy_loss_back(ctx, grad, logits, labels);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_OPT_STEP_ADAMW
struct test_opt_step_adamw : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_opt_step_adamw(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a); // Despite tensor a having gradients the output tensor will not.
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad, "grad");

        ggml_tensor * grad_m = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad_m, "grad_m");

        ggml_tensor * grad_v = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad_v, "grad_v");

        ggml_tensor * adamw_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 7);
        ggml_set_name(adamw_params, "adamw_params");

        ggml_tensor * out = ggml_opt_step_adamw(ctx, a, grad, grad_m, grad_v, adamw_params);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, 0.0f, 1.0f); // grad_v and adamw_params need non-negative values.
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_OPT_STEP_SGD
struct test_opt_step_sgd : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_opt_step_sgd(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 5, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);  // Despite tensor a having gradients the output tensor will not.
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad, "grad");

        ggml_tensor * sgd_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
        ggml_set_name(sgd_params, "sgd_params");

        ggml_tensor * out = ggml_opt_step_sgd(ctx, a, grad, sgd_params);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, 0.0f, 1.0f);  // sgd_params need non-negative values.
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CUMSUM
struct test_cumsum : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_cumsum(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 5, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_cumsum(ctx, a);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// GGML_OP_XIELU
struct test_xielu : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_xielu(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 5, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        float alpha_n = 4.0f;
        float alpha_p = 20.0f;
        float beta = 0.5f;
        float eps = 0.0000001f;

        ggml_tensor * out = ggml_xielu(ctx, a, alpha_n, alpha_p, beta, eps);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// GGML_OP_TRI
struct test_tri : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const ggml_tri_type          tri_type;

    std::string vars() override { return VARS_TO_STR3(type, ne, tri_type); }

    test_tri(ggml_tri_type tri_type, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 10, 4, 3 })
        : type(type), ne(ne), tri_type(tri_type) {
            GGML_ASSERT(ne[0] == ne[1]);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_tri(ctx, a, tri_type);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// GGML_OP_FILL
struct test_fill : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    float                        c;

    std::string vars() override { return VARS_TO_STR3(type, ne, c); }

    test_fill(float c, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 10, 4, 3 })
        : type(type), ne(ne), c(c) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_fill(ctx, a, c);

        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SOLVE_TRI
struct test_solve_tri : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne_lhs;
    const std::array<int64_t, 4> ne_rhs;

    std::string vars() override { return VARS_TO_STR3(type, ne_lhs, ne_rhs); }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        int64_t n = ne_lhs[0];
        int64_t k = ne_rhs[0];
        int64_t batch = ne_lhs[2] * ne_lhs[3];
        // n * (n + 1) / 2 non-zero elements of lhs, 2 flops each, for each col of rhs
        return n * (n + 1) * k * batch;
    }

    test_solve_tri(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_lhs = { 10, 10, 4, 3 },
            std::array<int64_t, 4> ne_rhs = { 3, 10, 4, 3 }
        )
        : type(type), ne_lhs(ne_lhs), ne_rhs(ne_rhs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne_lhs[0], ne_lhs[1], ne_lhs[2], ne_lhs[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor_4d(ctx, type, ne_rhs[0], ne_rhs[1], ne_rhs[2], ne_rhs[3]);
        ggml_set_param(b);
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_solve_tri(ctx, a, b, true, true, false);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                // note: avoid zeros in the diagonal
                init_tensor_tril(t, 0.1, 1.0f);
            } else {
                init_tensor_uniform(t, -1.0f, 1.0f);
            }
        }
    }
};

// GGML_OP_DIAG
struct test_diag : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_diag(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 1, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(ne[1] == 1);
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_diag(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_LIGHTNING_INDEXER
struct test_lightning_indexer : public test_case {
    const int64_t hsk; // indexer K head size
    const int64_t nh; // num indexer heads
    const int64_t kv; // kv size
    const int64_t nb; // batch size
    const int64_t ns; // num streams
    const int64_t nm; // ne[3] of mask

    const ggml_type type_K;

    std::string vars() override {
        return VARS_TO_STR7(hsk, nh, kv, nb, ns, nm, type_K);
    }

    double max_nmse_err() override {
        return 1e-6;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ((2 * hsk + 2) * nh + 1) * kv * nb * ns;
    }

    test_lightning_indexer(int64_t hsk = 128, int64_t nh = 64, int64_t kv = 256, int64_t nb = 128, int64_t ns = 1, int64_t nm = 1, ggml_type type_K = GGML_TYPE_F16)
        : hsk(hsk), nh(nh), kv(kv), nb(nb), ns(ns), nm(nm), type_K(type_K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, nh, nb, ns);
        ggml_set_param(q);
        ggml_set_name(q, "q");

        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_K, hsk, 1, kv, ns);
        ggml_set_param(k);
        ggml_set_name(k, "k");

        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, nb, 1, ns);
        ggml_set_param(w);
        ggml_set_name(w, "w");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, nm);
        ggml_set_param(m);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_lightning_indexer(ctx, q, k, w, m);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// Deserializable generic test case
struct input_tensor {
    ggml_type type;
    std::array<int64_t, 4> ne;
    std::array<size_t, 4> nb; // strides (0 = use default contiguous strides)
};

static bool is_non_contiguous(const input_tensor & src) {
    if (src.nb[0] == 0) {
        return false;
    }
    const size_t default_nb0 = ggml_type_size(src.type);
    const size_t default_nb1 = default_nb0 * (src.ne[0] / ggml_blck_size(src.type));
    const size_t default_nb2 = default_nb1 * src.ne[1];
    const size_t default_nb3 = default_nb2 * src.ne[2];
    return src.nb[0] != default_nb0 ||
           src.nb[1] != default_nb1 ||
           src.nb[2] != default_nb2 ||
           src.nb[3] != default_nb3;
}

static std::string var_to_str(const std::vector<input_tensor>& sources) {
    std::ostringstream oss;
    bool first = true;
    for (const auto& src : sources) {
        if (!first) oss << ",";
        oss << ggml_type_name(src.type) << "[" << src.ne[0] << "," << src.ne[1] << "," << src.ne[2] << "," << src.ne[3] << "]";
        if (is_non_contiguous(src)) {
            oss << "nb[" << src.nb[0] << "," << src.nb[1] << "," << src.nb[2] << "," << src.nb[3] << "]";
        }
        first = false;
    }
    return oss.str();
}

static std::string var_to_str(const std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)>& params) {
    std::ostringstream oss;
    oss << "[";
    bool first = true;
    for (size_t i = 0; i < params.size(); ++i) {
        if (params[i] != 0) {
            if (!first) oss << ",";
            oss << i << ":" << params[i];
            first = false;
        }
    }
    oss << "]";
    return oss.str();
}


struct test_generic_op : public test_case {
    const ggml_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> op_params;

    const std::vector<input_tensor> sources;
    const std::string name;

    std::string vars() override {
        if (name.empty()) {
            return VARS_TO_STR4(type, ne, op_params, sources);
        }

        return VARS_TO_STR5(name, type, ne, op_params, sources);
    }

    test_generic_op(ggml_op op, ggml_type type, std::array<int64_t, 4> ne,
                    std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> op_params,
                    std::vector<input_tensor> sources, std::string name = "")
        : op(op), type(type), ne(ne), op_params(op_params), sources(sources), name(std::move(name)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const size_t source_count = std::min(sources.size(), (size_t)GGML_MAX_SRC);

        std::array<ggml_tensor *, GGML_MAX_SRC> source_tensors;
        for (size_t i = 0; i < source_count; ++i) {
            const input_tensor& src = sources[i];

            if (is_non_contiguous(src)) {
                size_t total_size;
                const size_t blck_size = ggml_blck_size(src.type);
                if (blck_size == 1) {
                    total_size = ggml_type_size(src.type);
                    for (int d = 0; d < 4; d++) {
                        total_size += (src.ne[d] - 1) * src.nb[d];
                    }
                } else {
                    total_size = src.ne[0] * src.nb[0] / blck_size;
                    for (int d = 1; d < 4; d++) {
                        total_size += (src.ne[d] - 1) * src.nb[d];
                    }
                }

                // Convert bytes to elements, padded to block size for quantized types
                const size_t type_size = ggml_type_size(src.type);
                size_t backing_elements = (total_size * blck_size + type_size - 1) / type_size;
                backing_elements = ((backing_elements + blck_size - 1) / blck_size) * blck_size;
                ggml_tensor * backing = ggml_new_tensor_1d(ctx, src.type, backing_elements);
                source_tensors[i] = ggml_view_4d(ctx, backing,
                    src.ne[0], src.ne[1], src.ne[2], src.ne[3],
                    src.nb[1], src.nb[2], src.nb[3], 0);
                // nb[0] does not get set by view_4d, so set it manually
                source_tensors[i]->nb[0] = src.nb[0];
            } else {
                source_tensors[i] = ggml_new_tensor_4d(ctx, src.type, src.ne[0], src.ne[1], src.ne[2], src.ne[3]);
            }
        }

        // Ops with an inplace flag create a view of src[0] as their output.
        bool inplace = false;
        if (op == GGML_OP_SET || op == GGML_OP_ACC) {
            inplace = op_params[4] != 0;
        } else if (op == GGML_OP_ADD_REL_POS) {
            inplace = op_params[0] != 0;
        }

        ggml_tensor * out;
        if (inplace && source_count > 0) {
            out = ggml_view_tensor(ctx, source_tensors[0]);
        } else {
            out = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        }
        out->op = op;
        for (size_t i = 0; i < source_count; ++i) {
            out->src[i] = source_tensors[i];
        }

        memcpy(out->op_params, op_params.data(), GGML_MAX_OP_PARAMS);
        ggml_set_name(out, "out");

        return out;
    }

    double max_nmse_err() override {
        switch (op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_IM2COL:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_SET_ROWS:
        case GGML_OP_CPY:
            return 5e-4;
        case GGML_OP_SOFT_MAX:
            return 1e-6;
        case GGML_OP_RWKV_WKV7:
            return 5e-3;
        case GGML_OP_FLASH_ATTN_EXT:
        {
            // Scale error with kv length to account for accumulating floating point error
            const int64_t kv = sources[1].ne[1];
            return 5e-4 * std::max(1.0, kv / 20000.0);
        }
        default:
            return 1e-7;
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        ggml_tensor * out = ggml_get_tensor(ctx, "out");

        std::random_device rd;
        std::default_random_engine rng(rd());

        for (size_t i = 0; i < sources.size() && i < GGML_MAX_SRC; i++) {
            ggml_tensor * t = out->src[i];
            if (!t) {
                break;
            }

            // FLASH_ATTN_EXT: src[3] is the KQ mask
            if (op == GGML_OP_FLASH_ATTN_EXT && i == 3) {
                init_tensor_kq_mask(t);
                continue;
            }

            if (t->type == GGML_TYPE_I32 || t->type == GGML_TYPE_I64) {
                if (op == GGML_OP_GET_ROWS || op == GGML_OP_GET_ROWS_BACK) {
                    const int64_t num_rows = sources[0].ne[1];
                    const int64_t nels = ggml_nelements(t);
                    std::vector<int32_t> data(nels);
                    std::uniform_int_distribution<int32_t> dist(0, num_rows - 1);
                    for (int64_t i = 0; i < nels; i++) {
                        data[i] = dist(rng);
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, nels * sizeof(int32_t));
                } else if (op == GGML_OP_SET_ROWS) {
                    init_set_rows_row_ids(t, ne[1]);
                } else if (op == GGML_OP_ROPE) {
                    const int mode = op_params[2];
                    const int64_t nels = (mode & GGML_ROPE_TYPE_MROPE) ? ne[2] * 4 : ne[2];
                    std::vector<int32_t> data(nels);
                    std::uniform_int_distribution<int32_t> dist(0, ne[2] - 1);
                    for (int64_t i = 0; i < nels; i++) {
                        data[i] = dist(rng);
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, nels * sizeof(int32_t));
                } else if (op == GGML_OP_MUL_MAT_ID || op == GGML_OP_ADD_ID) {
                    const int64_t n_expert = (op == GGML_OP_MUL_MAT_ID) ? sources[0].ne[2] : sources[1].ne[1];
                    for (int64_t r = 0; r < ggml_nrows(t); r++) {
                        std::vector<int32_t> data(t->ne[0]);
                        for (int32_t i = 0; i < t->ne[0]; i++) {
                            data[i] = i % n_expert;
                        }
                        std::shuffle(data.begin(), data.end(), rng);
                        ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                    }
                } else if (op == GGML_OP_SSM_SCAN) {
                    for (int64_t r = 0; r < ggml_nrows(t); r++) {
                        std::vector<int32_t> data(t->ne[0]);
                        for (int32_t i = 0; i < t->ne[0]; i++) {
                            data[i] = i;
                        }
                        std::shuffle(data.begin(), data.end(), rng);
                        ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                    }
                } else {
                    init_tensor_uniform(t);
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};


enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
};

struct llama_hparams {
    uint32_t n_vocab;
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_head_kv;
    static constexpr uint32_t n_layer = 1;
    uint32_t n_rot;
    uint32_t n_embd_head; // dimension of values (d_v)
    uint32_t n_ff;

    float f_norm_eps;
    float f_norm_rms_eps;

    // cparams
    static constexpr uint32_t n_ctx = 512; // user-specified context size
    static constexpr uint32_t n_ctx_orig = n_ctx;

    // batch
    int32_t n_tokens;

    // llm_build_context
    static constexpr int32_t n_kv    = 32; // size of KV cache to consider (n_kv <= n_ctx
    static constexpr int32_t kv_head = 1;  // index of where we store new KV data in the cache

    uint32_t n_embd_gqa() const { // dimension of key embeddings across all k-v heads
        return n_embd_head * n_head_kv;
    }
};

// LLM base class
struct test_llm : public test_case {
    llama_hparams hp;

protected:
    test_llm(llama_hparams hp)
        : hp(std::move(hp)) {
    }

public:
    struct ggml_tensor * llm_build_norm(
            struct ggml_context * ctx,
             struct ggml_tensor * cur,
             struct ggml_tensor * mw,
             struct ggml_tensor * mb,
                  llm_norm_type   type) {
        switch (type) {
            case LLM_NORM:     cur = ggml_norm    (ctx, cur, hp.f_norm_eps); break;
            case LLM_NORM_RMS: cur = ggml_rms_norm(ctx, cur, hp.f_norm_rms_eps); break;
        }
        cur = ggml_mul(ctx, cur, mw);
        if (mb) {
            cur = ggml_add(ctx, cur, mb);
        }
        return cur;
    }

    void llm_build_kv_store(
            struct ggml_context * ctx,
             struct ggml_tensor * k_l,
             struct ggml_tensor * v_l,
             struct ggml_tensor * k_cur,
             struct ggml_tensor * v_cur) {
        // compute the transposed [n_tokens, n_embd] V matrix
        struct ggml_tensor * v_cur_t = ggml_transpose(ctx, ggml_reshape_2d(ctx, v_cur, hp.n_embd_gqa(), hp.n_tokens));

        struct ggml_tensor * k_cache_view = ggml_view_1d(ctx, k_l, hp.n_tokens*hp.n_embd_gqa(),
                (ggml_row_size(k_l->type, hp.n_embd_gqa()))*hp.kv_head);

        struct ggml_tensor * v_cache_view = ggml_view_2d(ctx, v_l, hp.n_tokens, hp.n_embd_gqa(),
                (  hp.n_ctx)*ggml_element_size(v_l),
                (hp.kv_head)*ggml_element_size(v_l));

        // important: storing RoPE-ed version of K in the KV cache!
        ggml_cpy(ctx, k_cur,   k_cache_view);
        ggml_cpy(ctx, v_cur_t, v_cache_view);
    }

    struct ggml_tensor * llm_build_kqv(
            struct ggml_context * ctx,
             struct ggml_tensor * k_l,
             struct ggml_tensor * v_l,
             struct ggml_tensor * q_cur,
             struct ggml_tensor * kq_mask,
                        float     kq_scale) {
        struct ggml_tensor * q = ggml_permute(ctx, q_cur, 0, 2, 1, 3);

        struct ggml_tensor * k =
            ggml_view_3d(ctx, k_l,
                    hp.n_embd_head, hp.n_kv, hp.n_head_kv,
                    ggml_row_size(k_l->type, hp.n_embd_gqa()),
                    ggml_row_size(k_l->type, hp.n_embd_head),
                    0);

        struct ggml_tensor * kq = ggml_mul_mat(ctx, k, q);

        kq = ggml_soft_max_ext(ctx, kq, kq_mask, kq_scale, 0.0f);

        // split cached v into n_head heads
        struct ggml_tensor * v =
            ggml_view_3d(ctx, v_l,
                    hp.n_kv, hp.n_embd_head, hp.n_head_kv,
                    ggml_element_size(v_l)*hp.n_ctx,
                    ggml_element_size(v_l)*hp.n_ctx*hp.n_embd_head,
                    0);

        struct ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);

        struct ggml_tensor * kqv_merged = ggml_permute(ctx, kqv, 0, 2, 1, 3);

        struct ggml_tensor * cur = ggml_cont_2d(ctx, kqv_merged, hp.n_embd_head*hp.n_head, hp.n_tokens);

        struct ggml_tensor * wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd);
        cur = ggml_mul_mat(ctx, wo, cur);

        return cur;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // pos
                std::vector<int> data(hp.n_tokens);
                for (int i = 0; i < hp.n_tokens; i++) {
                    data[i] = rand() % hp.n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, hp.n_tokens * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// Llama
struct test_llama : public test_llm {
    static constexpr float freq_base = 10000.0f;
    static constexpr float freq_scale = 1.0f;
    static constexpr float ext_factor = 0.0f;
    static constexpr float attn_factor = 1.0f;
    static constexpr float beta_fast = 32.0f;
    static constexpr float beta_slow = 1.0f;
    bool fused;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "LLAMA";
    }

    std::string vars() override {
        auto n_tokens = hp.n_tokens;
        return VARS_TO_STR1(n_tokens);
    }

    double max_nmse_err() override {
        return 2e-3;
    }

    bool run_whole_graph() override { return fused; }

    test_llama(int n_tokens = 1, bool fused = false)
        : test_llm({
            /*n_vocab        =*/ 32000,
            /*n_embd         =*/ 3200,
            /*n_head         =*/ 32,
            /*n_head_kv      =*/ 32,
            /*n_rot          =*/ 100,
            /*n_embd_head    =*/ 100,
            /*n_ff           =*/ 8640,
            /*f_norm_eps     =*/ 0.f,
            /*f_norm_rms_eps =*/ 1e-5f,
            /*n_tokens       =*/ n_tokens,
        })
        , fused(fused)
    {
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        struct ggml_tensor * cur;
        struct ggml_tensor * inpL;

        inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_tokens);

        // inp_pos - contains the positions
        struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, hp.n_tokens);

        // KQ_mask (mask for 1 head, it will be broadcasted to all heads)
        struct ggml_tensor * KQ_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hp.n_kv, hp.n_tokens, 1);

        ggml_tensor * k_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);
        ggml_tensor * v_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            struct ggml_tensor * inpSA = inpL;

            // norm
            ggml_tensor * attn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            cur = llm_build_norm(ctx, inpL, attn_norm, nullptr, LLM_NORM_RMS);

            // self-attention
            {
                ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd);
                ggml_tensor * wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd_gqa());
                ggml_tensor * wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd_gqa());

                // compute Q and K and RoPE them
                struct ggml_tensor * Qcur = ggml_mul_mat(ctx, wq, cur);
                struct ggml_tensor * Kcur = ggml_mul_mat(ctx, wk, cur);
                struct ggml_tensor * Vcur = ggml_mul_mat(ctx, wv, cur);

                Qcur = ggml_rope_ext(
                    ctx, ggml_reshape_3d(ctx, Qcur, hp.n_embd_head, hp.n_head,    hp.n_tokens), inp_pos, nullptr,
                    hp.n_rot, 0, hp.n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                );

                Kcur = ggml_rope_ext(
                    ctx, ggml_reshape_3d(ctx, Kcur, hp.n_embd_head, hp.n_head_kv, hp.n_tokens), inp_pos, nullptr,
                    hp.n_rot, 0, hp.n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                );

                llm_build_kv_store(ctx, k_l, v_l, Kcur, Vcur);

                cur = llm_build_kqv(ctx, k_l, v_l, Qcur, KQ_mask, 1.0f/sqrtf(float(hp.n_embd_head)));
            }

            struct ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);

            // feed-forward network
            ggml_tensor * ffn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            cur = llm_build_norm(ctx, ffn_inp, ffn_norm, nullptr, LLM_NORM_RMS);

            ggml_tensor * ffn_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_ff);
            ggml_tensor * ffn_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_ff,   hp.n_embd);
            ggml_tensor * ffn_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_ff);
            struct ggml_tensor * tmp = ggml_mul_mat(ctx, ffn_up, cur);
            cur = ggml_mul_mat(ctx, ffn_gate, cur);
            cur = ggml_silu(ctx, cur);
            cur = ggml_mul(ctx, cur, tmp);
            cur = ggml_mul_mat(ctx, ffn_down, cur);

            cur = ggml_add(ctx, cur, ffn_inp);

            // input for next layer
            inpL = cur;
        }

        cur = inpL;

        ggml_tensor * output_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        cur = llm_build_norm(ctx, cur, output_norm, nullptr, LLM_NORM_RMS);

        // lm_head
        ggml_tensor * output = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_vocab);
        cur = ggml_mul_mat(ctx, output, cur);

        return cur;
    }
};

// Falcon
struct test_falcon : public test_llm {
    static constexpr float freq_base = 10000.0f;
    static constexpr float freq_scale = 1.0f;
    static constexpr float ext_factor = 0.0f;
    static constexpr float attn_factor = 1.0f;
    static constexpr float beta_fast = 32.0f;
    static constexpr float beta_slow = 1.0f;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "FALCON";
    }

    std::string vars() override {
        auto n_tokens = hp.n_tokens;
        return VARS_TO_STR1(n_tokens);
    }

    double max_nmse_err() override {
        return 2e-3;
    }

    test_falcon(int n_tokens = 1)
        : test_llm({
            /*n_vocab        =*/ 32000,
            /*n_embd         =*/ 3200,
            /*n_head         =*/ 50,
            /*n_head_kv      =*/ 1,
            /*n_rot          =*/ 64,
            /*n_embd_head    =*/ 64,
            /*n_ff           =*/ 8640,
            /*f_norm_eps     =*/ 1e-5f,
            /*f_norm_rms_eps =*/ 0.f,
            /*n_tokens       =*/ n_tokens,
        }) {
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        struct ggml_tensor * cur;
        struct ggml_tensor * inpL;

        inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_tokens);

        // inp_pos - contains the positions
        struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, hp.n_tokens);

        // KQ_mask (mask for 1 head, it will be broadcasted to all heads)
        struct ggml_tensor * KQ_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hp.n_kv, hp.n_tokens, 1);

        ggml_tensor * k_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);
        ggml_tensor * v_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            // norm
            ggml_tensor * attn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            ggml_tensor * attn_norm_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            ggml_tensor * attn_norm = llm_build_norm(ctx, inpL, attn_norm_w, attn_norm_b, LLM_NORM);

            // self-attention
            {
                cur = attn_norm;

                ggml_tensor * wqkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd + 2*hp.n_embd_gqa());

                cur = ggml_mul_mat(ctx, wqkv, cur);

                struct ggml_tensor * Qcur = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_embd,     hp.n_tokens, cur->nb[1], 0*sizeof(float)*(hp.n_embd)));
                struct ggml_tensor * Kcur = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_embd_gqa(), hp.n_tokens, cur->nb[1], 1*sizeof(float)*(hp.n_embd)));
                struct ggml_tensor * Vcur = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_embd_gqa(), hp.n_tokens, cur->nb[1], 1*sizeof(float)*(hp.n_embd + hp.n_embd_gqa())));

                Qcur = ggml_reshape_3d(ctx, Qcur, hp.n_embd_head, hp.n_head,    hp.n_tokens);
                Kcur = ggml_reshape_3d(ctx, Kcur, hp.n_embd_head, hp.n_head_kv, hp.n_tokens);

                // using mode = 2 for neox mode
                Qcur = ggml_rope_ext(
                    ctx, Qcur, inp_pos, nullptr, hp.n_rot, 2, hp.n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
                );

                Kcur = ggml_rope_ext(
                    ctx, Kcur, inp_pos, nullptr, hp.n_rot, 2, hp.n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
                );

                llm_build_kv_store(ctx, k_l, v_l, Kcur, Vcur);

                cur = llm_build_kqv(ctx, k_l, v_l, Qcur, KQ_mask, 1.0f/sqrtf(float(hp.n_embd_head)));
            }

            struct ggml_tensor * ffn_inp = cur;

            // feed forward
            {
                ggml_tensor * ffn_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_ff);
                ggml_tensor * ffn_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_ff, hp.n_embd);
                cur = attn_norm;
                cur = ggml_mul_mat(ctx, ffn_up, cur);
                cur = ggml_gelu(ctx, cur);
                cur = ggml_mul_mat(ctx, ffn_down, cur);
            }

            cur = ggml_add(ctx, cur, ffn_inp);

            cur = ggml_add(ctx, cur, inpL);

            // input for next layer
            inpL = cur;
        }

        cur = inpL;

        ggml_tensor * output_norm   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_tensor * output_norm_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        cur = llm_build_norm(ctx, cur, output_norm, output_norm_b, LLM_NORM);

        // lm_head
        ggml_tensor * output = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hp.n_embd, hp.n_vocab);
        cur = ggml_mul_mat(ctx, output, cur);

        return cur;
    }
};


// ###########################################
// ## Section 3: GGML Op Test Instantiation ##
// ###########################################
static const ggml_type all_types[] = {
    GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_MXFP4, GGML_TYPE_NVFP4,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    // GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0, // TODO: implement for all backends
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
};

static const ggml_type base_types[] = {
    GGML_TYPE_F32, GGML_TYPE_F16,
    GGML_TYPE_Q8_0, // for I8MM tests
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1, // for I8MM tests
    GGML_TYPE_Q4_K,
    GGML_TYPE_MXFP4, GGML_TYPE_NVFP4, // TODO: or "other"
    GGML_TYPE_IQ2_XXS
};

static const ggml_type other_types[] = {
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    // GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0, // TODO: implement for all backends
    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
    GGML_TYPE_BF16,
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

// Test cases for evaluation: should try to cover edge cases while using small input sizes to keep the runtime low
// Q8_0 FFN gate/up -> swiglu -> down: the Metal int8 path (GGML_METAL_Q8_0_INT8) fuses the four nodes.
// mode 0: against the CPU.
// mode 1: gate computed after up, fused minus unfused (below).
// mode 2: the fused FFN minus the same FFN with the swiglu result kept as a graph output (not fusable), which must
//         be exactly zero; the fused path must have run.
// mode 3: as 2 with a sentinel right after the swiglu tensor, for an n_ff/n_embd at which x's int8 image and its
//         scales do not fit the swiglu allocation: the fusion must be refused and nothing written past it.
// mode 4: as 2, then the same FFN through ggml_gallocr in a graph where the allocator places the swiglu tensor on
//         x (x is freed after up): the fusion must be refused and the result equal the unfused one exactly.
struct test_q8_0_ffn_swiglu : public test_case {
    const int64_t n_embd, n_ff, t;
    const int mode;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return "q8_ffn," + VARS_TO_STR4(n_embd, n_ff, t, mode);
    }

    bool run_whole_graph() override { return true; }

    std::vector<std::string> metal_q8i_paths() override {
        switch (mode) {
            case 0:  return {};
            case 3:  return { "glu_size" };
            default: return { "glu" };
        }
    }

    double max_nmse_err() override { return mode == 0 ? 5e-4 : 0.0; }

    double err(const float * a, const float * b, size_t n) override {
        if (mode == 0) {
            return nmse(a, b, n);
        }
        double max_abs = 0.0;
        for (size_t i = 0; i < n; i++) {
            max_abs = std::max(max_abs, fabs((double) a[i] - (double) b[i]));
        }
        return max_abs;
    }

    test_q8_0_ffn_swiglu(int64_t n_embd, int64_t n_ff, int64_t t, int mode)
        : n_embd(n_embd), n_ff(n_ff), t(t), mode(mode) {}

    ggml_tensor * ffn(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w_gate, ggml_tensor * w_up, ggml_tensor * w_down, bool fusable) {
        ggml_tensor * gate;
        ggml_tensor * up;
        if (mode == 1) {
            up   = ggml_mul_mat(ctx, w_up, x);
            gate = ggml_mul_mat(ctx, w_gate, x);
        } else {
            gate = ggml_mul_mat(ctx, w_gate, x);
            up   = ggml_mul_mat(ctx, w_up, x);
        }
        ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
        if (mode == 3 && fusable) {
            // whole-graph cases compare only the output node, so this guard is checked in post_compute_check
            ggml_tensor * guard = ::ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_set_name(guard, "h_guard");
        }
        if (!fusable) {
            ggml_set_output(h);
        }
        return ggml_mul_mat(ctx, w_down, h);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_tensor * w_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_ff, n_embd);

        ggml_tensor * out = ffn(ctx, x, w_gate, w_up, w_down, true);
        if (mode != 0) {
            out = ggml_sub(ctx, out, ffn(ctx, x, w_gate, w_up, w_down, false));
        }
        ggml_set_name(out, "out");
        return out;
    }

    static constexpr float guard_value = 1234.5f;

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * tt = ggml_get_first_tensor(ctx); tt != nullptr; tt = ggml_get_next_tensor(ctx, tt)) {
            if (strcmp(tt->name, "h_guard") == 0) {
                std::vector<float> v(ggml_nelements(tt), guard_value);
                ggml_backend_tensor_set(tt, v.data(), 0, ggml_nbytes(tt));
            } else {
                init_tensor_uniform(tt);
            }
        }
    }

    // x = cont(in), P = cont(big), sum(P), gate, up, swiglu, down, with in and big kept live: P is freed before gate,
    // gate and up do not fit its hole, x is freed after up, so swiglu is best-fit at x's address
    // (pr/review-mac-q8x rv_alias). Returns false when the graph could not be allocated.
    bool run_aliased(ggml_backend_t backend, ggml_tensor * const w[3], bool fusable, std::vector<float> & out, bool & aliased) {
        ggml_init_params params = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        const int64_t np = (t*n_ff*4 - t*n_embd*4 + 4096)/4;
        ggml_tensor * in  = ::ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, t);
        ggml_tensor * big = ::ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, np);
        ggml_set_input(in);
        ggml_set_input(big);
        ggml_tensor * x = ggml_cont(ctx.get(), in);
        ggml_tensor * p = ggml_cont(ctx.get(), big);
        ggml_tensor * s = ggml_sum(ctx.get(), p);
        ggml_tensor * h = ggml_swiglu_split(ctx.get(), ggml_mul_mat(ctx.get(), w[0], x), ggml_mul_mat(ctx.get(), w[1], x));
        if (!fusable) {
            ggml_set_output(h);
        }
        ggml_tensor * d = ggml_mul_mat(ctx.get(), w[2], h);
        ggml_set_output(d);
        ggml_set_output(s);

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, x);
        ggml_build_forward_expand(gf, s);
        ggml_build_forward_expand(gf, d);
        ggml_build_forward_expand(gf, ggml_sum(ctx.get(), in));
        ggml_build_forward_expand(gf, ggml_sum(ctx.get(), big));

        ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
        if (!ggml_gallocr_alloc_graph(galloc.get(), gf)) {
            return false;
        }
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> vin(ggml_nelements(in));
        for (float & v : vin) {
            v = dist(rng);
        }
        std::vector<float> vbig(np, 0.5f);
        ggml_backend_tensor_set(in, vin.data(), 0, ggml_nbytes(in));
        ggml_backend_tensor_set(big, vbig.data(), 0, ggml_nbytes(big));

        const char * xb = (const char *) x->data;
        const char * hb = (const char *) h->data;
        aliased = x->buffer == h->buffer && xb < hb + ggml_nbytes(h) && hb < xb + ggml_nbytes(x);

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        out.resize(ggml_nelements(d));
        ggml_backend_tensor_get(d, out.data(), 0, ggml_nbytes(d));
        return true;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        if (mode == 3) {
            ggml_tensor * guard = ggml_get_tensor(ctx, "h_guard");
            std::vector<float> v(ggml_nelements(guard));
            ggml_backend_tensor_get(guard, v.data(), 0, ggml_nbytes(guard));
            for (float f : v) {
                if (f != guard_value) {
                    printf("[write past the swiglu tensor] ");
                    return false;
                }
            }
            return true;
        }
        if (mode != 4) {
            return true;
        }
        ggml_init_params params = { 4*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr wctx(ggml_init(params));
        ggml_tensor * w[3] = {
            ::ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, n_embd, n_ff),
            ::ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, n_embd, n_ff),
            ::ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, n_ff, n_embd),
        };
        ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), backend));
        for (ggml_tensor * wt : w) {
            init_tensor_uniform(wt);
        }

        const int64_t refused = metal_q8i_counter(backend, "glu_overlap");
        std::vector<float> y_fused;
        std::vector<float> y_ref;
        bool aliased = false;
        bool aliased_ref = false;
        if (!run_aliased(backend, w, true, y_fused, aliased) || !run_aliased(backend, w, false, y_ref, aliased_ref)) {
            printf("[aliased FFN graph failed] ");
            return false;
        }
        bool ok = true;
        if (!aliased) {
            printf("[allocator did not place swiglu on x: the case tests nothing] ");
            ok = false;
        }
        if (metal_q8i_counter(backend, "glu_overlap") <= refused) {
            printf("[aliased fusion was not refused] ");
            ok = false;
        }
        if (y_fused.size() != y_ref.size() || memcmp(y_fused.data(), y_ref.data(), y_ref.size()*sizeof(float)) != 0) {
            printf("[aliased FFN differs from the unfused FFN] ");
            ok = false;
        }
        return ok;
    }
};

// GGML_OP_MUL_MAT with src0 q8_0 and src1 a row view of a wider f32 tensor (the row padding of the k_v cases of
// test_mul_mat); mode 1 plants an all-zero block, a 1000.0 outlier in every third row and a tiny-magnitude block,
// the edge cases of a per-32-block activation quantization (Metal int8 Q8_0 GEMM)
struct test_mul_mat_q8_0_blocks : public test_case {
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t pad;
    const int     mode;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return VARS_TO_STR5(m, n, k, pad, mode);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_q8_0_blocks(int64_t m, int64_t n, int64_t k, int64_t pad, int mode)
        : m(m), n(n), k(k), pad(pad), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k + pad, n);
        ggml_set_name(b, "b");

        ggml_tensor * bv = ggml_view_2d(ctx, b, k, n, b->nb[1], 0);
        ggml_set_name(bv, "bv");

        ggml_tensor * out = ggml_mul_mat(ctx, a, bv);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (mode == 1 && strcmp(t->name, "b") == 0) {
                std::vector<float> v(ggml_nelements(t));
                ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
                for (int64_t r = 0; r < t->ne[1]; r++) {
                    float * row = v.data() + r*t->ne[0];
                    for (int i = 0; i < 32; i++) {
                        row[i] = 0.0f;
                    }
                    if (r % 3 == 0) {
                        row[40] = 1000.0f;
                    }
                    for (int i = 64; i < 96; i++) {
                        row[i] = 1e-30f*(i - 80);
                    }
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            }
        }
    }
};

static std::vector<std::unique_ptr<test_case>> make_test_cases_eval() {
    std::vector<std::unique_ptr<test_case>> test_cases;

    // the few-row fold covers 2..16 src1 rows; 1 and 17 rows take other kernels and must not fuse
    for (ggml_type ta : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        // ggml_metal_mul_mv_mma_rows_min: Q4_K needs 3 rows
        const int64_t rows_min = ta == GGML_TYPE_Q4_K ? 3 : 2;
        for (int64_t rows : { 1, 2, 3, 4, 5, 8, 16, 17 }) {
            test_cases.emplace_back(new test_fuse_exact("mm_add", ta, 1024, 768, rows, rows >= rows_min && rows <= 16));
        }
        test_cases.emplace_back(new test_fuse_exact("mm_add", ta, 1024, 768, 5, 1, GGML_TYPE_F32, true));
    }
    // master fuses RMS_NORM + MUL + bias ADD, so the leading residual ADD stays a separate kernel
    test_cases.emplace_back(new test_fuse_exact("add_rms_mul_add", GGML_TYPE_F32, 5120, 0, 5, 0));
    for (const char * m : { "add_rms", "add_rms_mul" }) {
        for (int64_t rows : { 1, 2, 5, 16, 17 }) {
            test_cases.emplace_back(new test_fuse_exact(m, GGML_TYPE_F32, 5120, 0, rows, 1));
            test_cases.emplace_back(new test_fuse_exact(m, GGML_TYPE_F32, 1024, 0, rows, 1));
        }
        // rows not divisible by 4 use the scalar norm kernel and must not fuse
        test_cases.emplace_back(new test_fuse_exact(m, GGML_TYPE_F32, 1022, 0, 5, 0));
        test_cases.emplace_back(new test_fuse_exact(m, GGML_TYPE_F32, 5120, 0, 5, 1, GGML_TYPE_F32, true));
    }
    std::default_random_engine rng(0);

    // unary ops
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (int v : {0, 1}) {
            for (int op = 0; op < GGML_UNARY_OP_COUNT; op++) {
                if (op == GGML_UNARY_OP_XIELU) {
                    continue; // need extra params, separate test
                }
                test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 128, 2, 2, 2 }, v));
                test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 5, 7, 11, 13 }, v));
            }
        }
    }

    // fused relu + sqr (squared ReLU)
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_relu_sqr(type, { 128, 2, 2, 2 }));
        test_cases.emplace_back(new test_relu_sqr(type, { 5, 7, 11, 13 }));
    }

    // SNAKE activation fusion: x + sin(a*x)^2 * inv_b
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_snake_fuse(type, {   5,   7, 1, 1}));   // primes sub-block
        test_cases.emplace_back(new test_snake_fuse(type, {  33,  32, 1, 1}));   // boundary
        test_cases.emplace_back(new test_snake_fuse(type, {1025,  13, 1, 1}));   // large prime, grid-stride
        test_cases.emplace_back(new test_snake_fuse(type, { 128,  16, 1, 1}));   // power-of-two
        test_cases.emplace_back(new test_snake_fuse(type, { 256, 192, 1, 1}));   // BigVGAN-ish
        // higher-rank shapes: matcher must reject fusion, fallback to naive chain
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 1}));   // ne[2] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 1, 2}));   // ne[3] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 3}));   // ne[2] > 1 and ne[3] > 1
    }

    test_cases.emplace_back(new test_dsv4_hc_comb(1, 1));
    test_cases.emplace_back(new test_dsv4_hc_comb(17, 4));
    test_cases.emplace_back(new test_dsv4_hc_comb(257, 8));
    test_cases.emplace_back(new test_dsv4_hc_comb(17, 20));

    test_cases.emplace_back(new test_dsv4_hc_pre(1, 1));
    test_cases.emplace_back(new test_dsv4_hc_pre(31, 17));
    test_cases.emplace_back(new test_dsv4_hc_pre(128, 257));
    test_cases.emplace_back(new test_dsv4_hc_pre(4096, 21));
    test_cases.emplace_back(new test_dsv4_hc_pre(31, 17, true));
    test_cases.emplace_back(new test_dsv4_hc_pre(4096, 21, true));

    test_cases.emplace_back(new test_dsv4_hc_post(1, 1));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17));
    test_cases.emplace_back(new test_dsv4_hc_post(128, 257));
    test_cases.emplace_back(new test_dsv4_hc_post(4096, 21));
    test_cases.emplace_back(new test_dsv4_hc_post(31,   17,  true));
    test_cases.emplace_back(new test_dsv4_hc_post(4096, 21,  true));
    test_cases.emplace_back(new test_dsv4_hc_post(31,   17,  false, true));
    test_cases.emplace_back(new test_dsv4_hc_post(4096, 21,  true,  true));
    test_cases.emplace_back(new test_dsv4_hc_post(31,   17,  false, true, true));
    test_cases.emplace_back(new test_dsv4_hc_post(128,  256, true,  true, true));

    // glu ops
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (int v : {0, 1}) {
            for (int op = 0; op < GGML_GLU_OP_COUNT; op++) {
                if (op == GGML_GLU_OP_SWIGLU_OAI) {
                    // SWIGLU_OAI is handled separately
                    continue;
                }

                for (bool swapped : {false, true}) {
                    test_cases.emplace_back(new test_glu((ggml_glu_op) op, type, { 128, 2, 2, 2 }, v, swapped));
                    test_cases.emplace_back(new test_glu((ggml_glu_op) op, type, { 5, 7, 11, 13 }, v, swapped));
                }

                test_cases.emplace_back(new test_glu_split((ggml_glu_op) op, type, { 128, 2, 2, 2 }, v));
                test_cases.emplace_back(new test_glu_split((ggml_glu_op) op, type, { 5, 7, 11, 13 }, v));
            }
        }
    }

    for (int v : {0, 1}) {
        for (float alpha : {.5f, 1.702f}) {
            for (float limit : {2.0f, 7.0f}) {
                test_cases.emplace_back(new test_swiglu_oai(GGML_TYPE_F32, { 128, 2, 2, 2 }, v, alpha, limit));
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q4_0}) {
        test_cases.emplace_back(new test_get_rows(type, 300*256,   5,         4,   1,   2, false));
        test_cases.emplace_back(new test_get_rows(type,     256,   80000, 70000,   2,   1, false));
        test_cases.emplace_back(new test_get_rows(type,     256,   5,         4, 700, 100, false));
    }

    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F32, 1, 8, 2, 1, 1, false));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F32, 256, 5, 4, 1, 2, false, true));
    for (ggml_type type : all_types) {
        for (int b : {1, 7}) {
            for (bool v : {false, true}) {
                test_cases.emplace_back(new test_get_rows(type, 256, 5, 4, b, 1, v));
            }
        }
    }
    for (int b : {1, 7}) {
        for (bool v : {false, true}) {
            test_cases.emplace_back(new test_get_rows(GGML_TYPE_I32, 256, 5, 4, b, 1, v));
        }
    }

    test_cases.emplace_back(new test_get_rows_back(GGML_TYPE_F32, 1, 8, 2, 1, false));
    test_cases.emplace_back(new test_get_rows_back(GGML_TYPE_F32, 1, 70000, 4, 1, false)); // row count > CUDA grid-y limit (65535)
    for (ggml_type type : all_types) {
        for (bool v : {false, true}) {
            test_cases.emplace_back(new test_get_rows_back(type, 256, 5, 4, 1, v));
        }
    }
    for (bool v : {false, true}) {
        test_cases.emplace_back(new test_get_rows_back(GGML_TYPE_I32, 256, 5, 4, 1, v));
    }

    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_I32, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_I32, { 256, 5, 1, 3 }, { 1, 1, }, 1, false));
    for (ggml_type src_type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (ggml_type type : all_types) {
            for (int b : {1, 7}) {
                for (bool v : {false, true}) {
                    test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 256, 5,  b, 3 }, { 1, 1, }, 1, v));
                    test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 256, 11, 1, b }, { 2, 3, }, 7, v));

                    test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 3*ggml_blck_size(type), 3, b, 1 }, { 2, 3, }, 2, v));

                    if (ggml_blck_size(type) == 1) {
                        test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 31, 3, b, 1 }, { 2, 3, }, 2, v));
                        test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 33, 5, 1, b }, { 2, 3, }, 1, v));
                    }
                }
            }
        }
    }
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I32, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, true));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I32, { 1, 8, 1, 3 }, { 1, 1 }, 2, true));

    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            for (int ne2 : {1, 8, 512}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 1 }, mode));
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 3 }, mode));
            }
        }
    }

    for (ggml_type type_input : {GGML_TYPE_F32}) {
        for (ggml_op_pool pool_type : {GGML_OP_POOL_AVG, GGML_OP_POOL_MAX}) {
            for (int k0 : {1, 3}) {
                for (int k1 : {1, 3}) {
                    for (int s0 : {1, 2}) {
                        for (int s1 : {1, 2}) {
                            for (int p0 : {0, 1}) {
                                for (int p1 : {0, 1}) {
                                    test_cases.emplace_back(new test_pool2d(pool_type, type_input, {10, 10, 3, 1}, k0, k1, s0, s1, p0, p1));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type_input : {GGML_TYPE_F32}) {
        for (ggml_op_pool pool_type : {GGML_OP_POOL_AVG, GGML_OP_POOL_MAX}) {
            for (int k0 : {1, 2, 3}) {
                for (int s0 : {1, 2, 3}) {
                    for (int p0 : {0, 1, 2, 3}) {
                        test_cases.emplace_back(new test_pool1d(pool_type, type_input, { 10,  3, 2, 1 }, k0, s0, p0));
                        test_cases.emplace_back(new test_pool1d(pool_type, type_input, { 11,  1, 3, 2 }, k0, s0, p0));
                        test_cases.emplace_back(new test_pool1d(pool_type, type_input, { 128, 2, 1, 3 }, k0, s0, p0));
                    }
                }
            }
        }
    }

#if 0
    // >4GB im2col destination. Too slow to run by default.
    // Test cases taken from Wan2.1 T2V 1.3B.
    test_cases.emplace_back(new test_im2col   (GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {832, 480, 192, 4}, {3, 3, 192, 96}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {834, 482, 6, 96},  {3, 3,3, 9216}, 96, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
#endif

    // im2col 1D
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {3000, 128, 1, 1}, {3, 128, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {3000, 128, 1, 1}, {3, 128, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {3000, 128, 1, 1}, {3, 128, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {3000, 384, 1, 1}, {3, 384,  384, 1}, 1, 0, 1, 0, 1, 0, false));
    for (int s0 : {1, 3}) {
        for (int p0 : {0, 3}) {
            for (int d0 : {1, 3}) {
                test_cases.emplace_back(new test_im2col(
                    GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {20, 2, 2, 1}, {3, 2, 2, 1},
                    s0, 0, p0, 0, d0, 0, false));
            }
        }
    }

    // im2col 2D
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F16));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    for (int s0 : {1, 3}) {
        for (int s1 : {1, 3}) {
            for (int p0 : {0, 3}) {
                for (int p1 : {0, 3}) {
                    for (int d0 : {1, 3}) {
                        for (int d1 : {1, 3}) {
                            test_cases.emplace_back(new test_im2col(
                                GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {20, 20, 2, 2}, {3, 3, 2, 2},
                                s0, s1, p0, p1, d0, d1, true));
                        }
                    }
                }
            }
        }
    }

    // extra tests for im2col 2D
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 32}, {3, 3, 1, 32}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 32}, {3, 3, 2, 32}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 1024}, {3, 3, 1, 1024}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 1024}, {3, 3, 2, 1024}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 2048}, {3, 3, 1, 2048}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 2048}, {3, 3, 2, 2048}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 2560}, {3, 3, 1, 2560}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 2560}, {3, 3, 2, 2560}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {5, 5, 1, 32}, {3, 4, 1, 32}, 1, 1, 0, 0, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {2, 2, 1536, 729}, {2, 2, 1536, 4096}, 1, 1, 0, 0, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {128, 128, 1, 2}, {32, 33, 1, 2}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {128, 128, 2, 1}, {33, 34, 2, 1}, 1, 1, 1, 1, 1, 1, true));

    // im2col 3D
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    for (int s0 : {1, 3}) {
        for (int s1 : {1, 3}) {
            for (int s2 : {1, 3}) {
                for (int p0 : {0, 3}) {
                    for (int p1 : {0, 3}) {
                        for (int p2 : {0, 3}) {
                            for (int d0 : {1, 3}) {
                                for (int d1 : {1, 3}) {
                                    for (int d2 : {1, 3}) {
                                        for (int IC : {1, 3}) {
                                            for (bool v : {false, true}) {
                                                test_cases.emplace_back(new test_im2col_3d(
                                                    GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {20, 20, 10, 3}, {3, 3, 3, 3},
                                                    IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, v));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

// Conv_2D test cases
#ifdef DETAILED_TESTS
    // Probably we do not have enough time to execute these in the pipeline.
    uint32_t iwh_idx  = 0;
    uint32_t kwh_idx  = 1;
    uint32_t Cout_idx = 2;
    uint32_t Cin_idx  = 3;
    uint32_t B_idx    = 4;

    std::vector<std::array<int, 5>> cases = {
  //{IWH, KWH, Cout, Cin, B}
  // K=CRS=NPQ=4096 conv_2d matmul performance
        {19,   4, 4096, 256, 16},
 // K=128, CRS=128, NPQ=4096
        { 19,  4, 128,  8,   16},
 // K=130, CRS=128, NPQ=4096
        { 19,  4, 130,  8,   16},
 // Edge case: K x CRS is small
        { 19,  2, 4,    4,   16},
 // A ConvNet's first layer
        { 224, 3, 8,    3,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel
        { 224, 2, 8,    1,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel, several images in the batch
        { 224, 2, 8,    1,   8 },
 // A middle layer of a ConvNet
        { 58,  3, 64,   32,  1 },
 // A middle layer of a ConvNet, several images in the batch
        { 58,  3, 64,   32,  8 },
 // A deep layer of a ConvNet, several images in the batch
        { 16,  3, 256,  128, 8 }
    };

    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (auto act_case : cases) {
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, false));  // bool cwhn = false
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, true));  // bool cwhn = true
        }
    }
#endif

    // CONV_2D:
    auto calc_conv_output_size = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
        return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
    };

    //uint32_t s0 = 3;
    uint32_t s1 = 5;
    uint32_t p0 = 5;
    //uint32_t p1 = 2;
    uint32_t d0 = 2;
    uint32_t d1 = 4;

    for (uint32_t s0 : { 1, 3 }) {
        for (uint32_t p1 : { 2, 5 }) {
            for (uint32_t Cin : { 1, 25 }) {
                for (uint32_t Cout : { 1, 12 }) {
                    for (uint32_t KH : { 1, 2, 3, 11 }) {
                        for (uint32_t KW : { 1, 2, 3, 11 }) {
                            for (uint32_t H : { 1, 133 }) {
                                for (uint32_t W : { 1, 141 }) {
                                    if (calc_conv_output_size(W, KW, s0, p0, d0) > 0 &&
                                        calc_conv_output_size(H, KH, s1, p1, d1) > 0) {
                                        for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                                            test_cases.emplace_back(new test_conv_2d(
                                                { W, H, Cin, 2 }, { KW, KH, Cin, Cout }, kernel_type, s0, s1, p0, p1, d0, d1, false)); // bool cwhn = false
                                            test_cases.emplace_back(new test_conv_2d(
                                                { W, H, Cin, 2 }, { KW, KH, Cin, Cout }, kernel_type, s0, s1, p0, p1, d0, d1, true));  // bool cwhn = true
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_2d({ 256, 256, 192, 1 }, { 3, 3, 192, 96 }, kernel_type, 1, 1, 1, 1, 1, 1, false)); // bool cwhn = false
        test_cases.emplace_back(new test_conv_2d({ 256, 256, 192, 1 }, { 3, 3, 192, 96 }, kernel_type, 1, 1, 1, 1, 1, 1, true));  // bool cwhn = true
    }

    // sycl backend will limit task global_range < MAX_INT
    // test cases for 2D im2col with large input W and H (occurs in stable-diffusion)
    // however these cases need to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // these cases are verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {1024, 1024, 256, 1}, {3, 3, 256, 1}, 1, 1, 1, 1, 1, 1, true));
    // test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {1024, 1024, 256, 1}, {3, 3, 256, 1}, 1, 1, 1, 1, 1, 1, true));

    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F32, 1, 0, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F32, 1, 0, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F32, 2, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F32, 2, 1, 1, true));

    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F16, 1, 0, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F16, 1, 0, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F16, 2, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F16, 2, 1, 1, true));

    // CONV_3D
    auto calc_conv_output_size_3d = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
        return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
    };

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int N : {1, 2}) {
            for (int IC : {1, 3}) {
                for (int OC : {1, 4}) {
                    for (int s0 : {1, 2}) {
                        for (int p1 : {0, 1}) {
                            for (int d2 : {1, 2}) {
                                int64_t IW = 20, IH = 22, ID = 18;
                                int64_t KW = 3,  KH = 3,  KD = 3;
                                int s1 = s0, s2 = s0;
                                int p0 = p1, p2 = p1;
                                int d0 = d2, d1 = d2;

                                if (calc_conv_output_size_3d(IW, KW, s0, p0, d0) <= 0 ||
                                    calc_conv_output_size_3d(IH, KH, s1, p1, d1) <= 0 ||
                                    calc_conv_output_size_3d(ID, KD, s2, p2, d2) <= 0) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_conv_3d(
                                    N, IC, ID, IH, IW,
                                    OC, KD, KH, KW,
                                    s0, s1, s2, p0, p1, p2, d0, d1, d2,
                                    kernel_type));

                                // Asymmetric kernel and params
                                int64_t asym_KW = 5, asym_KH = 1, asym_KD = 3;
                                int asym_s0 = 2, asym_s1 = 1, asym_s2 = 1;
                                int asym_p0 = 2, asym_p1 = 0, asym_p2 = 1;
                                int asym_d0 = 1, asym_d1 = 1, asym_d2 = 2;

                                if (calc_conv_output_size_3d(IW, asym_KW, asym_s0, asym_p0, asym_d0) <= 0 ||
                                    calc_conv_output_size_3d(IH, asym_KH, asym_s1, asym_p1, asym_d1) <= 0 ||
                                    calc_conv_output_size_3d(ID, asym_KD, asym_s2, asym_p2, asym_d2) <= 0) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_conv_3d(
                                    N, IC, ID, IH, IW,
                                    OC, asym_KD, asym_KH, asym_KW,
                                    asym_s0, asym_s1, asym_s2, asym_p0, asym_p1, asym_p2, asym_d0, asym_d1, asym_d2,
                                    kernel_type));
                            }
                        }
                    }
                }
            }
        }
        // Case with kernel size 1
        test_cases.emplace_back(new test_conv_3d(1, 4, 8, 8, 8, 8, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
    }

    for(uint32_t Cout : {1, 9}){
        for(uint32_t Cin : {1, 7}){
            for(uint32_t K : {1, 3, 1337}){
                for(uint32_t L : {1, 2, 13}){
                    for(uint32_t s0: {1, 2, 3}){
                        test_cases.emplace_back(new test_conv_transpose_1d({L,Cin,1,1}, {K,Cout,Cin,1}, s0, 0, 1));
                    }
                }
            }
        }
    }

    test_cases.emplace_back(new test_conv_transpose_1d());
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {2,3,2,1}, 3, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {2,3,2,1}, 2, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {2,3,2,1}, 1, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {3,2,2,1}, 2, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {3,2,2,1}, 1, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {3,1,2,1}, 1, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({2,1,1,1}, {3,1,1,1}, 1, 0, 1));

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        // ConvTranspose1d expressed as mul_mat + col2im (DAC decoder upsampling)
        test_cases.emplace_back(new test_col2im_1d(type, 16, 32, 197, 8, 0)); // kernel = 2*stride
        test_cases.emplace_back(new test_col2im_1d(type, 4, 3, 7, 2, 0));
        test_cases.emplace_back(new test_col2im_1d(type, 1, 5, 13, 1, 0));    // stride 1, no overlap
        test_cases.emplace_back(new test_col2im_1d(type, 6, 4, 11, 3, 1));    // with cropping
        test_cases.emplace_back(new test_col2im_1d(type, 2, 3, 9, 3, 0));     // kernel < stride, gap positions are zeroed
        test_cases.emplace_back(new test_col2im_1d(type, 5, 4, 11, 2, 0));    // kernel not a multiple of stride, alternating overlap
        test_cases.emplace_back(new test_col2im_1d(type, 8, 4, 13, 4, 2));    // padding = stride/2 (DAC causal cropping)
        test_cases.emplace_back(new test_col2im_1d(type, 4, 3, 1, 2, 0));     // single column, pure kernel unfold
        test_cases.emplace_back(new test_col2im_1d(type, 16, 1, 197, 8, 0));   // OC = 1, mono output stage
        test_cases.emplace_back(new test_col2im_1d(type, 1, 5, 13, 3, 0));     // K = 1 with stride > 1, sparse scatter
        test_cases.emplace_back(new test_col2im_1d(type, 8, 2, 3, 2, 5));      // cropping eats most of the signal, T_out = 2
    }

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_transpose_2d({3, 2, 3, 1}, {2, 2, 1, 3}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({10, 10, 9, 1}, {3, 3, 1, 9}, 2, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({129, 63, 35, 1}, {3, 3, 48, 35}, 1, kernel_type));
    }

    test_cases.emplace_back(new test_count_equal(GGML_TYPE_F32, {4,  500, 1, 1}));
    test_cases.emplace_back(new test_count_equal(GGML_TYPE_F32, {4, 5000, 1, 1}));

    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32,    1, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32,  513, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {100,  10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1024, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1024, 12, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {2000, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {5438,  3, 1, 1}));

    for (int ne3 : {1, 3}) { // CUDA backward pass only supports ne3 == 1
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {2, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 2, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 1, 2, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 1, 1, 2}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F16, {10, 5, 4, ne3}, {2, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_I32, {10, 5, 4, ne3}, {2, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_I16, {10, 5, 4, ne3}, {1, 1, 1, 2}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_BF16, {10, 5, 4, ne3}, {2, 1, 1, 1}));
    }

    for (bool view : {false, true}) {
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 1, 1, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {2, 1, 1, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 2, 1, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 1, 2, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 1, 1, 2}, view));
    }

    test_cases.emplace_back(new test_dup(GGML_TYPE_F32));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F16));
    test_cases.emplace_back(new test_dup(GGML_TYPE_I32));
    test_cases.emplace_back(new test_dup(GGML_TYPE_I16));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F32, {10, 10, 5, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F16, {10, 10, 5, 1}, {0, 2, 1, 3})); // dup by rows
    test_cases.emplace_back(new test_dup(GGML_TYPE_F32, {10, 10, 5, 1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F16, {10, 10, 5, 1}, {1, 0, 2, 3})); // dup dst not-contiguous
    test_cases.emplace_back(new test_dup(GGML_TYPE_I16, {10,  8, 3, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_dup(GGML_TYPE_I16, {10,  8, 3, 1}, {1, 2, 0, 3}));

    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        test_cases.emplace_back(new test_set(GGML_TYPE_F32, GGML_TYPE_F32, {6, 5, 4, 3}, dim, false));
        test_cases.emplace_back(new test_set(GGML_TYPE_F32, GGML_TYPE_F32, {6, 5, 4, 3}, dim, true));
    }

    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        test_cases.emplace_back(new test_set(GGML_TYPE_I32, GGML_TYPE_I32, {6, 5, 4, 3}, dim, false));
        test_cases.emplace_back(new test_set(GGML_TYPE_I32, GGML_TYPE_I32, {6, 5, 4, 3}, dim, true));
    }

    // same-type copy
    for (ggml_type type : all_types) {
        const auto nk = ggml_blck_size(type);

        for (int k = 1; k < 4; ++k) {
            test_cases.emplace_back(new test_cpy(type, type, {k*nk, 2, 3, 4}));
            test_cases.emplace_back(new test_cpy(type, type, {k*nk, 2, 3, 4}, {-1,-1,-1,-1}, {0, 2, 1, 3}));
            test_cases.emplace_back(new test_cpy(type, type, {k*nk, 2, 3, 4}, {-1,-1,-1,-1}, {0, 3, 1, 2}, {0, 2, 1, 3}));
        }
    }

    for (ggml_type type_src : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
        for (ggml_type type_dst : all_types) {
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 4, 4, 4}));
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 2, 3, 4}, {-1,-1,-1,-1}, {0, 2, 1, 3})); // cpy by rows
        }
    }
    for (ggml_type type_src : all_types) {
        for (ggml_type type_dst : {GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 4, 4, 4}));
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 2, 3, 4}, {-1,-1,-1,-1}, {0, 2, 1, 3})); // cpy by rows
        }
    }
    for (ggml_type type_src : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (ggml_type type_dst : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3})); // cpy not-contiguous
        }
    }
    // quant block count not a multiple of the kernel block size
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_Q4_0, {96, 1, 1, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_F32, {96, 1, 1, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_I32, {256, 2, 3, 4}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_I32, {256, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_F32, {256, 2, 3, 4}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_F32, {256, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {256, 4, 3, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 4, 3, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 4, 3, 3}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {256, 4, 3, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_I32, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_I32, {256, 1, 4, 1}, {-1,-1,-1,-1}, {1, 2, 0, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 1, 4, 1}, {-1,-1,-1,-1}, {1, 2, 0, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {2, 2097121, 1, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {2, 2, 524281, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {128, 2, 3, 1}, {128, 2, 3, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {128, 4, 3, 1})); // strided dst
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {128, 2, 3, 1}, {128, 2, 3, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {128, 4, 3, 1})); // strided dst

    // CPY - different src/dst shapes (reshaping via CPY)
    // Use permutations of {3, 5, 7, 32}. Total elements: 3*5*7*32 = 3360.
    // Each src permutation is tested against canonical sorted and reverse dst (skip self).
    {
        std::array<int64_t, 4> dims = {3, 5, 7, 32};
        std::sort(dims.begin(), dims.end());
        std::array<int64_t, 4> canonical = dims;
        std::array<int64_t, 4> reversed  = {32, 7, 5, 3};
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::array<int64_t, 4> cur = dims;
            do {
                if (cur != canonical) {
                    test_cases.emplace_back(new test_cpy(type, type, cur, canonical));
                }
                if (cur != reversed) {
                    test_cases.emplace_back(new test_cpy(type, type, cur, reversed));
                }
                if (cur[0] == 32 && type == GGML_TYPE_F32) {
                    if (canonical[0] == 32) {
                        test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cur, canonical));
                    }
                    if (reversed[0] == 32) {
                        test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cur, reversed));
                    }
                }
                std::next_permutation(cur.begin(), cur.end());
            } while (cur != canonical);
        }
    }

    for (ggml_type type_dst : { GGML_TYPE_F32, GGML_TYPE_I32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool use_view_slice : { true, false }) {
            for (std::array<int64_t, 4> ne : std::initializer_list<std::array<int64_t, 4>>{ {2, 1, 1, 1}, {2, 1, 3, 5},
                {2, 3, 5, 7}, {1, 4, 4, 1}, {1, 8, 17, 1}, {10, 10, 10, 1} }) {
                if (use_view_slice && (type_dst == GGML_TYPE_F16 || type_dst == GGML_TYPE_BF16)) {
                    continue; // TODO: add after WebGPU is fixed
                }
                test_cases.emplace_back(new test_cont(type_dst, ne, use_view_slice));
            }
        }
    }

    auto add_test_bin_bcast = [&](ggml_type type, std::array<int64_t, 4> ne, std::array<int, 4> nr, bool perm1 = false, bool src_overlap = false) {
        for (auto op : {ggml_add, ggml_sub, ggml_mul, ggml_div}) {
            test_cases.emplace_back(new test_bin_bcast(op, type, ne, nr, 1, perm1, src_overlap));
        }
    };
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (bool perm1 : {false, true}) {
            add_test_bin_bcast(type, {1,  1,   8,   1}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {1,  1,   1,   1}, {32, 1, 1, 1}, perm1);
            add_test_bin_bcast(type, {1,  1, 320, 320}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   1,   1}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   1}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {2,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  2, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 2, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 1, 2}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 2, 2}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  2, 2, 2}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {2,  2, 2, 2}, perm1);
        }

        // src_overlap
        add_test_bin_bcast(type, {10, 5, 4, 6}, {1, 1, 1, 1}, false, true);
        add_test_bin_bcast(type, {10, 5, 4, 5}, {1, 1, 1, 1}, false, true);
        add_test_bin_bcast(type, {1, 1, 120, 120}, {1, 1, 1, 1}, false, true);
        add_test_bin_bcast(type, {1, 1, 4, 320}, {1, 1, 1, 1}, false, true);

        // test case for k_bin_bcast_unravel in CUDA backend
        add_test_bin_bcast(type, {1, 1, 65536, 1}, {256, 1, 1, 1});

        // stable diffusion
        add_test_bin_bcast(type, {1280, 1, 1, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {1280, 1, 1, 1}, {1, 16, 16, 1});
        add_test_bin_bcast(type, {1280, 16, 16, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {1280, 1, 1, 1}, {1, 256, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1280, 1}, {16, 16, 1, 1});
        add_test_bin_bcast(type, {16, 16, 1280, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1920, 1}, {16, 16, 1, 1});
        add_test_bin_bcast(type, {1, 1, 2560, 1}, {16, 16, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1280, 1}, {32, 32, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1920, 1}, {32, 32, 1, 1});
        add_test_bin_bcast(type, {1, 1, 640, 1}, {32, 32, 1, 1});
        add_test_bin_bcast(type, {5120, 1, 1, 1}, {1, 256, 1, 1});
        add_test_bin_bcast(type, {640, 1, 1, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {64, 262144, 1, 1}, {1, 1, 1, 1});
        //add_test_bin_bcast(type, {3, 3, 2560, 1280}, {1, 1, 1, 1});
        //add_test_bin_bcast(type, {3, 3, 2560, 1280}, {2, 1, 1, 1});
    }

    // single inplace tests, especially important for WebGPU backend since kernels for inplace vs. not are different
    test_cases.emplace_back(new test_bin_bcast(ggml_add_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));
    test_cases.emplace_back(new test_bin_bcast(ggml_mul_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));
    test_cases.emplace_back(new test_bin_bcast(ggml_sub_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));
    test_cases.emplace_back(new test_bin_bcast(ggml_div_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));

    // fusion
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {2, 1, 1, 1}, 2));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 2, 1, 1}, 3));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {1, 1, 2, 1}, 4));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 2}, 5));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {1, 1, 2, 2}, 6));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {1, 2, 2, 2}, 7));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {2, 2, 2, 2}, 8));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));

    test_cases.emplace_back(new test_scale());
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {10, 10, 10, 10}, 2.0f, 1.0f));
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {10, 10, 10, 10}, 2.0f, 1.0f, true)); // inplace test
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {100, 10, 10, 10}, 2.0f, 1.0f));
    test_cases.emplace_back(new test_softcap(GGML_TYPE_F32, {10, 10, 10, 10}, 50.0f));
    test_cases.emplace_back(new test_silu_back());

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 10.f }) {
        for (uint32_t n : { 64, 1025 }) {
            for (bool v : { false, true }) {
                test_cases.emplace_back(new test_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
                test_cases.emplace_back(new test_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
            }
            test_cases.emplace_back(new test_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, false, eps, true));
            test_cases.emplace_back(new test_rms_norm_back(GGML_TYPE_F32, { n, 5, 4, 3 }, eps));
            test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, true));
        }
        // row lengths that are not a multiple of 32, for the scalar (33) and float4 (132, 260) paths
        for (uint32_t n : { 33, 132, 260 }) {
            for (bool v : { false, true }) {
                test_cases.emplace_back(new test_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
                test_cases.emplace_back(new test_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
            }
        }
    }

    // in-place tests
    test_cases.emplace_back(new test_rms_norm(GGML_TYPE_F32, {64, 5, 4, 3}, false, 1e-6f, true));

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 1.0f }) {
        for (uint32_t n : { 64, 1025 }) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
        }
    }
    for (uint32_t n : {1, 511, 1025, 8192, 33*512}) {
        for (bool multi_add : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false, multi_add));
        }
        test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false));
    }

    for (auto multi_add : {false, true}) {
        for (auto set_rows : {false, true}) {
            for (auto broadcast : {false, true}) {
                for (auto rope : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 1, 1, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 1, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 5, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 50, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 50, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                }
            }
        }
    }
    for (int64_t d_conv : {3, 4, 9}) {
        for (int64_t d_inner: {1, 31, 32, 33, 1024, 1536, 2048}) {
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
            // long token (n_t > 32, exercises the long_token kernel path)
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
        }
    }
    // decode-stack: conv-state snapshot (register-resident, ssm_conv_state_f32) boundary
    // positions with two sequences (commit 37b894dc0): first token of the conv window
    // (n_tokens=1) and a full snapshot window (n_tokens=4 == d_conv)
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {4, 1024, 2, 1}, {4, 1024, 1, 1})); // snapshot window start, 2 seqs
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {7, 1024, 2, 1}, {4, 1024, 1, 1})); // full snapshot window (n_t=4), 2 seqs

    // fused ssm_conv + (optional) bias_add + silu. The bias-only graph (no silu) is intentionally
    // not tested since there's no fusion for that pattern in ggml_cuda_can_fuse.
    for (int64_t d_conv : {3, 4, 9}) {
        for (int64_t d_inner : {1024, 1536, 2048}) {
            for (bool fuse_bias : {false, true}) {
                // short token path (n_t <= 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                // long token path (n_t > 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
            }
        }
    }

    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 16, 1, 1024, 1, 32, 4)); // Mamba-1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 32, 4)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64,  8, 2, 32, 4)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 128, 4, 4, 16, 2, true)); // x/B/C overlap
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 256, 1)); // Nemotron-9B SSD path
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 512, 1)); // Nemotron-9B SSD multi-chunk (2 aligned chunks)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 80, 8, 300, 2)); // Mamba-2 SSD multi-chunk (partial 2nd chunk, 2 seqs)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 4, 2, false, /*K=*/4)); // Mamba-2 rollback snapshots
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, false, /*K=*/3)); // Mamba-2 rollback overflow
    test_cases.emplace_back(new test_ssm_scan_rollback(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, /*K=*/3)); // rollback snapshots match prefix states
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 64, 4)); // Metal SSD one chunk MMA only, no seq tail
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 65, 2)); // SSD one chunk + 1-token sequential tail
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 128, 2)); // SSD multi-chunk, no tail (exercises the chunk-to-chunk state handoff)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 128, 2, false, /*K=*/1, /*weak_decay=*/true)); // SSD multi-chunk, carried state not numerically negligible

    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 128, 4));

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 32, 1, 32)); // too small (N<64)
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 1, 1024)); // too big (N>512)

#if 0
    // > 4GB A matrix. Too slow to be enabled by default.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16,  900000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000, 96, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  1, 2592, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 2, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 1, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 1, 5120, {128, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 512, 5120, {128, 1}, {1, 1}));
#endif

    for (ggml_type type_a : all_types) {
        for (int i = 1; i < 10; ++i) {
            test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  i, 1*256, { 1,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 12,  i, 2*256, { 2,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 11,  i, 3*256, { 1,  3}, {5, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 13,  i, 4*256, { 2,  3}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 17,  i, 31*256, { 4,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 18,  i, 32*256, { 1,  1}, {8, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 19,  i, 33*256, { 1,  1}, {1, 1}));
        }
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    for (int64_t n : {127, 128, 129, 255, 256, 257, 512, 768}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, n, 5120, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 129, n, 5120, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 5120, 512, 5120, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));

    // shared activation quantization hazards (CUDA MMQ): in-place write between
    // two MUL_MATs on the same input, and the same input consumed with mixed
    // quantized weight types. Campaign geometry (K=5120, T=512) so the CUDA
    // backend takes the plain MMQ path (ne11 >= 128, K a multiple of QK8_1_MMQ).
    test_cases.emplace_back(new test_mul_mat_shared_input_inplace(GGML_TYPE_Q8_0, 1024, 5120, 512));
    test_cases.emplace_back(new test_mul_mat_shared_input_inplace(GGML_TYPE_Q4_K, 1024, 5120, 512));
    test_cases.emplace_back(new test_mul_mat_shared_input(1024, 5120, 512));
    test_cases.emplace_back(new test_mul_mat_shared_input_replay(GGML_TYPE_Q8_0, 1024, 5120, 512));
    test_cases.emplace_back(new test_mul_mat_shared_input_replay(GGML_TYPE_Q4_K, 1024, 5120, 512));
    // MMVQ (decode-path) shared activation quantization
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_input(1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_input(1024, 6144));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_exact(1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_exact(1024, 17408));
    for (int n : {6, 7, 8}) {
        test_cases.emplace_back(new test_mul_mat_id_mmvq_shared_fallback(GGML_TYPE_Q3_K, 4, 1, 512, n, 256));
    }
    test_cases.emplace_back(new test_mul_mat_id_mmvq_shared_fallback(GGML_TYPE_IQ1_M, 8, 2, 512, 16, 256));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_inplace(GGML_TYPE_Q4_K, 1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_inplace(GGML_TYPE_Q8_0, 1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_replay(GGML_TYPE_Q4_K, 1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_replay(GGML_TYPE_Q8_0, 1024, 5120));

    // CUDA few-row MMQ: 1 to 4 column groups, 32-row tiles (6170 rows), K = 18 units (uneven over the warps) and 9 units
    // (one unit per ring stage, which the 2-unit stages decline)
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        for (int64_t k : {4608, 2304}) {
            test_cases.emplace_back(new test_mul_mat_few(type_a, 1000,  8, k));
            test_cases.emplace_back(new test_mul_mat_few(type_a, 6170, 13, k));
            test_cases.emplace_back(new test_mul_mat_few(type_a, 1000, 21, k));
            test_cases.emplace_back(new test_mul_mat_few(type_a, 1000, 30, k));
        }
    }
    // model-sized rows, weights in a weights buffer (Q8_0: the SoA reader where the layout is on) and src1 of +1 / -1,
    // compared with the kernel-off path to fp32 rounding; every column count class and the partial groups
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL}) {
        for (int64_t n : {2, 5, 8, 9, 13, 16, 17, 21, 24, 25, 29, 32}) {
            test_cases.emplace_back(new test_mul_mat_few(type_a, 1000, n, 5120, true, true));
        }
        test_cases.emplace_back(new test_mul_mat_few(type_a, 6170, 12, 5120, true, true));
        test_cases.emplace_back(new test_mul_mat_few(type_a, 520, 6, 17408, true, true));
    }
    // Q8_0 in the GGUF layout (a compute-buffer weight is never repacked), broadcast and batched src0 / src1
    for (int64_t n : {5, 13, 21}) {
        test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 1000, n, 5120, false, true));
    }
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K, 64, 13, 4608, false, true, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q6_K, 63,  5, 2304, false, true, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 63,  5, 4608, false, true, {3, 2}, {2, 2}));
    // the kernel's SoA Q8_0 reader against its GGUF reader, bit for bit, for 1, 2 and 3 column groups
    for (int64_t t : {2, 8, 9, 16, 17, 24, 25, 32}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_bitwise(1024, 5120, t, true));
    }
    // declined: a row length under 2048 (no route starts below it), a row that is not a whole number of ring stages,
    // more than 32 columns, one column, and the cells GB10 leaves to MMVQ / MMQ (a weight of under 256 rows, Q6_K rows
    // of 8192 values or more up to 8 columns, such Q8_0 rows from 17 columns and Q4_K rows from 25). These keep MMVQ /
    // MMQ, bit for bit.
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K,  520, 29, 17408, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K,   48,  4,  5120, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q6_K,  520,  4, 17408, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0,  520, 21, 17408, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q6_K, 1000,  4, 1792, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 1000,  4, 1792, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K, 1000,  4, 2304, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 1000, 12, 2304, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K, 1000, 33, 5120, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 1000, 48, 5120, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K, 1000,  1, 5120, true));
    // the route table against its written-out list, and the two shapes the kernel declines before any shape check: an
    // F16 src1 (inside the routes case) and a weight view that is not 16-byte aligned
    test_cases.emplace_back(new test_mul_mat_few_routes());
    test_cases.emplace_back(new test_mul_mat_few_unaligned_view(1000,  4, 5120));
    test_cases.emplace_back(new test_mul_mat_few_unaligned_view(1000, 13, 5120));
    // the src1 image of a few-row batch is shared by the mat-muls of one input with the same layout, and is neither kept
    // across an in-graph write into the input nor across graph evaluations
    for (int64_t t : {4, 13, 21}) {
        test_cases.emplace_back(new test_mul_mat_few_shared(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 1000, 5120, t));
        test_cases.emplace_back(new test_mul_mat_few_shared(GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, 1000, 5120, t));
        test_cases.emplace_back(new test_mul_mat_few_shared(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 1000, 5120, t));
        for (ggml_type type_w : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat_shared_input_inplace(type_w, 1024, 5120, t));
            test_cases.emplace_back(new test_mul_mat_shared_input_replay(type_w, 1024, 5120, t));
        }
    }

    // Q8_0 SoA layout (CUDA sm_120 and GB10 by default; not supported elsewhere): bitwise
    // A/B of the SoA readers against the GGUF readers (t 1..8 MMVQ, 9/512 MMQ; K 256 is the
    // smallest eligible K, 5120 a production shape).
    for (int64_t t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 512}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_bitwise(1024, 256, t));
        // 4864 = 19 units of 256: a row length few-row MMQ declines up to 16 rows, so MMVQ and MMQ keep these cases
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_bitwise(1024, t > 1 && t <= 9 ? 4864 : 5120, t));
    }
    // SoA GEMM at the Qwen3.8 Q8_0 shapes, the split-K shape n = 1024 and sliced batches
    // (3072 = 2048 + a 1024 tail); t = 2049 pads its 1-token tail on GB10 and reads through SoA MMQ on sm_120.
    // A planted-bug build (-DGGML_CUDA_SOA_GEMM_PLANT=1) must fail every GEMM case.
    for (int64_t t : {2048, 4096}) {
        for (int64_t nk : {5120, 17408}) {
            test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(nk, 5120, t));
        }
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(5120, 6144, t));
    }
    for (int64_t t : {2048, 3072}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(1024, 5120, t));
    }
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(5120, 5120, 3072));
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(5120, 5120, 2049));
    // ragged and short batches: GEMM on GB10 at or above its minimum (padded to whole token tiles), SoA MMQ elsewhere
    for (int64_t t : {64, 255, 256, 300, 1000, 2044, 3000}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(5120, 5120, t));
    }
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(1024, 5120, 700));
    // actual-server's 2044-token chunk on the Qwen3.8 ffn_up/gate shape (GEMM on GB10) and on a 1024-row K/V projection
    // (SoA MMQ on GB10, below its 2048-token minimum for narrow weights)
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(17408, 5120, 2044));
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(1024, 5120, 2044));
    // the shared X cache at ragged batches (t = 3000 is sliced and bypasses it)
    for (int64_t t : {300, 1000, 2044, 3000}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_shared_x(5120, 5120, t));
    }
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_batch_invariance(1024, 5120));
    // a 2044-token batch (actual-server's last prompt chunk) against the same rows of a 2048-token batch
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_batch_invariance(5120, 5120, 2048, 4));
    // a 4044-token batch: a 2048 slice and a ragged 1996-token tail, split-K (n = 1024) through the padded fold
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_batch_invariance(1024, 5120, 4096, 52));
    for (int64_t t : {1, 4, 2044, 2048, 3072, 4096}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(2048, 4096, t));
    }
    for (int64_t t : {2048, 3072, 4096}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(2048, 4096, t, true));
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn_exact(2048, 4096, t));
    }
    // fused-gate MMQ on 188 SMs (RTX PRO 6000) and plain MMQ on 70 (RTX PRO 4000), then the other way round (the
    // t = 2044 case above takes it on 70 and 188 but not on 170, see mmq_fusion_fills_waves)
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(2048, 12032, 64));
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(2048, 8960, 64));
    // ring routing (GB10, sm_120): 2049 and 2100 are a 2048 slice plus a 128-token padded tail slice that keeps the barrier
    // loop on both; 3072 is two ring slices; 900 pads to 1024 (Q8_0 GB10); 300 pads to 384 (Q4_K: below GB10's 512);
    // 2304 has a 256-token tail (a ring slice on sm_120 only); n = 1024 runs split-K. On sm_120 the SoA GEMM takes only
    // whole-tile batches of >= 2048 tokens and the int8 Q4_K GEMM only whole 2048-token slices (-1 = not taken there).
    for (auto [n, t, rings, rings_sm120] : std::vector<std::array<int64_t, 4>>{
             { 5120, 2048, 1, 1 }, { 5120, 2049, 1, -1 }, { 5120, 3072, 2, 2 }, { 5120, 900, 1, -1 }, { 5120, 768, 0, -1 },
             { 1024, 3072, 2, 2 }, { 5120, 2176, 1, 1 }, { 5120, 2304, 1, 2 } }) {
        test_cases.emplace_back(new test_mul_mat_gemm_ring(GGML_TYPE_Q8_0, n, 5120, t, rings, rings_sm120));
    }
    for (auto [n, t, rings, rings_sm120] : std::vector<std::array<int64_t, 4>>{
             { 2048, 2048, 1, 1 }, { 2048, 2100, 1, -1 }, { 2048, 512, 1, -1 }, { 2048, 300, 0, -1 }, { 5120, 3072, 2, -1 },
             { 2048, 256, 0, -1 }, { 2048, 4096, 2, 2 } }) {
        test_cases.emplace_back(new test_mul_mat_gemm_ring(GGML_TYPE_Q4_K, n, 5120, t, rings, rings_sm120));
    }
    // int8 Q4_K GEMM (GB10 and sm_120 default): plain, ragged (2044, 2100, 3000: padded tail slice), 2 and 3 slices,
    // split-K (k = 17408 at n = 2048), and the FFN arm with Q4_K and Q6_K ffn_down. On sm_120 only the multiples of
    // 2048 take it; every other batch must stay off it (a 3000-token batch's 952-token tail keeps master's route).
    for (int64_t t : {256, 300, 1000, 2044, 2048, 2100, 3000, 4096, 6144}) {
        test_cases.emplace_back(new test_mul_mat_q4k_gemm(2048, 5120, t));
    }
    test_cases.emplace_back(new test_mul_mat_q4k_gemm(2048, 17408, 2048));
    test_cases.emplace_back(new test_mul_mat_q4k_gemm(5120, 6144, 2048));
    for (ggml_type dt : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int64_t t : {512, 700, 2044, 2048, 3072, 4096}) {
            test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, 4096, t, dt));
        }
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, 4096, 2048, dt, true));
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, 4096, 3000, dt, true));
        test_cases.emplace_back(new test_mul_mat_q4k_ffn_exact(2048, 4096, 3072, dt));
        test_cases.emplace_back(new test_mul_mat_q4k_ffn_exact(2048, 4096, 4096, dt));
    }
    // gate/up narrower than 2048 rows still take the dual tile (no row floor there; faster than master's route)
    for (int64_t t : {512, 2048}) {
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, 1536, t, GGML_TYPE_Q4_K));
    }
    for (int64_t t : {512, 2048}) {
        test_cases.emplace_back(new test_mul_mat_q4k_view(2048, 5120, t));
    }
    test_cases.emplace_back(new test_get_rows_q8_0_soa());
    test_cases.emplace_back(new test_q8_0_soa_tensor_io());
    // CUDA-graph interactions of the SoA layout: replay across a weight layout change
    // (partial and full rewrite) and a repack refused during capture. Both need
    // GGML_CUDA_GRAPHS=ON builds; on the GPU host they run with the SoA subset.
    test_cases.emplace_back(new test_q8_0_soa_graph_replay());
    test_cases.emplace_back(new test_q8_0_soa_capture_refusal());

    // decode-stack mmvq regressions (Q4_K/Q6_K/Q8_0 mul_mat_vector_q, n <= 8):
    // - odd weight-row counts m in {33, 129} so the last CUDA block has
    //   inactive rows whose weight reads must be bounded (96987e458)
    // - k with a tail vs the 512-element MATRIX_ROW_PADDING of the quantized
    //   activation row: Q4_K/Q6_K need k % 256 == 0 (256 and 768), Q8_0 allows
    //   any k % 32 == 0 (256+32 and 512+32)
    for (ggml_type type_w : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        const std::vector<int64_t> ks = type_w == GGML_TYPE_Q8_0
            ? std::vector<int64_t>({256 + 32, 2*256 + 32})
            : std::vector<int64_t>({1*256, 3*256});
        for (int64_t n : {1, 3, 8}) {
            for (int64_t m : {33, 129}) {
                for (int64_t k : ks) {
                    test_cases.emplace_back(new test_mul_mat(type_w, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
        }
    }

    // adjacent Q4_K matvec pair on one src1 (activation reuse), and the
    // in-place src1 overwrite variant that must not reuse the stale activation
    test_cases.emplace_back(new test_mul_mat_vec_pair(1*256, 129, 0));
    test_cases.emplace_back(new test_mul_mat_vec_pair(1*256, 129, 1));
    test_cases.emplace_back(new test_mul_mat_vec_pair(5120, 129, 0));
    test_cases.emplace_back(new test_mul_mat_vec_pair(5120, 129, 1));

    // m == 1, with n on both sides of MMVF_MAX_BATCH_SIZE (8): mmvf below, operand swap above
    for (int64_t n : {1, 7, 8, 9, 16, 128, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, n, 2048, {1, 1}, {1, 1}));
    }

    // few src1 rows (speculative verify): odd m, a single K block, long K, every tile width, broadcast batches
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{40, 32}, {100, 96}, {1000, 5120}, {3000, 1024}, {6144, 5120}, {17408, 512}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 64, n, 256, {3, 2}, {2, 1}));
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                                 GGML_TYPE_Q8_0, GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                                 GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_TQ2_0,
                                 GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                                 GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 48,  n, 2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3000, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4100, n, 256,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64,  n, 256, {3, 2}, {2, 1}));
            // a K that is not a multiple of the 64-weight chunk takes the other kernels
            if (96 % ggml_blck_size(type_a) == 0) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, 96, {1, 1}, {1, 1}));
            }
        }
        // the widest tiles with two src1 tiles, and src1 rows padded in memory
        for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 8192, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280));
        }
        // a src1 with a nonzero mean, for the zero points and mins of quantized src0 types
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
            test_cases.emplace_back(new test_mul_mat_pos(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
        }
    }

    // Routed few-row MMQ: K-split with broadcast src1, row-split K=512 with ragged experts, and strided expert rows.
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, true,   72, 13, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32,  4, 2, false, 202, 24,  512));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32,  16, 4, true,  72, 13, 2048, 80));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 8, false, 72, 16, 2048));
    // An offset into valid expert IDs exercises an unaligned ids->data pointer without unsupported sentinels.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 16, 4, true, 72, 13, 2048, 0, true, false));

#if 0
    {
        // Test paths in OpenCL
        std::vector<int> ns = {32, 64, 128, 256, 512, 1024, 4096};
        std::vector<int> ks = {896, 1536, 4096};
        for (auto n : ns) {
            for (auto k : ks) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1024, n, k, {1, 1}, {1, 1}));
            }
        }
    }
#endif

#if 1
    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::vector<int> ks = { 256 };
            if (ggml_blck_size(type_a) == 1) {
                ks.push_back(4);
            }
            for (auto k : ks) {
                // test cases without permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {3, 2}, {2, 2}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 2}));

                // test cases with permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
            }

            // test cases with large ne00/ne10 to cover stream-k fixup
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, 1024, {3, 2}, {1, 1}));

            // test cases with large batch size
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 8, 256, {1536, 1}, {1, 1}));
        }
    }

    // BF16 is absent from base_types: add the 3 standard non-contig permutations explicitly
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            if (ggml_blck_size(type_a) != 256) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, ggml_blck_size(type_a), {1,  1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, 256, {1,  1}, {1, 1}));
        }
    }
#else
    // m = a rows
    // n = b rows
    // k = cols
    std::uniform_int_distribution<> dist_m(1, 128);
    std::uniform_int_distribution<> dist_n(16, 128);
    std::uniform_int_distribution<> dist_k(1, 16);
    for (int i = 0; i < 1000; i++) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                int m = dist_m(rng);
                int n = dist_n(rng);
                int k = dist_k(rng) * ggml_blck_size(type_a);
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, m, n, k, { 1,  1}, {1, 1}));
            }
        }
    }
#endif

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,  128, { 8,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,  128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 45, 128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 45,  64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 193, {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 67,  {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 32, 32, { 1,  1}, {1, 1}, {0, 1, 2, 3}, 64, 3));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, 77, {12,1}, {1,1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 576, 512, 576, {1,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 1, 2048, 8192, {1,  1}, {1, 1}));
    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1, 64, 256, {1,  1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6, 4096, 5120, {1, 1}, {1, 1}));
    // sm_120 ne11 >= 2048 K-quant route (the fused kernel by default, dequant + f16 cuBLAS with
    // GGML_CUDA_Q4K_F16_FUSED=0) and the GB10 one (the fused kernel by default, MMQ with GGML_CUDA_Q4K_F16_FUSED=0).
    // The fused kernel tiles 256 tokens x 128 weight rows and uses stream-K when the T tiles leave a last wave under
    // half full: T > n_sm and 0 < T % n_sm < n_sm / 2. Comments give the mode on 188 SMs (RTX PRO 6000) and on 70.
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        // T = 32: plain
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 512, 2048, 1024, {1, 1}, {1, 1}));
        // ragged token count, T = 54: plain for Q4_K; Q6_K is declined (k / 256 % 4 != 0): dequant + cuBLAS on
        // sm_120, MMQ on GB10
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 768, 2085, 512, {1, 1}, {1, 1}));
        // m % 128 != 0: declined (dequant + cuBLAS on sm_120, MMQ on GB10)
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 320, 2048, 512, {1, 1}, {1, 1}));
        // ragged token count, T = 288: plain on 188 SMs (288 % 188 = 100), stream-K on 70
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4096, 2085, 1024, {1, 1}, {1, 1}));
        // T = 224 and T = 384: stream-K on both 188 and 70 SMs
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3584, 2048, 1024, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 6144, 2048, 2048, {1, 1}, {1, 1}));
        // exact decode check (test_mul_mat_kq_exact): plain (T = 36), and stream-K on 188 and 70 SMs (T = 224)
        test_cases.emplace_back(new test_mul_mat_kq_exact(type_a, 512, 2085, 1024));
        test_cases.emplace_back(new test_mul_mat_kq_exact(type_a, 3584, 2048, 1024));
        // GB10 and sm_120 route (test_mul_mat_kq_route): taken by the fused kernel, then declined by precision, weight rows,
        // activation batches and activation layout
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 512, 2048, 1024, 1, false, false, true));
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 512, 2048, 1024, 1, true,  false, false));
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 320, 2048, 1024, 1, false, false, false));
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 256, 2048, 1024, 2, false, false, false));
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 512, 2048, 1024, 1, false, true,  false));
    }
    // Q6_K with K % 1024 != 0 (Qwen2.5-7B attn_v, K = 3584): declined; Q4_K takes the same shape
    test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q6_K, 512, 2048, 3584, 1, false, false, false));
    test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q4_K, 512, 2048, 3584, 1, false, false, true));
    // GB10 Q6_K below 2048 tokens (kqf16_gb10_min_ne11): 2048+ weight rows take the fused GEMM from 256 tokens (one
    // tile column at 256, ragged tails, stream-K at 10240 x 512: T = 160 on GB10's 48 SMs), 1024-row weights from 1536;
    // sm_120 keeps MMQ there. Exact decode checks at 1024 and a ragged 1100 tokens.
    for (int64_t n : {255, 256, 300, 512, 700, 1100, 2044}) {
        test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q6_K, 2048, n, 1024, n >= 256, false));
    }
    test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q6_K, 10240, 512, 1024, true, false));
    for (int64_t n : {512, 1535, 1536, 2044}) {
        test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q6_K, 1024, n, 1024, n >= 1536, false));
    }
    // Q4_K keeps its 2048-token minimum (1024 rows: not the int8 Q4_K GEMM's either)
    test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q4_K, 1024, 512, 1024, false, false));
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q6_K, 2048, 1100, 1024));
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q6_K, 2048, 1024, 1024));
    for (int m : {16, 32, 48, 64, 65}) {
        for (int n : {127, 128, 129, 512}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, n, 256, {1, 1}, {1, 1}));
        }
    }
    for (int n : {512, 2048}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 48, n, 5120, {1, 1}, {1, 1}));
    }
    // Metal int8 Q8_0 GEMM: fused gate/up + swiglu + ffn_down quantization (token tails, both node orders, exactness)
    for (int t : {64, 200, 2048}) {
        test_cases.emplace_back(new test_q8_0_ffn_swiglu(1024, 2048, t, 0));
        test_cases.emplace_back(new test_q8_0_ffn_swiglu(1024, 2048, t, 2));
    }
    test_cases.emplace_back(new test_q8_0_ffn_swiglu(1024, 2048, 200, 1));
    // n_ff = n_embd/4 (a 2048 -> 512 shared expert): the int8 image of x and its scales exceed the swiglu tensor
    for (int t : {128, 2048}) {
        test_cases.emplace_back(new test_q8_0_ffn_swiglu(2048, 512, t, 3));
    }
    test_cases.emplace_back(new test_q8_0_ffn_swiglu(1024, 2048, 200, 4));
    test_cases.emplace_back(new test_q8_0_ffn_swiglu(5120, 17408, 128, 2));
    // Metal int8 Q8_0 GEMM (GGML_METAL_Q8_0_INT8): token tails, long K, the 64-row granularity
    for (int n : {64, 67, 200}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 192, n, 17408, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 320, 2048, 1024, {1, 1}, {1, 1}));
    // zero / outlier / tiny activation blocks in a row-padded src1, two mul_mats sharing inputs (concurrent
    // encoding, scratch reuse), and a strided src1
    for (int mode : {0, 1}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_blocks(128, 200, 1024, 256, mode));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 256, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 2));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 256, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280, 1));
    // Metal Q4_K/Q6_K tensor GEMM (GGML_METAL_Q4K_TENSOR): token tails (64, 67, 200), long K, 64-row granularity,
    // a row-padded src1 (k_v), and its exactness against kernel_mul_mm (decode: one-hot b; activations: general b)
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int n : {64, 67, 200}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 192, n, 17408, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 320, 2048, 1024, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 128, 256, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280, 1));
        test_cases.emplace_back(new test_mul_mat_kq_exact(type_a, 192, 512, 512));
        test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 192, 200, 1024));
        test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 512, 2085, 1024));
        // 17-64 tokens: the 32- and 64-token tiles (GGML_METAL_Q4KT_MIN_NE11)
        for (int64_t n : {17, 32, 33, 48, 64}) {
            test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 192, n, 1024));
        }
        // weight rows not a multiple of 64 (the GDN alpha/beta projections: 48), below 64 tokens only
        test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 48, 32, 1024));
        test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 80, 48, 1024));
    }
    // Metal Q8_0 tensor GEMM (GGML_METAL_Q8_0_TENSOR): the Q8_0 shapes above (token tails at K = 17408, 320 rows,
    // the row-padded src1) plus its exactness against kernel_mul_mm, with K = 96 and 160 (not a multiple of 64:
    // never the int8 path) and a 2085-token tail
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q8_0, 192, 512, 512));
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q8_0, 128, 200, 96));
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 192, 200, 1024));
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 512, 2085, 1024));
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 128, 200, 160));
    for (int64_t n : {17, 32, 33, 48, 64}) {
        test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 192, n, 1024));
    }
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 48, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 80, 48, 1024));
    // K = 32: master never runs kernel_mul_mm below K = 64, so the tensor GEMM must not take it either
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q8_0, 128, 64, 32));
    // f32 output larger than 2 GiB (262144 x 2176): Q8_0 tensor GEMM tile stores past 2 GiB must not wrap
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 262144, 2176, 256, {1, 1}, {1, 1}));


    // K not a multiple of 32
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  65, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32, 588, {1, 1}, {1, 1})); // 14*14*3, e.g. conv_2d im2col
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {4, 1}, {1, 1}));

#if 0
    // test the mat-mat path for Metal
    for (int k = 1; k < 512; ++k) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
    }
#endif

    for (auto bs2 : {1,3}) {
        for (auto bs : {1,2,4,8}) {
            for (auto nr : {1,4}) {
                for (uint32_t m = 0; m < 2; ++m) {
                    for (uint32_t k = 0; k < 2; ++k) {
                        for (ggml_type type: {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1056 + m, 1, 128 + k,  {bs,  bs2}, {nr, 1}, {0, 2, 1, 3}));
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 128 + m,  1, 1056 + k, {bs,  bs2}, {nr, 1}, {0, 1, 2, 3}, 2*1056 + k));
                        }
                    }
                }
            }
        }
    }

    // sycl backend will limit task global_range < MAX_INT
    // test case for f16-type-convert-to-fp32 kernel with large k under fp32 compute dtype (occurs in stable-diffusion)
    // however this case needs to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // this case is verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 512, 262144, 9216, {1, 1}, {1, 1}));

    // test large experts*tokens
    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 2, 2, b, 32, 8192, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
    }

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, 1));
    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3));

    // gpt-oss issue with Vulkan mmq_id
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 64, 16, 3*ggml_blck_size(type_a)));
    }

    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (bool b : {false, true}) {
                        for (int n : {1, 4, 5, 17, 32, 129}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4}) {
                for (int n_used : {2}) {
                    for (bool b : {false}) {
                        for (int n : {1, 32}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    for (int bs : {1, 4, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                // test with mul after (ffn_moe_weighted)
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1, true));
            }
        }
    }

    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 16}) {
                for (int k : {1, 16}) {
                    for (int bs2 : {1, 3}) {
                        for (int bs3 : {1, 3}) {
                            for (int nr2 : {1, 2}) {
                                for (int nr3 : {1, 2}) {
                                    test_cases.emplace_back(new test_out_prod(type_a, type_b, 256, n, k, {bs2, bs3}, {nr2, nr3}));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ne2 sweep to cover the cublasSgemmStridedBatched path (dps2 == 1, ne2 > 1)
    for (int64_t ne2 : {1, 8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {ne2, 1}, {1, 1}));
    }

    // nr2 sweep to cover the cublasSgemmBatched pointer-array path (dps2 > 1)
    for (int64_t nr2 : {8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {1, 1}, {nr2, 1}));
    }

    // add_id
    for (ggml_type type_a : {GGML_TYPE_F32}) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (int n_embd : {32, 129}) {
                        for (int n_token : {1, 32, 129}) {
                            test_cases.emplace_back(new test_add_id(type_a, type_b, n_embd, n_mats, n_used, n_token));
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_sqr       (type));
        test_cases.emplace_back(new test_sqrt      (type));
        test_cases.emplace_back(new test_log       (type));
        test_cases.emplace_back(new test_sin       (type));
        test_cases.emplace_back(new test_cos       (type));
        test_cases.emplace_back(new test_clamp     (type));
        test_cases.emplace_back(new test_leaky_relu(type));
        test_cases.emplace_back(new test_floor     (type));
        test_cases.emplace_back(new test_ceil      (type));
        test_cases.emplace_back(new test_round     (type));
        test_cases.emplace_back(new test_trunc     (type));
        test_cases.emplace_back(new test_sqr       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_sqr       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_sqrt      (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_sqrt      (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_log       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_log       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_sin       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_sin       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_cos       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_cos       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_clamp     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_clamp     (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_leaky_relu(type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_leaky_relu(type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_floor     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_floor     (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_ceil      (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_ceil      (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_round     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_round     (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_trunc     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_trunc     (type, {1024, 1024, 1, 1}));
    }

    test_cases.emplace_back(new test_diag_mask_inf(GGML_TYPE_F32, {10, 10, 1, 1}, 5));
    test_cases.emplace_back(new test_diag_mask_inf(GGML_TYPE_F32, {10, 10, 3, 1}, 5));
    test_cases.emplace_back(new test_diag_mask_inf(GGML_TYPE_F32, {10, 10, 3, 2}, 5));

#if 0
    std::uniform_int_distribution<> dist_ne1(1, 50);
    int exponent = 1;
    while (exponent < (1 << 17)) {
        std::uniform_int_distribution<> dist_ne0(exponent, 2*exponent);

        for (int n = 0; n < 10; ++n) {
            int64_t ne0 = dist_ne0(rng);
            int64_t ne1 = dist_ne1(rng);
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, GGML_TYPE_F32, {ne0, ne1, 1, 1}, n/2 == 0, 0.1f, ne0 < 1000 ? 4.0f : 0.0f));
        }

        exponent <<= 1;
    }
#endif
    for (int64_t ne0 : {1, 3, 4, 8}) {
        for (bool mask : {false, true}) {
            for (bool sinks : {false, true}) {
                for (float max_bias : {0.0f, 8.0f}) {
                    if (!mask && max_bias > 0.0f) continue;
                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0, 37, 2, 3}, mask, sinks, GGML_TYPE_F16, {1, 1}, 0.1f, max_bias));
                }
            }
        }
    }
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4, 37, 2, 3}, true, true, GGML_TYPE_F16, {2, 3}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4, 300000, 1, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    for (bool mask : {false, true}) {
        for (bool sinks : {false, true}) {
            for (float max_bias : {0.0f, 8.0f}) {
                if (!mask && max_bias > 0.0f) continue;
                for (float scale : {1.0f, 0.1f}) {
                    for (int64_t ne0 : {16, 1024}) {
                        for (int64_t ne1 : {16, 1024}) {
                            if (mask) {
                                for (ggml_type m_prec : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));

                                    if (ne0 <= 32 && ne1 <= 32) {
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 3}, mask, sinks, m_prec, {3, 1}, scale, max_bias));
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {2, 3}, scale, max_bias));
                                    }
                                }
                            } else {
                                /* The precision of mask here doesn't matter as boolean mask is false */
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                            }
                        }
                    }
                }
            }
            // inplace tests
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f, true));
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f, true));
        }
    }
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, false, true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 1, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 4, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {643251, 3, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));

    for (float max_bias : {0.0f, 8.0f}) {
        for (float scale : {1.0f, 0.1f}) {
            for (int64_t ne0 : {16, 1024}) {
                for (int64_t ne1 : {16, 1024}) {
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   2, 3}, scale, max_bias));
                }
            }
        }
    }

    for (bool fw : {true, false}) { // fw == forward
        bool all = true;

        for (float fs : { 1.0f, 1.4245f }) {
            for (float ef : { 0.0f, 0.7465f }) {
                for (float af : { 1.0f, 1.4245f }) {
                    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                        for (bool ff : {false, true}) { // freq_factors
                            for (float v : { 0, 1 }) {
                                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 7B

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  40, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 13B
                                    test_cases.emplace_back(new test_rope(type, {128,  52, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 30B
                                    test_cases.emplace_back(new test_rope(type, {128,  64, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 65B
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, { 64,   1, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,  71, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,   8, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (stablelm)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 16, 16, 8192, 1},  16, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                                    test_cases.emplace_back(new test_rope(type, {128,  16, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen3vl)
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw));
                                }

                                test_cases.emplace_back(new test_rope(type, { 64, 128, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)
                            }

                            // build_rope_2d-style: ROPE on a non-contiguous view
                            // that starts at a non-zero offset along dim 0
                            // (e.g. gemma4v vision second-half view).
                            for (int rmode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION }) {
                                test_cases.emplace_back(new test_rope(type, { 36, 16, 2457, 1}, 36, rmode, 512, fs, ef, af, ff, 2, fw));
                            }
                        }

                        all = false;
                    }
                }
            }
        }
    }

    // single inplace test per type/mode/ff
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
            for (bool ff : {false, true}) {
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 3}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
            }
        }
    }

    // rotated dims window at an offset (ggml_rope_set_offset), not supported for vision mode
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (bool fw : {true, false}) { // fw == forward
            for (bool ff : {false, true}) {
                test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NORMAL, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NEOX,   512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 12, 2, 1}, 24, GGML_ROPE_TYPE_MROPE,  512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 12, 2, 1}, 24, GGML_ROPE_TYPE_IMROPE, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
            }
        }
        // inplace with an offset
        test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NEOX, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, true, 32));
    }

    for (int v : { 0, 1, 2, 3 }) {
        for (int dim : { 0, 1, 2, 3, }) {
            test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_F16, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_BF16, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I8, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I16, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I32, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I64, {11, 12, 13, 14}, 7, dim, v));
        }
    }

    for (ggml_type type_a : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0 }) {
        for (int v : { 0, 4, 8, 12 }) {
            for (int dim : { 0, 1, 2, 3, }) {
                test_cases.emplace_back(new test_concat(type_a, {128, 12, 13, 14}, dim == 0 ? 256 : 7, dim, v));
            }
        }
    }

    // few long rows, which backends may split across workgroups
    for (int dim : { 0, 1 }) {
        test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {98304, 8, 1, 1}, dim == 0 ? 288 : 2, dim, 0));
        test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {20000, 3, 2, 1}, dim == 0 ? 333 : 1, dim, 1));
        test_cases.emplace_back(new test_concat(GGML_TYPE_Q8_0, {8192, 2, 1, 1}, dim == 0 ? 4096 : 1, dim, 0));
    }

    for (ggml_sort_order order : {GGML_SORT_ORDER_ASC, GGML_SORT_ORDER_DESC}) {
        for (uint32_t i = 4; i <= 1024*1024; i *= 2) {
            test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {i-1, 1, 1, 1}));
            test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {i, 1, 1, 1}));
        }
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {16, 10, 10, 10}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {60, 10, 10, 10}, order)); // qwen
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1023, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1024, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1025, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1025, 256, 1, 1}, order)); // test ceildiv in CUDA's CUB's DeviceSegmentedSort
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2047, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2048, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2049, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2, 8, 8192, 1}, order)); // bailingmoe2 (group selection)
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2048, 512, 1, 1}, order)); // test CUDA dispatching to radix sort for nrows > = 1 in graph mode
    }

    for (int n = 1; n < 5; ++n) {
        for (int k = 1; k <= n; ++k) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {n, 2, 1, 3}, k, true));
        }
    }
    for (int i = 0; i < 20; ++i) {
        for (int k : {1, 2, 3, 7, 15, 100, 500, 1023, 9999}) {
            if (k <= 1<<i) {
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {(1<<i), 1, 1, 1}, k));
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {(1<<i) + 11, 1, 2, 1}, k));
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {(1<<i) + 11, 1, 2, 1}, k, true));
            }
        }
    }
    for (int k : {4, 8, 16, 32}) {
        for (int nrows : {1, 8, 16}) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {202048, nrows, 1, 1}, k));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {151936, nrows, 1, 1}, k));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {8192,   nrows, 1, 1}, k));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {8193,   nrows, 1, 1}, k));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {8192,   nrows, 1, 1}, k, true));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {202048, nrows, 1, 1}, k, true));
        }
    }

    for (int k : {1, 2, 3, 7, 15}) {
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {16, 10, 10, 10}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {60, 10, 10, 10}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1023, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1024, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1025, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {16384, 1, 1, 1}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2047, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2048, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2049, 2, 1, 3}, k));
    }

    // exhaustive top_k tests
    //for (int i = 1; i < 9999; ++i) {
    //    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {i, 2, 1, 3}, rand() % i + 1));
    //}

    for (ggml_scale_mode mode : {GGML_SCALE_MODE_NEAREST, GGML_SCALE_MODE_BILINEAR, GGML_SCALE_MODE_BICUBIC, ggml_scale_mode(GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS)}) {
        test_cases.emplace_back(new test_upscale(GGML_TYPE_F32, {512, 512, 3, 2}, 2, mode));
        test_cases.emplace_back(new test_upscale(GGML_TYPE_F32, {512, 512, 3, 2}, 2, mode, true));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {2, 5,  7, 11}, {5, 7, 11, 13}, mode));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {5, 7, 11, 13}, {2, 5,  7, 11}, mode));
    }
    for (ggml_scale_mode mode : {GGML_SCALE_MODE_BILINEAR, GGML_SCALE_MODE_BICUBIC}) {
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {2, 5, 7, 11}, {5, 7, 11, 13}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS)));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {1, 4, 3, 2}, {2, 8, 3, 2}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS)));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {4, 1, 3, 2}, {1, 1, 3, 2}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS)));
    }

    test_cases.emplace_back(new test_sum());
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 2, 1, 3}));  // row-contiguous but non-contiguous
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mean());
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 33, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 33, 256, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32769, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32, 256, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32768, 1, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 1, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 1024, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 256, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 256, 1, 1 }, { 1, 0, 2, 3 })); // sum dst not-contiguous
    test_cases.emplace_back(new test_sum_rows());
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 11, 5, 6, 3 }, true, false));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 11, 5, 6, 3 }, false, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 11, 5, 6, 3 }, true, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 16, 5, 6, 3 }, true, false));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 16, 5, 6, 3 }, false, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 16, 5, 6, 3 }, true, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 33, 1, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 33, 1024, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 33, 256, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 1, 37, 2, 3 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 4, 37, 2, 3 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 8, 37, 2, 3 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 4, 300000, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 17, 65537, 1, 1 }));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {64, 64, 320, 1}));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {9, 9, 1280, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {64, 64, 320, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {9, 9, 1280, 1}));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 1, 1}, {256, 16, 1, 1}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, 1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, 2));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {64, 16, 2, 3}, 3));

    test_cases.emplace_back(new test_pad());
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {33, 17, 2, 1}, 4, 3, true)); // circular
    test_cases.emplace_back(new test_pad_ext());
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1024, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1024, 2, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1024, 16, 1, 1}, 0, 1, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1023, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1023, 8, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1025, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1025, 8, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {2048, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {2048, 4, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {2049, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {100, 1, 1, 1}, 100, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {100, 1, 1, 1}, 0, 100, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {100, 100, 1, 1}, 50, 50, false));

    test_cases.emplace_back(new test_pad_reflect_1d());
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 384, 4, 1}));
    test_cases.emplace_back(new test_roll());
    test_cases.emplace_back(new test_roll(3, -2, 1, -1, true));
    test_cases.emplace_back(new test_arange());
    test_cases.emplace_back(new test_arange(GGML_TYPE_F32, 0.0f, 1048576.0f, 1.0f));
    test_cases.emplace_back(new test_timestep_embedding());
    test_cases.emplace_back(new test_leaky_relu());

    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 10, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 127, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 128, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 128, 128, 4, 4 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 255, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 256, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 511, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 512, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 1023, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 1024, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2047, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2048, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 201*1204, 1, 1, 1 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 312*1205, 1, 1, 1 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 20481, 4, 1, 1 }));

    test_cases.emplace_back(new test_xielu());
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F16));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F32, { 512, 16, 1, 1 }));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F16, { 512, 16, 1, 1 }));

    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_LOWER));
    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_LOWER_DIAG));
    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_UPPER));
    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_UPPER_DIAG));

    test_cases.emplace_back(new test_fill(0.0f));
    test_cases.emplace_back(new test_fill(2.0f, GGML_TYPE_F32, { 303, 207, 11, 3 }));
    test_cases.emplace_back(new test_fill(-152.0f, GGML_TYPE_F32, { 800, 600, 4, 4 }));
    test_cases.emplace_back(new test_fill(3.5f, GGML_TYPE_F32, { 2048, 512, 2, 2 }));

    test_cases.emplace_back(new test_diag());
    test_cases.emplace_back(new test_diag(GGML_TYPE_F32, { 79, 1, 19, 13 }));
    test_cases.emplace_back(new test_diag(GGML_TYPE_F32, { 256, 1, 8, 16 }));

    test_cases.emplace_back(new test_solve_tri());
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 11, 11, 1, 1 }, { 5, 11, 1, 1 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 17, 17, 2, 4 }, { 9, 17, 2, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 30, 30, 7, 1 }, { 8, 30, 7, 1 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 42, 42, 5, 2 }, { 10, 42, 5, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 2, 2 }, { 10, 64, 2, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 2, 2 }, { 64, 64, 2, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 79, 79, 5, 3 }, { 417, 79, 5, 3 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 2 }, { 32, 128, 4, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 2, 8 }, { 80, 80, 2, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 2, 8 }, { 79, 80, 2, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 2, 8 }, { 81, 80, 2, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 8, 8 }, { 80, 80, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 8, 8 }, { 79, 80, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 8, 8 }, { 81, 80, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 84, 84, 4, 4 }, { 32, 84, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 95, 95, 8, 8 }, { 40, 95, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 100, 100, 4, 4 }, { 41, 100, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 4 }, { 31, 128, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 4 }, { 32, 128, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 3, 4 }, { 32, 128, 3, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 1 }, { 32, 128, 4, 1 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 4, 4 }, { 200, 64, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 4, 4 }, { 384, 64, 4, 4 }));

    for (int tfrm : {0, 1, 2}) {
        for (bool circular : {false, true}) {
            test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {512, 512, 1, 1}, 0, 1, 0, 1, 0, 0, 0, 0, tfrm, circular));
            test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {11, 22, 33, 44}, 1, 2, 3, 4, 5, 6, 7, 8, tfrm, circular));
        }
    }

    // prefill-shaped cases with long KV (nb >= 32, kv >= 1024): covers the
    // XMX/GEMM-accelerated SYCL FA path which only activates for these shapes.
    for (int kv : { 1024, 2048, }) {
        for (int hs : { 64, 128, 256, }) {
            for (int nb : { 32, 64, }) {
                for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 8, {4, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV));
                }
            }
        }
    }

    for (int hsk : { 40, 64, 72, 80, 96, 128, 192, 256, 320, 512, 576 }) {
        for (int hsv : { 40, 64, 72, 80, 96, 128, 192, 256, 512 }) {
            if (hsk != 192 && hsk != 320 && hsk != 576 && hsk != hsv) continue;
            if (hsk == 192 && (hsv != 128 && hsv != 192)) continue;
            if (hsk == 576 && hsv != 512) continue; // DeepSeek MLA
            if (hsk == 320 && hsv != 256) continue; // Mistral4 MLA

            for (bool mask : { true, false } ) {
                for (bool sinks : { true, false } ) {
                    for (float max_bias : { 0.0f, 8.0f }) {
                        if (!mask && max_bias > 0.0f) continue;
                        for (float logit_softcap : {0.0f, 10.0f}) {
                            if (hsk != 128 && logit_softcap != 0.0f) continue;
                            for (int nh : { 1, 4 }) {
                                if (nh == 1 && hsk != 320 && hsk != 576) continue;
                                for (int nr3 : { 1, 3, }) {
                                    if (hsk > 64 && nr3 > 1) continue; // skip broadcast for large head sizes
                                    for (int nr2 : { 1, 4, 8, 12, 16, 20, 32 }) {
                                        if (nr2 ==  8 && hsk != 192) continue;
                                        if (nr2 == 12 && hsk != 128) continue;
                                        if (nr2 == 16 && hsk != 192) continue;
                                        if (nr2 == 20 && (nh != 1 || hsk != 576)) continue;
                                        if (nr2 == 32 && (nh != 1 || hsk != 320)) continue;
                                        //for (int kv : { 1, 17, 31, 33, 61, 113, 65, 127, 129, 130, 255, 260, 371, 380, 407, 512, 1024, }) {
                                        for (int kv : { 113, 512, 1024, }) {
                                            if (nr2 != 1 && kv != 512) continue;
                                            for (int nb : { 1, 3, 32, 75, }) {
                                                for (ggml_prec prec : {GGML_PREC_F32, GGML_PREC_DEFAULT}) {
                                                    if (hsk != 128 && prec == GGML_PREC_DEFAULT) continue;
                                                    for (ggml_type type_KV : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                                                        if (type_KV != GGML_TYPE_F16 && hsk != 64 && hsk != 72) continue;
                                                        // DeepSeek MLA: the V cache is a sub-view of the K cache
                                                        const bool v_is_view_of_k = hsk == 576;
                                                        test_cases.emplace_back(new test_flash_attn_ext(
                                                                    hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV, {0, 1, 2, 3}, true, v_is_view_of_k));
                                                        // run fewer test cases permuted
                                                        if (mask == true && max_bias == 0.0f && logit_softcap == 0 && kv == 512) {
                                                            test_cases.emplace_back(new test_flash_attn_ext(
                                                                        hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV, {0, 2, 1, 3}, true, v_is_view_of_k));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // mixed quant and Q1_0 test cases
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 256, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 128, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 64, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 128, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 64, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_F16));

    // sequences attending over streams picked by index: decode rows, short runs and prompt-sized batches, with streams
    // in and out of order, inside and outside of the K and V views
    for (int64_t hs : { 64, 128, 256 }) {
        for (int64_t nb : { 1, 4, 35 }) {
            for (int64_t kv : { 113, 512, 1024 }) {
                test_cases.emplace_back(new test_flash_attn_ext_kv_streams(hs, 4, 4, kv, nb, { 1, 3, 4, 6 }));
                test_cases.emplace_back(new test_flash_attn_ext_kv_streams(hs, 4, 1, kv, nb, { 7, 2 }));
            }
        }
    }
    // row-list decode through one shared F16 K/V cache, including the Qwen QSA shape
    for (int64_t n_slices : {1, 3, 8}) {
        test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 16384, 2304, 1, n_slices));
        test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 4,  5000,  512, 2, n_slices));
    }

    test_cases.emplace_back(new test_flash_attn_ext_kv_streams(256, 4, 4, 4096, 1, { 0, 1, 2, 3 }));
    test_cases.emplace_back(new test_flash_attn_ext_kv_streams(256, 4, 4, 4096, 1, { 5, 0, 7, 2, 6 }));
    test_cases.emplace_back(new test_flash_attn_ext_kv_streams(256, 4, 4,  768, 1, { 63, 0, 17, 40, 41, 3, 9, 28, 55, 54, 12, 30, 31, 62, 5, 22 }, 64));

    // q8_0 KV cases: decode and prompt batches, KV pad, permuted KV, feature flags, and long context
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 2},  1025,   1, true, true,  8, 30, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1025,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 16384,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));

    // head 256 at GQA ratio 6 (Qwen3.5/3.8): prompt batches take the unpadded GQA tiles on GB10
    for (int64_t nb : { 1024, 1029, 2048 }) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 2048, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
    // the same against the padded tiles bit for bit; without a mask or with KV not a multiple of 256 launch_fattn runs
    // Stream-K, so the route must decline
    for (int64_t nb : { 1024, 2048 }) {
        test_cases.emplace_back(new test_flash_attn_ext_gqa_nopad(2048, nb, true,  1, true));
        test_cases.emplace_back(new test_flash_attn_ext_gqa_nopad(2048, nb, false, 1, false));
        test_cases.emplace_back(new test_flash_attn_ext_gqa_nopad(2049, nb, true,  1, false));
        test_cases.emplace_back(new test_flash_attn_ext_gqa_nopad(2048, nb, true,  2, true));
    }

    // MLA shape: the V cache is a sub-view of the K cache, with quantized KV
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1},  113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 1024,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));

    // more V-is-sub-view-of-K cases: other head shapes, and full views with equal head sizes
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, {8, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1},  512, 8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(64,  64,  4, {1, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));

    // large-KV F16 cases (Qwen3.6-27B geometry and a llama-class control): the upstream matrix
    // stops at kv=1024, blind to long-context FA bugs (e.g. the oneDNN SDPA ordering race on BMG).
    for (int64_t kv : { 4096, 16384 }) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, 512, true, false, 0, 0,
                                                        GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, kv, 512, true, false, 0, 0,
                                                        GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    // dense-allocated (non-view) quant K/V at batch >= 64, in cache and native layouts
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, false));

    // FLASH_ATTN_EXT MMA: non-pow2 head size and MLA K/V view.
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 8, {8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));

    // FLASH_ATTN_EXT MMA, swizzled K/V tiles, power-of-two stride: nbatch_K2 = 32, 64, 128, 256.
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 8, {8, 1}, 4096,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 4096,  8, true,  true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1}, 1024, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, {2, 1}, 1024,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // FLASH_ATTN_EXT: per-head mask (mask->ne[2] > 1) with sinks
    for (int hs : {64, 80, 128, 256}) {
        for (int nq : {1, 3, 35}) {
            for (int mh : {2, 8}) {
                for (ggml_type tv : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {4, 2}, 512, nq, true, true, 0, 0, GGML_PREC_F32,
                        GGML_TYPE_F16, tv, {0, 2, 1, 3}, true, false, mh));
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {4, 1}, 512, 1024, true, true, 0, 0, GGML_PREC_F32,
        GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 4));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {4, 1}, 512, 3, true, true, 8, 10, GGML_PREC_F32,
        GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 4));

    test_cases.emplace_back(new test_cross_entropy_loss     (GGML_TYPE_F32, {   10, 5, 4, 3}));
    test_cases.emplace_back(new test_cross_entropy_loss     (GGML_TYPE_F32, {30000, 1, 1, 1}));
    test_cases.emplace_back(new test_cross_entropy_loss_back(GGML_TYPE_F32, {   10, 5, 4, 3}));
    test_cases.emplace_back(new test_cross_entropy_loss_back(GGML_TYPE_F32, {30000, 1, 1, 1}));

    test_cases.emplace_back(new test_opt_step_adamw(GGML_TYPE_F32, {10, 5, 4, 3}));
    test_cases.emplace_back(new test_opt_step_sgd(GGML_TYPE_F32, {10, 5, 4, 3}));

    for (ggml_type type : base_types) {
        for (bool with_gate : {false, true}) {
            for (bool use_id : {false, true}) {
                for (bool b : {false, true}) {
                    if (!use_id && b) {
                        continue;
                    }
                    for (bool with_bias : {false, true}) {
                        if (!with_gate && !with_bias) {
                            continue;
                        }
                        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
                            if (!with_bias && glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                                continue;
                            }
                            if (!with_gate && glu_op != GGML_GLU_OP_SWIGLU) {
                                continue;
                            }
                            for (bool with_lane_scale : {false, true}) {
                                if (with_lane_scale && type != GGML_TYPE_NVFP4) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_mul_mat_vec_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale));
                                test_cases.emplace_back(new test_mul_mat_vec_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}));
                            }
                        }
                    }
                }
            }
        }
    }


    // Gate and up on the SYCL XMX kernels: rows long enough for 2D block loads, a last tile of 8 rows, and
    // columns on both sides of the 8 and 16 column tiles
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                           GGML_TYPE_Q8_0}) {
        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
            for (int64_t m_batch : {1, 2, 3, 5, 8, 9, 16, 17}) {
                test_cases.emplace_back(new test_mul_mat_vec_fusion(type, glu_op, m_batch, 1000, 1024,
                    false, 16, 8, false, false, true, false, { 1, 1 }));
            }
        }
    }

    for (int64_t k : {96, 896, 1024, 2880}) {
        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
            test_cases.emplace_back(new test_mul_mat_vec_fusion(GGML_TYPE_Q8_0, glu_op, 1, 32, k,
                false, 16, 8, false, false, true, false, {1, 1}));
        }
    }

    // Fused row-pair coverage: minimum rows, an even pair, and an odd tail.
    // TODO: the max_nmse_err() for these cases is not estimated correctly causing sporadic false failures.
    //for (ggml_glu_op glu_op : { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU }) {
    //    for (int64_t m_batch : { 2, 3, 4 }) {
    //        for (int64_t rows : { 1, 2, 3 }) {
    //            test_cases.emplace_back(new test_mul_mat_vec_fusion(GGML_TYPE_Q4_K, glu_op, m_batch, rows, 256,
    //                false, 16, 8, false, false, true, false, { 1, 1 }));
    //        }
    //    }
    //}

    // Both sides of the same row-count boundary as above, on the fused path.
    for (int64_t rows : {6271, 6272, 6273}) {
        test_cases.emplace_back(new test_mul_mat_vec_fusion(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU, 2, rows, 256,
            false, 16, 8, false, false, true, false, { 1, 1 }));
    }

    // Fused gate/up + GLU on the MMQ path, only used if its tiling is efficient: ~1280 tiles per case, one case per type and GLU op.
    test_cases.emplace_back(new test_mul_mat_vec_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17, 81920, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_vec_fusion(GGML_TYPE_Q5_K,   GGML_GLU_OP_GEGLU,        150, 40960, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_vec_fusion(GGML_TYPE_Q6_K,   GGML_GLU_OP_SWIGLU_OAI,   150, 40960, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_vec_fusion(GGML_TYPE_Q8_0,   GGML_GLU_OP_SWIGLU,      150,  6912, 256, false, 1, 1, false, false, true, false, { 2, 3 }));
    test_cases.emplace_back(new test_mul_mat_vec_fusion(GGML_TYPE_IQ4_XS, GGML_GLU_OP_SWIGLU,       150, 40960, 512, false, 1, 1, false, false, true, false, { 1, 1 }));

    for (auto gate : {GATING_FUNC_SOFTMAX, GATING_FUNC_SIGMOID, GATING_FUNC_SOFTMAX_WEIGHT, GATING_FUNC_SQRT_SOFTPLUS}) {
        for (bool with_norm : {false, true}) {
            for (bool bias_probs : {false, true}) {
                for (float scale_w : {0.0f, 2.0f}) {
                    test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({31, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({40, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({71, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({129, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({160, 4, 1, 1}, 160, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({256, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w)); // Used by DeepSeek-V4
                    test_cases.emplace_back(new test_topk_moe({288, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w)); // Used by StepFun 3.7
                }
            }
        }
    }

    // Cover the supported boundaries, common k = 8 shapes, interleaved views and adds, and k = 16 fallback.
    test_cases.emplace_back(new test_moe_weighted_reduction(63,  2, 17));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 8, 128));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 8, 128, false, true));
    test_cases.emplace_back(new test_moe_weighted_reduction(63,   12, 33, true,  true, true));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 15, 40, false, true));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 16, 32, false, true));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, true, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64, 1, 2));
    for (int64_t n_tokens : { 1, 63, 64, 65, 512 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 1));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 2, 2, true));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 65, 2, 2, true, false, 4));
    // head size 128 runs the Metal row-blocked kernel (4 rows per simdgroup, 4-token load blocks): token counts
    // off the 4-token block, odd head counts, v_repeat, K > 1 with T < K, and the KDA vector gate
    for (int64_t n_tokens : { 1, 3, 5, 67 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, n_tokens, 1));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, n_tokens, 2, 3, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 1, 128, n_tokens, 1, 1, false, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, n_tokens, 2, 3, false, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, true, true, 4));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1, 1, true));
    // KDA (vector gate)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32, 4, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 4, 2, 1, true,  true));
    // chunked path: multi-chunk and non-multiple-of-chunk-size (chunk_size=64 GDN, 16 KDA)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  65, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 200, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  33, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1, 1, false, true));

    // MMA-eligible GDN shapes for the tensor-core prefill kernel (default on GB10, GGML_CUDA_GDN_MMA=1 elsewhere):
    // H_k=16 q/k heads, H_v in {16,32,48,64}, head 128, non-KDA, final state only.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 3, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   64, 1, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  257, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 2, 2, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2047, 2, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 48, 128, 2048, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 48, 128, 2047, 1, 1));
    // whole-head kernel with S^T in registers and cp.async row staging; misaligned v keeps the shared-state twin
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   77, 2, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 4100, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  130, 1, 3, false, false, 1, false, /*misaligned_v=*/true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  130, 2, 3, false, false, 1, true,  true));
    for (int64_t n_tokens : { 64, 130, 2048 }) {
        test_cases.emplace_back(new test_gdn_layout_exact(16, n_tokens, 1, 3));
    }
    test_cases.emplace_back(new test_gdn_layout_exact(16, 77, 2, 2));
    test_cases.emplace_back(new test_gdn_layout_exact(16, 130, 4, 3)); // 384 head blocks: whole heads on 5090-class sm_120 too

    // K > 1: output keeps the last min(n_tokens, K) per-token snapshots, ordered most-recent-first
    // (slot 0 = final state, slot s = state s tokens back).
    // exact-match cases (K == n_seq_tokens):
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16,   2, 1, 1, false, false, /*K=*/2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32,   4, 1, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,   4, 2, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 128,  4, 1, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,   4, 2, 1, false, true,  /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32,   4, 2, 2, false, true,  /*K=*/4));
    // overflow: n_tokens > K — only the last K snapshots kept.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32,   8, 1, 1, false, false, /*K=*/3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  16, 2, 1, false, false, /*K=*/4));
    // chunked head + recurrent snapshot tail (S_v 128, n_tokens > K)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 513, 1, 1, false, false, /*K=*/5));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 200, 2, 3, false, false, /*K=*/8));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 160, 1, 1, false, false, /*K=*/7));

#if 0
    // these tests are disabled to save execution time, sbut they can be handy for debugging
    test_cases.emplace_back(new test_llama(2, true));
    test_cases.emplace_back(new test_llama(1));
    test_cases.emplace_back(new test_llama(2));
    test_cases.emplace_back(new test_falcon(1));
    test_cases.emplace_back(new test_falcon(2));
#endif

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 128, 1, 1, false, false, 1, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 200, 2, 2, false, false, 1, true));
    // decode-stack: bracket the GGML_CUDA_GDN_CHUNKED_MIN_TOKENS=128 chunked-prefill refusal
    // boundary (127/128/129) and decode sizes (1/5) with the decode-side state gather, in
    // both single- and multi-sequence modes (commit 015628fa5)
    for (int64_t n_tokens : {1, 5, 127, 128, 129}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 1));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 2));
    }

    // decode-stack whole-graph cases: reproduce the Qwen3.8 model op chains (GET_ROWS state
    // gather + cache write-back, conv-state CONCAT + snapshot CPYs, decay-gate
    // ADD->SOFTPLUS->MUL) so the PR's CUDA fusion matchers fire in CI. The written-back
    // state/cache tensors are compared as outputs. Multi-sequence conv-state variants exercise
    // that matcher's refusal (the conv-state fusion is single-sequence only).
    // GDN state gather: decode sizes and the chunked-prefill refusal at 128 tokens
    test_cases.emplace_back(new test_gdn_state_gather(4, 128, 1, 1));
    test_cases.emplace_back(new test_gdn_state_gather(4, 128, 4, 1));
    test_cases.emplace_back(new test_gdn_state_gather(4, 128, 1, 2));
    // several sequences whose gathered rows are other sequences' write-back rows (permuted and shared cells)
    for (int map : { GDN_ROWS_IDENTITY, GDN_ROWS_REVERSED, GDN_ROWS_ROTATED, GDN_ROWS_SHARED }) {
        test_cases.emplace_back(new test_gdn_state_gather(4, 128, 1, 4,  0, map));
        test_cases.emplace_back(new test_gdn_state_gather(4, 128, 1, 16, 0, map));
    }
    test_cases.emplace_back(new test_gdn_state_gather(4, 128, 1, 16, 0, GDN_ROWS_REVERSED, 3));
    test_cases.emplace_back(new test_gdn_state_gather(4, 128, 1, 16, 0, GDN_ROWS_MIXED,    8));
    test_cases.emplace_back(new test_gdn_state_gather(4, 128, 4, 16, 0, GDN_ROWS_ROTATED));
    test_cases.emplace_back(new test_gdn_state_gather(4, 128, 1, 16, 2, GDN_ROWS_REVERSED)); // refusal: extra rows
    // MTP rollback layout (K = 5 planes): steady state, and rows in another sequence's plane 1 and plane K-1.
    // T=1 writes plane 0 only, so other planes gather in place; T=K writes every plane; T=3 is a 3-row verify.
    for (int64_t T : { 1, 3, 5 }) {
        test_cases.emplace_back(new test_gdn_state_gather(4, 128, T, 16, 0, GDN_ROWS_IDENTITY, 0, 5, 0));
        test_cases.emplace_back(new test_gdn_state_gather(4, 128, T, 16, 0, GDN_ROWS_ROTATED,  0, 5, 1));
        test_cases.emplace_back(new test_gdn_state_gather(4, 128, T, 16, 0, GDN_ROWS_REVERSED, 0, 5, 4));
        test_cases.emplace_back(new test_gdn_state_gather(4, 128, T, 4,  0, GDN_ROWS_SHARED,   2, 5, 1));
    }
    test_cases.emplace_back(new test_gdn_state_gather(4, 128, 128, 1)); // refusal: n_tokens>=128
    // with the build_rs extra-row copy between the GET_ROWS and the gdn
    test_cases.emplace_back(new test_gdn_state_gather(4, 128, 1, 1, /*n_rs_extra=*/2));
    // conv-state: snapshot window starts (n_t=1) and full window (n_t=4 == d_conv)
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024, 4, 1));
    test_cases.emplace_back(new test_ssm_conv_state(4, 2048, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024, 1, 2));    // refusal: n_seqs=2
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024, 1, 1, /*n_snap=*/2)); // rollback snapshots
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024, 1, 1, 1, /*fuse_bias=*/true));
    // prefill shapes: the Metal backend reads the concat sources directly (token tails, 2 seqs, odd channel tiles)
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024,   64, 1));
    test_cases.emplace_back(new test_ssm_conv_state(4, 1028,   77, 1));
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024,  100, 2));
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024,   64, 1, /*n_snap=*/3));
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024,   33, 1, 1, /*fuse_bias=*/true));
    test_cases.emplace_back(new test_ssm_conv_state(4, 10240, 512, 1));
    // prefill conv-state kernel: one partial token tile, many tiles with a ragged tail and rollback snapshots
    test_cases.emplace_back(new test_ssm_conv_state(4, 1024,   31, 1));
    test_cases.emplace_back(new test_ssm_conv_state(4, 10240, 2050, 1, /*n_snap=*/3));
    // output on x's memory: the fusion must refuse (0 runs); the twins without the alias show it runs (1)
    for (bool fuse_bias : { false, true }) {
        test_cases.emplace_back(new test_ssm_conv_state(4, 1024, 100, 1, 1, fuse_bias, /*alias_out=*/false, 1));
        test_cases.emplace_back(new test_ssm_conv_state(4, 1024, 100, 1, 1, fuse_bias, /*alias_out=*/true, 0));
    }
    // the same chain compared bitwise against the backend's own unfused path (prefill, token tails, odd channel
    // tiles, multiple sequences, snapshots), with qkv rewritten after the concat, and per-node graphs
    for (int64_t n_seqs : { 1, 3 }) {
        test_cases.emplace_back(new test_conv_chain_exact(1024,    64, n_seqs));
        test_cases.emplace_back(new test_conv_chain_exact(1028,    77, n_seqs));
        test_cases.emplace_back(new test_conv_chain_exact(10240,  130, n_seqs, 3));
        test_cases.emplace_back(new test_conv_chain_exact(1024,    31, n_seqs));
        test_cases.emplace_back(new test_conv_chain_exact(1024,   512, n_seqs, 1, /*clobber=*/true));
        test_cases.emplace_back(new test_conv_chain_exact(1024,    64, n_seqs, 1, false, /*per_node=*/true));
    }
    test_cases.emplace_back(new test_conv_chain_exact(10240, 2048, 1));
    // conv followed by a bias ADD (Mamba-1/2, Jamba, Falcon-H1, Granite-4-H, Nemotron-H) or a reshape (Kimi-Linear)
    // before the SILU: the conv runs without the fused SILU. Mamba-1 d_inner, Mamba-2 d_inner + 2*n_group*d_state.
    for (int64_t n_seqs : { 1, 3 }) {
        test_cases.emplace_back(new test_conv_chain_exact(1536,    64, n_seqs, 1, false, false, /*post=*/1));
        test_cases.emplace_back(new test_conv_chain_exact(3328,    77, n_seqs, 3, false, false, 1));
        test_cases.emplace_back(new test_conv_chain_exact(5120,   130, n_seqs, 1, false, false, 1));
        test_cases.emplace_back(new test_conv_chain_exact(1028,   512, n_seqs, 1, /*clobber=*/true, false, 1));
        test_cases.emplace_back(new test_conv_chain_exact(1536,    64, n_seqs, 1, false, /*per_node=*/true, 1));
        test_cases.emplace_back(new test_conv_chain_exact(4096,    77, n_seqs, 3, false, false, /*post=*/2));
    }
    test_cases.emplace_back(new test_conv_chain_exact(10240, 2048, 1, 1, false, false, 1));
    // snapshot views with the sequences folded into dim 1
    test_cases.emplace_back(new test_conv_chain_exact(1024,    64, 3, 1, false, false, 0, /*fold=*/true));
    // decay gate: Qwen3.8 shape (48 v-heads) and refusal (softplus with a second consumer)
    test_cases.emplace_back(new test_add_softplus_mul(48, 1, 1));
    test_cases.emplace_back(new test_add_softplus_mul(48, 4, 2));
    test_cases.emplace_back(new test_add_softplus_mul(48, 1, 1, /*refusal=*/true));
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I8, GGML_TYPE_I16, GGML_TYPE_I32}) {
        for (int64_t lead : {1, 3, 31, 32, 33}) {
            test_cases.emplace_back(new test_concat(type, {lead, 37, 2, 3}, 35, 0, 16));
        }
    }
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 2, 256, 256}, 5, 0, 16));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 5120, 1, 1}, 512, 0, 16));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 513, 2, 1}, 65, 0, 17));
    for (int64_t cols : {64, 128, 256}) {
        for (int64_t tokens : {31, 32, 128}) {
            test_cases.emplace_back(new test_rms_silu_projection(cols, tokens, 0));
        }
    }
    for (int mode = 1; mode <= 12; ++mode) {
        test_cases.emplace_back(new test_rms_silu_projection(128, 128, mode));
    }
    for (int64_t cols : {512, 1023, 1024, 5120}) {
        for (int64_t rows : {127, 128, 512}) {
            test_cases.emplace_back(new test_residual_rms_mul(cols, rows, 0));
        }
    }
    for (int mode : {1, 2, 3, 4, 5, 6}) {
        test_cases.emplace_back(new test_residual_rms_mul(5120, 128, mode));
    }
    for (int mode : {0, 1, 2, 3, 4}) {
        test_cases.emplace_back(new test_q8_swiglu_mmq(128, 128, 256, mode));
    }
    for (int64_t n : {1, 127, 129, 512}) {
        test_cases.emplace_back(new test_q8_swiglu_mmq(129, n, 288, 0));
    }
    for (int mode = 0; mode < 4; ++mode) {
        test_cases.emplace_back(new test_q8_mmq_pair(129, 128, 288, mode));
    }
    for (int64_t n : {1, 127, 129, 512}) {
        test_cases.emplace_back(new test_q8_mmq_pair(128, n, 256, 0));
    }
    test_cases.emplace_back(new test_q8_mmq_pair(128, 128, 5120, 0));
    for (int64_t m : {48, 64, 65}) {
        test_cases.emplace_back(new test_q8_mmq_pair(m, 128, 256, 0));
        test_cases.emplace_back(new test_q8_swiglu_mmq(m, 128, 256, 0));
    }
    for (int64_t n : {127, 129}) {
        test_cases.emplace_back(new test_q8_mmq_pair(48, n, 288, 0));
        test_cases.emplace_back(new test_q8_swiglu_mmq(48, n, 288, 0));
    }
    test_cases.emplace_back(new test_q8_mmq_pair(48, 512, 5120, 0));
    test_cases.emplace_back(new test_q8_swiglu_mmq(48, 512, 5120, 0));
    test_cases.emplace_back(new test_q8_swiglu_mmq(128, 128, 5120, 0));
    test_cases.emplace_back(new test_q8_swiglu_mmq(128, 128, 256, 0, GGML_TYPE_Q4_0));
    // GB10 prefill activation-format fusions, exact against the unfused chain
    test_cases.emplace_back(new test_pf_shared_f16(512, 1024, 2048));
    test_cases.emplace_back(new test_pf_shared_f16(512, 1024, 2085));
    test_cases.emplace_back(new test_pf_norm_f16(512, 1024, 2048));
    test_cases.emplace_back(new test_pf_norm_f16(512, 1024, 2085));
    test_cases.emplace_back(new test_pf_norm_f16(512, 5120, 2048));
    for (int64_t t : {512, 2044, 2048}) {
        test_cases.emplace_back(new test_pf_norm_soa(2048, 2048, t, false));
        test_cases.emplace_back(new test_pf_norm_soa(2048, 2048, t, true));
        test_cases.emplace_back(new test_pf_norm_q4k(2048, 2048, t, false));
        test_cases.emplace_back(new test_pf_norm_q4k(2048, 2048, t, true));
        test_cases.emplace_back(new test_pf_soa_foreign_entry(2048, 2048, t));
        test_cases.emplace_back(new test_pf_norm_f16_q4k(2048, 2048, t));
        for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
            for (int64_t ns : {48, 1024}) {
                if (ns == 1024 && t == 2048) {
                    continue; // 1024-row weights leave MMQ at 2048 tokens
                }
                test_cases.emplace_back(new test_pf_mmq_ximage(type, 2048, ns, 2048, t));
            }
        }
    }
    for (ggml_type type_down : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        // T = 128 and 144 tiles (plain on 48 SMs), a token tail, a reader outside the chain, and n_ff = 1024 at
        // T = 64 (stream-K unfused on 48 SMs: no fusion)
        test_cases.emplace_back(new test_kqf16_ffn_exact(type_down, 1024, 2048, 2048, false, 1));
        test_cases.emplace_back(new test_kqf16_ffn_exact(type_down, 1024, 2048, 2085, false, 1));
        test_cases.emplace_back(new test_kqf16_ffn_exact(type_down, 1024, 2048, 2048, true, 0));
        test_cases.emplace_back(new test_kqf16_ffn_exact(type_down, 1024, 1024, 2048, false, 0));
    }
    // Qwen3.8-27B FFN shape
    test_cases.emplace_back(new test_kqf16_ffn_exact(GGML_TYPE_Q6_K, 5120, 17408, 2048, false, 1));
    for (ggml_type type_w : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        test_cases.emplace_back(new test_rms_silu_projection_exact(type_w, 2048));
    }
    for (int64_t cols : {128, 1024, 1025}) {
        test_cases.emplace_back(new test_rms_sigmoid_gate_exact(cols, 31));
        test_cases.emplace_back(new test_rms_sigmoid_gate_exact(cols, 31, true));
    }
    for (int64_t t : {2048, 2085}) {
        test_cases.emplace_back(new test_pf_silu_emit(GGML_TYPE_Q4_K, t));
    }
    test_cases.emplace_back(new test_pf_silu_emit(GGML_TYPE_Q8_0, 2048));
    // sm_120 K-quant ne11 >= 2048: swiglu written in f16 into the cuBLAS src1 (mode 3 has two consumers, 2047 stays on MMQ)
    for (ggml_type type_w : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int mode : {0, 1, 2, 3, 4}) {
            test_cases.emplace_back(new test_q8_swiglu_mmq(128, 2048, 256, mode, type_w));
        }
        test_cases.emplace_back(new test_q8_swiglu_mmq(128, 2047, 256, 0, type_w));
    }
    for (int tokens : {127, 128, 129, 200, 513}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, tokens, 1));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 300, 2, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 256, 2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 128, 300, 1, 1, false, false, 4));
    test_cases.emplace_back(new test_gdn_extreme_gate(false));
    test_cases.emplace_back(new test_gdn_extreme_gate(true));
    test_cases.emplace_back(new test_gdn_extreme_gate(false, 300, 2));
    test_cases.emplace_back(new test_gdn_extreme_gate(true, 129, 2));

    // lightning_indexer
    for (int kv : { 256 }) {
        for (int bs : { 1, 512 }) {
            for (int nh : { 32, 64 }) {
                for (auto [ns, nm] : { std::pair{1, 1}, std::pair{4, 4}, std::pair{4, 1} }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, nm, type_K));
                    }
                }
            }
        }
    }

    for (int kv : { 1, 7, 8, 63, 64, 65 }) {
        for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0}) {
            test_cases.emplace_back(new test_lightning_indexer(128, 64, kv, 32, 4, 1, type_K));
        }
    }

    return test_cases;
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

// Test cases for performance evaluation: should be representative of real-world use cases
static std::vector<std::unique_ptr<test_case>> make_test_cases_perf() {
    std::vector<std::unique_ptr<test_case>> test_cases;

    // Qwen3.8-27B Q4_K_M FFN block, fused and unfused, alternated (GB10 kqf16_glu)
    for (int rep = 0; rep < 2; ++rep) {
        for (bool fused : {false, true}) {
            test_cases.emplace_back(new test_kqf16_ffn_block(GGML_TYPE_Q6_K, 5120, 17408, 2048, fused));
        }
    }

    // Qwen3.8-27B Q8_0 projections on the SoA layout (CUDA GB10 by default) across prompt-chunk sizes: attn_gate,
    // attn_k/v, attn_output/ssm_out, attn_q, attn_qkv and the FFN block. GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11 picks
    // the SoA GEMM or the SoA MMQ reader, which is how the GB10 minimum batch was measured.
    for (int64_t t : {256, 512, 768, 1024, 1536, 2044, 2048, 3072, 4096}) {
        for (auto nk : std::vector<std::pair<int64_t, int64_t>>{{6144, 5120}, {1024, 5120}, {5120, 6144}, {12288, 5120}, {10240, 5120}}) {
            test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(nk.first, nk.second, t));
        }
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(5120, 17408, t));
    }
    // Qwen3.8-27B Q4_K_M projections and FFN blocks for the int8 Q4_K GEMM crossover: the GB10 default with
    // GGML_CUDA_Q4K_SOA_MIN_NE11=128 against GGML_CUDA_Q4K_SOA=0 (MMQ below 2048 tokens, kqf16 from 2048).
    for (int64_t t : {256, 512, 768, 1024, 1536, 2044, 2048}) {
        for (auto nk : std::vector<std::pair<int64_t, int64_t>>{{6144, 5120}, {5120, 6144}, {12288, 5120}, {10240, 5120}, {5120, 17408}}) {
            test_cases.emplace_back(new test_mul_mat_q4k_gemm(nk.first, nk.second, t));
        }
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(5120, 17408, t, GGML_TYPE_Q4_K));
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(5120, 17408, t, GGML_TYPE_Q6_K));
    }
    // Qwen3.8-27B Q4_K_M Q6_K weights (ffn_down, attn_qkv, attn_v) across prompt-chunk sizes
    for (int64_t t : {256, 300, 512, 768, 1024, 1536, 2044, 2048}) {
        for (auto nk : std::vector<std::pair<int64_t, int64_t>>{{5120, 17408}, {10240, 5120}, {1024, 5120}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, nk.first, t, nk.second, {1, 1}, {1, 1}));
        }
    }
    // FFN blocks narrower than 2048 rows: the dual tile against GGML_CUDA_Q4K_SOA=0
    for (int64_t t : {512, 2048}) {
        for (int64_t n_ff : {1024, 1536}) {
            test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, n_ff, t, GGML_TYPE_Q4_K));
        }
    }

    // Qwen3.8-27B linear-attention layer at a 2048-token ubatch (16 q/k heads, 48 v heads, head 128)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   16, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,    1, 1, 3));

    // small-ne0 non-contiguous shapes
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 8192, 4, 1}, 1, 0, 1));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 8192, 1, 1}, 61, 0, 16));

    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        for (int64_t ne0 : { 64, 1024, 4096, 16384 }) {
            test_cases.emplace_back(new test_concat(type, {ne0, 8, 256, 1}, 256, 2, 0));
        }
        test_cases.emplace_back(new test_concat(type, {2050, 8, 256, 1}, 256, 2, 0));
        test_cases.emplace_back(new test_concat(type, {1024, 8, 2048, 1}, 2048, 2, 0));
    }

    // Qwen3.8-27B Q4_K_M projections at a 2048-token ubatch: ffn gate/up, ffn_down (Q4_K and Q6_K), qkv
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 17408, 2048,  5120, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32,  5120, 2048, 17408, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32,  5120, 2048, 17408, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 10240, 2048,  5120, {1, 1}, {1, 1}));

    // Conv2d: K=CRS=NPQ=4096 matmul performance
    uint32_t                        iwh_idx  = 0;
    uint32_t                        kwh_idx  = 1;
    uint32_t                        Cout_idx = 2;
    uint32_t                        Cin_idx  = 3;
    uint32_t                        B_idx    = 4;
    std::vector<std::array<int, 5>> cases    = {
  //{IWH, KWH, Cout, Cin, B}
  // K=CRS=NPQ=4096 conv2d matmul performance
        {19,   4, 4096, 256, 16},
 // K=128, CRS=128, NPQ=4096
        { 19,  4, 128,  8,   16},
 // K=130, CRS=128, NPQ=4096
        { 19,  4, 130,  8,   16},
 // Edge case: K x CRS is small
        { 19,  2, 4,    4,   16},
 // A ConvNet's first layer
        { 224, 3, 8,    3,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel
        { 224, 2, 8,    1,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel, several images in the batch
        { 224, 2, 8,    1,   8 },
 // A middle layer of a ConvNet
        { 58,  3, 64,   32,  1 },
 // A middle layer of a ConvNet, several images in the batch
        { 58,  3, 64,   32,  8 },
 // A deep layer of a ConvNet, several images in the batch
        { 16,  3, 512,  128, 8 },
 // High resolution output (large NPQ)
        {1536, 3, 64,   32,  1 },
    };

    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (auto act_case : cases) {
            // Direct CONV_2D
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, false));   // bool cwhn = false
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, true));    // bool cwhn = true
        }
    }

    struct conv3d_perf_case {
        int N, IC, ID, IH, IW, OC, KD, KH, KW, s0, s1, s2, p0, p1, p2, d0, d1, d2;
    };

    const std::vector<conv3d_perf_case> conv3d_cases = {
        {1,  320, 8,  38,  26, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1280, 8,  38,  26, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  320, 8,  76,  52, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1280, 8,  76,  52, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  320, 8, 152, 104, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
#if 0
        // too slow on some devices
        {1, 1280, 8, 152, 104, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  320, 4, 304, 208, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  640, 4, 304, 208, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
#endif
    };

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (const conv3d_perf_case & c : conv3d_cases) {
            test_cases.emplace_back(new test_conv_3d(
                c.N, c.IC, c.ID, c.IH, c.IW,
                c.OC, c.KD, c.KH, c.KW,
                c.s0, c.s1, c.s2, c.p0, c.p1, c.p2, c.d0, c.d1, c.d2,
                kernel_type));
        }
    }

    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {4096, 1, 1, 1}, {1,   1, 1, 1}));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {4096, 1, 1, 1}, {1, 512, 1, 1}));

    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_F16,  {512, 3072, 1, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_F32,  {8192, 512, 2, 1}, {-1,-1,-1,-1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_F32,  {3072, 512, 2, 1}, {-1,-1,-1,-1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_Q4_0, {8192, 512, 2, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_F32,  {8192, 512, 2, 1}));

    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));

    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4096, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {12888, 256, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {1024, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {256, 256, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {64, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));

    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1024, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32000, 512, 1, 1}));

    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {512, 34, 2, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 80, 1, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 80, 4, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 384, 1, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 384, 4, 1}));

    // SNAKE activation fusion at BigVGAN scale (T=7680 = 24 kHz x 320 ms, C=192)
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F32,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F16,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_BF16, {7680, 192, 1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16416, 1, 128, {8,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 1, 16416, {8,  1}, {4, 1}, {0, 1, 2, 3}, 2*16416));

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 2048, 512));

    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 4, 4 }, { 32, 64, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 2 }, { 32, 128, 4, 2 }));
    // qwen3next with CHUNK_SIZE 64
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 8, 32 }, { 64, 64, 8, 32 }));
    // qwen3next with CHUNK_SIZE 128
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 32 }, { 128, 128, 4, 32 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 256, 256, 4, 2 }, { 128, 256, 4, 2 }));

    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_LOWER, GGML_TYPE_F32, { 256, 256, 4, 4 }));
    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_UPPER_DIAG, GGML_TYPE_F32, { 1024, 1024, 8, 4 }));

    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 128, 128, 4, 4 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2048, 16, 5, 4 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 20000, 10, 4, 1 }));

    for (int bs : {1, 2, 3, 4, 5, 6, 7, 8, 512}) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 4096, bs, 14336, {1,  1}, {1, 1}));
            }
        }
    }

    // Qwen3.8-27B Q8_0 prefill projections (gate/up, down, qkv, o)
    for (int bs : {32, 64, 128, 256, 512, 2048}) {
        for (auto [m, k] : std::vector<std::pair<int, int>>{{17408, 5120}, {5120, 17408}, {10240, 5120}, {5120, 6144}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, bs, k, {1, 1}, {1, 1}));
        }
    }

    // qwen3-30b-a3b
    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 128, 8, false, 768, bs, 2048));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1));
            }
        }
    }

    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 1792, bs, 2048));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 1792, bs, 2048, 1));
            }
        }
    }


    // gpt-oss-20b
    for (int bs : {1, 4, 8, 512}) {
        for (ggml_type type_a : {GGML_TYPE_MXFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 2880, bs, 2880));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 2880, bs, 2880, 1));
            }
        }
    }

    for (int K : {3, 5}) {
        for (int IC : {256, 2560}) {
            for (int IW_IH : {32, 64, 256}) {
                if (IC == 2560 && IW_IH == 256) {
                    // too big
                    continue;
                }
                test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {IW_IH, IW_IH, IC, 1}, {K, K, IC, 1}, 1, 1, 1, 1, 1, 1, true));
            }
        }
    }

    // Qwen3-VL-8B https://github.com/ggml-org/llama.cpp/issues/17012
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 16, {1, 1}, 5776, 5776, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));

    // q8_0 KV cases with long context (decode and prompt)
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  2048, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    for (int kv : { 4096, 8192, 16384,32768, 65536, }) {
        for (int hs : { 64, 128, 256, 576, }) {
            const int  hsv    = hs == 576 ? 512 : hs;
            const bool v_view = hs == 576;
            for (int nr : { 1, 4, 8, }) {
                for (int nb : { 1, 4096, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hsv, 8, {nr, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, v_view));
                }
            }
        }
    }

    for (int col : {8192, 16384, 32768, 65536, 131072, 262144, 524288}) {
        for (int rows : {1, 4, 16}){
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {col, rows, 1, 1}, false,  false,  GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
        }
    }

    test_cases.emplace_back(new test_conv_2d_dw({512, 512, 256, 1}, {3, 3, 1, 256}, GGML_TYPE_F32, 1, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({512, 512, 256, 1}, {3, 3, 1, 256}, GGML_TYPE_F32, 1, 1, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({112, 112, 32,  1}, {3, 3, 1, 32},  GGML_TYPE_F32, 1, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({112, 112, 32,  1}, {3, 3, 1, 32},  GGML_TYPE_F32, 1, 1, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({56,  56,  128, 1}, {5, 5, 1, 128}, GGML_TYPE_F32, 2, 2, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({56,  56,  128, 1}, {5, 5, 1, 128}, GGML_TYPE_F32, 2, 2, 1, true));

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_transpose_2d({256, 256, 256, 1}, {3, 3, 16, 256}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({16, 16, 16, 1}, {3, 3, 8, 16}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({10, 10, 9, 1}, {3, 3, 1, 9}, 2, kernel_type));
    }

    // Memory bound overlap-add of the GEMM + col2im_1d transposed conv path, real vocoder stage shapes
    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F32, 16, 512, 2048, 8, 0));
    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F32, 4, 128, 65536, 2, 0));
    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F16, 16, 512, 2048, 8, 0));

    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, {256, 256, 3, 1}));


    for (int n_token : {1, 512}) {
        test_cases.emplace_back(new test_add_id(GGML_TYPE_F32, GGML_TYPE_F32, 2880, 128, 4, n_token));
        test_cases.emplace_back(new test_add_id(GGML_TYPE_F32, GGML_TYPE_F32, 2880, 32, 4, n_token));
    }

    for (bool fw : {true, false}) { // fw == forward
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (bool ff : {false, true}) { // freq_factors
                for (float v : { 0, 1 }) {
                    test_cases.emplace_back(new test_rope(type, {128,  32, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 7B
                    test_cases.emplace_back(new test_rope(type, {128,  64, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 65B
                    test_cases.emplace_back(new test_rope(type, { 80,  32, 512, 1},  20, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (stablelm)
                    test_cases.emplace_back(new test_rope(type, { 64,   8, 512, 1},  64, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (falcon 40B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                }
            }
        }
    }

    std::vector<std::array<int64_t, 4>> reduce_rows_cases = {
        { 8192, 1,    1, 1 },
        { 8192, 8192, 1, 1 },
        { 128,  8192, 1, 1 },
    };

    for (auto it: reduce_rows_cases){
        test_cases.emplace_back(new test_mean(GGML_TYPE_F32, it));
        test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, it));
        test_cases.emplace_back(new test_sum(GGML_TYPE_F32, it));
    }

    test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {65000,  16, 1, 1}));
    test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {200000, 1,  1, 1}));
    test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {200000, 16, 1, 1}));

    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2, 1, 1, 1}, 1));
    // widths around the tiling threshold
    for (auto cols : {4096, 8192, 12288, 16384, 24576, 32768, 65536, 131072}) {
        for (auto nrows : {1, 16}) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, 16));
        }
    }
    for (auto k : {1, 4, 8, 10, 16, 32, 40, 400}) {
        for (auto nrows : {1, 16}) {
            for (auto cols : {k, 1000, 65000, 200000}) {
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, k));
            }
        }
    }

    for (auto nrows : {1, 4, 8, 16}) {
        for (auto cols : {128, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 200000, 2000000}) {
            test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, {cols, nrows, 1, 1}));
        }
    }

    // Examples from granite-4.0-h-1b/ggml-model-Q8_0.gguf
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {937, 8192, 1, 1}, {4, 8192, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1})); // generate
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1}, true));  // prefill
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1}, true));  // generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 512, 1)); // prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 1,   1)); // generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 512, 1)); // Nemotron-9B prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 1,   1)); // Nemotron-9B generate

    // acc
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 1, 1}, {256, 16, 1, 1}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, 1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, 2));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {64, 16, 2, 3}, 3));

    // GATED_DELTA_NET: realistic model configurations
    // TG: n_seq_tokens=1 (autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));   // Qwen3.5-like: 32 heads, d=128
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64,  1, 1));   // smaller model
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1, 1, false, true)); // KDA
    // PP: n_seq_tokens=64,256 (prompt processing)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1));  // PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 256, 1)); // PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 512, 1)); // PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1024, 1)); // PP-1024
    // Small model configs (fewer heads = less GPU occupancy for autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1));   // 4h PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 256, 1));  // 4h PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 512, 1));  // 4h PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1)); // 4h PP-1024
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1, 1, false, true)); // KDA PP-64

    // lightning_indexer
    for (int kv : { 256, 4096, 65536 }) {
        for (int bs : { 1, 512, 2048 }) {
            for (int nh : { 32, 64 }) {
                for (int ns : { 1, 4 }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, ns, type_K));
                    }
                }
            }
        }
    }

    return test_cases;
}

static std::vector<std::unique_ptr<test_case>> make_test_cases_from_file(const char * path) {
    std::ifstream f(path);

    if (!f.is_open()) {
        throw std::runtime_error("Unable to read test file");
    }

    std::vector<std::unique_ptr<test_case>> test_cases;

    std::string line;

    while (std::getline(f, line)) {
        std::istringstream iss(line);

        ggml_op op;
        ggml_type type;
        std::array<int64_t, 4> ne;
        std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> op_params = {};
        std::string name;
        uint64_t tmp;

        iss >> tmp;
        op = (ggml_op)tmp;
        iss >> tmp;
        type = (ggml_type)tmp;

        for (size_t i = 0; i < 4; i++) {
            iss >> ne[i];
        }

        iss >> tmp;
        for (size_t i = 0; i < tmp && i < op_params.size(); i++) {
            iss >> op_params[i];
        }

        iss >> tmp;

        size_t num_src = std::min((uint64_t)GGML_MAX_SRC, tmp);
        std::vector<input_tensor> sources(num_src);
        for (size_t i = 0; i < num_src; i++) {
            input_tensor& src = sources[i];
            iss >> tmp;
            src.type = (ggml_type)tmp;

            for (size_t i = 0; i < 4; i++) {
                iss >> src.ne[i];
            }
            for (size_t i = 0; i < 4; i++) {
                iss >> src.nb[i];
            }
        }

        iss >> name;

        if (name.length() == 1 && name[0] == '-') {
            name = "";
        }

        test_cases.emplace_back(new test_generic_op(op, type, ne, op_params, sources, std::move(name)));
    }

    return test_cases;
}

// ---- FA vec (Q,NE): forced-config numerical slice (Metal only) ----
using set_fa_vec_override_t   = void (*)(int, int);
using clear_fa_vec_override_t = void (*)(void);

// NL = 32/NE must divide both dk/4 and dv/4.
static std::vector<int> fa_vec_legal_ne(int dk, int dv) {
    std::vector<int> r;
    for (int ne : {1, 2, 4}) {
        const int nl = 32 / ne;
        if ((dk/4) % nl == 0 && (dv/4) % nl == 0) {
            r.push_back(ne);
        }
    }
    return r;
}

static bool op_names_filter_selects(const char * op_names_filter, const char * op_name) {
    if (!op_names_filter) {
        return true;
    }
    std::string_view filter(op_names_filter);
    while (!filter.empty()) {
        auto comma_pos = filter.find_first_of(',');
        const auto lparen_pos = filter.find_first_of('(');
        std::string_view entry;
        if (lparen_pos < comma_pos) {
            const auto rparen_pos = filter.find_first_of(')');
            comma_pos = filter.find_first_of(',', rparen_pos);
            entry = filter.substr(0, lparen_pos);
        } else {
            entry = filter.substr(0, comma_pos);
        }
        if (entry == op_name) {
            return true;
        }
        filter = comma_pos != std::string_view::npos ? filter.substr(comma_pos + 1) : "";
    }
    return false;
}

// Covers padded rows, sinks, kvpad, multi-SIMDgroup reduction, quantized K/V, and MLA views.
// The override is backend-global, so this runs after all parallel workers have joined.
static bool run_fa_vec_slice(ggml_backend_t backend, ggml_backend_t backend_cpu, const char * op_names_filter) {
    if (!op_names_filter_selects(op_names_filter, "FLASH_ATTN_EXT")) {
        return true;
    }

    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));

    auto set_ov   = (set_fa_vec_override_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_set_fa_vec_override");
    auto clear_ov = (clear_fa_vec_override_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_clear_fa_vec_override");
    if (!set_ov || !clear_ov) {
        return true;  // not the Metal backend: nothing to force
    }

    struct shape_t { int dk, dv; };
    const shape_t   shapes[] = { { 128, 128 }, { 576, 512 } };  // mainstream head size + MLA shared K/V view
    const int       ne01_pts[] = { 1, 3 };                      // decode, and padded rows for Q=2 and Q=4
    const int       ne11_pts[] = { 512, 4097 };                 // nsg=1, and nsg>=2 together with kvpad
    const ggml_type types[]    = { GGML_TYPE_F16, GGML_TYPE_Q4_0 };

    int n_run = 0, n_fail = 0;
    for (auto s : shapes) {
        for (int ne : fa_vec_legal_ne(s.dk, s.dv)) {
            for (int Q : { 1, 2, 4 }) {
                for (ggml_type type_kv : types) {
                    for (bool sinks : { false, true }) {
                        for (int ne01 : ne01_pts) {
                            for (int ne11 : ne11_pts) {
                                set_ov(Q, ne);
                                test_flash_attn_ext tc(s.dk, s.dv, /*nh=*/4, { 1, 1 }, /*kv=*/ne11, /*nb=*/ne01,
                                                       /*mask=*/true, sinks, 0.0f, 0.0f, GGML_PREC_F32,
                                                       type_kv, type_kv);
                                auto st = tc.eval(backend, backend_cpu, "FLASH_ATTN_EXT", nullptr);
                                clear_ov();

                                if (st == test_status_t::FAIL) {
                                    printf("  FAIL fa_vec slice: dk=%d dv=%d Q=%d ne=%d type=%s ne01=%d ne11=%d sinks=%d\n",
                                           s.dk, s.dv, Q, ne, ggml_type_name(type_kv), ne01, ne11, (int) sinks);
                                    n_fail++;
                                }
                                n_run++;
                            }
                        }
                    }
                }
            }
        }
    }

    printf("  fa_vec (Q,NE) slice: %d cases run, %d failed\n", n_run, n_fail);

    return n_fail == 0;
}

static bool test_backend(ggml_backend_t backend, ggml_backend_dev_t dev, test_mode mode, const char * op_names_filter, const char * params_filter,
                         printer * output_printer, const char * test_file_path, int parallel_workers) {
    auto filter_test_cases = [](std::vector<std::unique_ptr<test_case>> & test_cases, const char * params_filter) {
        if (params_filter == nullptr) {
            return;
        }

        std::regex params_filter_regex(params_filter);

        for (auto it = test_cases.begin(); it != test_cases.end();) {
            if (!std::regex_search((*it)->vars(), params_filter_regex)) {
                it = test_cases.erase(it);
                continue;
            }

            it++;
        }
    };

    std::vector<std::unique_ptr<test_case>> test_cases;

    if (test_file_path == nullptr) {
        switch (mode) {
        case MODE_TEST:
        case MODE_GRAD:
        case MODE_SUPPORT:
            test_cases = make_test_cases_eval();
            break;
        case MODE_PERF:
            test_cases = make_test_cases_perf();
            break;
        }
    } else {
        test_cases = make_test_cases_from_file(test_file_path);
    }

    filter_test_cases(test_cases, params_filter);

    if (mode == MODE_TEST) {
        ggml_backend_ptr backend_cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL));
        if (backend_cpu == NULL) {
            test_operation_info info("", "", "CPU");
            info.set_error("backend", "Failed to initialize CPU backend");
            output_printer->print_operation(info);
            return false;
        }
        // Use reference implementation on the CPU backend for comparison
        using ggml_backend_cpu_set_use_ref_t = void (*)(ggml_backend_t, bool);
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu.get()));
        auto * set_use_ref = (ggml_backend_cpu_set_use_ref_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref");
        if (set_use_ref) {
            set_use_ref(backend_cpu.get(), true);
        }

        std::atomic<size_t> n_ok = 0;
        std::atomic<size_t> tests_run = 0;
        std::vector<std::string> failed_tests;
        std::mutex failed_tests_mutex;

        // Each worker grabs a chunk of cases at a time. The chunk shrinks as we
        // run out of work so that a few slow tests at the tail get spread across
        // workers instead of landing on one unlucky thread.
        constexpr size_t MAX_TESTS_PER_ITER = 100;
        std::atomic<size_t> test_idx = 0;

        const auto & next_chunk = [&](size_t & my_begin, size_t & my_end) {
            const size_t cur = test_idx.load(std::memory_order_relaxed);
            const size_t remaining = cur < test_cases.size() ? test_cases.size() - cur : 0;
            const size_t chunk = std::max<size_t>(1, std::min<size_t>(MAX_TESTS_PER_ITER, remaining / parallel_workers));
            my_begin = test_idx.fetch_add(chunk);
            my_end = std::min(my_begin + chunk, test_cases.size());
        };

        const auto & run_tests = [&](ggml_backend_t b, ggml_backend_t b_cpu) {
            size_t my_begin, my_end;
            next_chunk(my_begin, my_end);
            while (my_begin < test_cases.size()) {
                for (size_t i = my_begin; i < my_end; ++i) {
                    auto & test = test_cases[i];
                    test_status_t status = test->eval(b, b_cpu, op_names_filter, output_printer);
                    if (status == test_status_t::SKIPPED || status == test_status_t::NOT_SUPPORTED) {
                        continue;
                    }
                    tests_run++;
                    if (status == test_status_t::OK) {
                        n_ok++;
                    } else if (status == test_status_t::FAIL) {
                        std::lock_guard<std::mutex> guard(failed_tests_mutex);
                        failed_tests.push_back(test->current_op_name + "(" + test->vars() + ")");
                    }
                }
                next_chunk(my_begin, my_end);
            }
        };

        if (parallel_workers <= 1) {
            // Reuse the outer backend / backend_cpu so we don't pay an
            // extra CPU backend init.
            run_tests(backend, backend_cpu.get());
        } else {
            std::atomic<size_t> workers_started = 0;

            const auto & eval_worker = [&]() {
                ggml_backend_ptr b(ggml_backend_dev_init(dev, NULL));
                if (b == NULL) {
                    return;
                }

                ggml_backend_ptr b_cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL));
                if (b_cpu == NULL) {
                    return;
                }

                if (set_use_ref) {
                    set_use_ref(b_cpu.get(), true);
                }
                workers_started++;
                run_tests(b.get(), b_cpu.get());
            };

            std::vector<std::thread> threads;
            threads.reserve(parallel_workers);
            for (int i = 0; i < parallel_workers; ++i) {
                threads.emplace_back(eval_worker);
            }
            for (auto & t : threads) {
                t.join();
            }

            if (workers_started == 0 && !test_cases.empty()) {
                return false;
            }
        }

        output_printer->print_summary(test_summary_info(n_ok, tests_run, false));
        output_printer->print_failed_tests(failed_tests);

        const bool slice_ok = run_fa_vec_slice(backend, backend_cpu.get(), op_names_filter);

        return n_ok == tests_run && slice_ok;
    }

    if (mode == MODE_GRAD) {
        test_cases.erase(
            std::remove_if(test_cases.begin(), test_cases.end(), [](const std::unique_ptr<test_case> & tc) {
                return tc->run_whole_graph();
            }),
            test_cases.end()
        );

        size_t n_ok = 0;
        for (auto & test : test_cases) {
            if (test->eval_grad(backend, op_names_filter, output_printer)) {
                n_ok++;
            }
        }
        output_printer->print_summary(test_summary_info(n_ok, test_cases.size(), false));

        return n_ok == test_cases.size();
    }

    if (mode == MODE_PERF) {
        for (auto & test : test_cases) {
            test->eval_perf(backend, op_names_filter, output_printer);
        }
        return true;
    }

    if (mode == MODE_SUPPORT) {
        // Filter out fusion cases
        test_cases.erase(
            std::remove_if(test_cases.begin(), test_cases.end(), [](const std::unique_ptr<test_case> & tc) {
                return tc->run_whole_graph();
            }),
            test_cases.end()
        );

        for (auto & test : test_cases) {
            test->eval_support(backend, op_names_filter, output_printer);
        }
        return true;
    }

    GGML_ABORT("fatal error");
}

static void list_all_ops() {
    printf("GGML operations:\n");
    std::set<std::string> all_ops;

    for (int i = 1; i < GGML_OP_COUNT; i++) {
        all_ops.insert(ggml_op_name((enum ggml_op)i));
    }
    for (int i = 0; i < GGML_UNARY_OP_COUNT; i++) {
        all_ops.insert(ggml_unary_op_name((enum ggml_unary_op)i));
    }
    for (int i = 0; i < GGML_GLU_OP_COUNT; i++) {
        all_ops.insert(ggml_glu_op_name((enum ggml_glu_op)i));
    }
    for (const auto & op : all_ops) {
        printf("  %s\n", op.c_str());
    }
    printf("\nTotal: %zu operations\n", all_ops.size());
}

static void show_test_coverage() {
    std::set<std::string> all_ops;
    for (int i = 1; i < GGML_OP_COUNT; i++) {
        auto op = (enum ggml_op)i;
        if (op == GGML_OP_VIEW      ||
            op == GGML_OP_RESHAPE   ||
            op == GGML_OP_PERMUTE   ||
            op == GGML_OP_TRANSPOSE ||
            op == GGML_OP_CONT      ||
            op == GGML_OP_GLU       ||
            op == GGML_OP_UNARY) {
            continue;
        }
        all_ops.insert(ggml_op_name(op));
    }
    for (int i = 0; i < GGML_UNARY_OP_COUNT; i++) {
        all_ops.insert(ggml_unary_op_name((enum ggml_unary_op)i));
    }
    for (int i = 0; i < GGML_GLU_OP_COUNT; i++) {
        all_ops.insert(ggml_glu_op_name((enum ggml_glu_op)i));
    }
    auto test_cases = make_test_cases_eval();
    // Filter out fusion cases
    test_cases.erase(
        std::remove_if(test_cases.begin(), test_cases.end(), [](const std::unique_ptr<test_case> & tc) {
            return tc->run_whole_graph();
        }),
        test_cases.end()
    );

    std::set<std::string> tested_ops;

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead(),
        /* .mem_base = */ NULL,
        /* .no_alloc = */ true,
    };

    for (auto & test_case : test_cases) {
        ggml_context_ptr ctx(ggml_init(params));
        if (ctx) {
            test_case->mode = MODE_TEST;
            ggml_tensor * out = test_case->build_graph(ctx.get());
            if (out && out->op != GGML_OP_NONE) {
                if (out->op == GGML_OP_UNARY) {
                    tested_ops.insert(ggml_unary_op_name(ggml_get_unary_op(out)));
                } else if (out->op == GGML_OP_GLU) {
                    tested_ops.insert(ggml_glu_op_name(ggml_get_glu_op(out)));
                } else {
                    tested_ops.insert(ggml_op_name(out->op));
                }
            }
        }
    }
    std::set<std::string> covered_ops;
    std::set<std::string> uncovered_ops;
    for (const auto & op : all_ops) {
        if (tested_ops.count(op) > 0) {
            covered_ops.insert(op);
        } else {
            uncovered_ops.insert(op);
        }
    }

    printf("Operations covered by tests (%zu):\n", covered_ops.size());
    for (const auto & op : covered_ops) {
        printf("  ✓ %s\n", op.c_str());
    }
    printf("\nOperations without tests (%zu):\n", uncovered_ops.size());
    for (const auto & op : uncovered_ops) {
        printf("  ✗ %s\n", op.c_str());
    }

    printf("\nCoverage Summary:\n");
    printf("  Total operations: %zu\n", all_ops.size());
    printf("  Tested operations: %zu\n", covered_ops.size());
    printf("  Untested operations: %zu\n", uncovered_ops.size());
    printf("  Coverage: %.1f%%\n", (double)covered_ops.size() / all_ops.size() * 100.0);
}

static void usage(char ** argv) {
    printf("Usage: %s [mode] [-o <op,..>] [-b <backend>] [-p <params regex>] [--output <console|sql|csv>] [--list-ops]", argv[0]);
    printf(" [--show-coverage] [--test-file <path>] [-j <n>]\n");
    printf("    valid modes:\n");
    printf("      - test (default, compare with CPU backend for correctness)\n");
    printf("      - grad (compare gradients from backpropagation with method of finite differences)\n");
    printf("      - perf (performance evaluation)\n");
    printf("      - support (probe backend operation support)\n");
    printf("    op names for -o are as given by ggml_op_desc() (e.g. ADD, MUL_MAT, etc),\n");
    printf("        optionally including the full test case string (e.g. \"ADD(type=f16,ne=[1,1,8,1],nr=[1,1,1,1],nf=1)\")\n");
    printf("    --output specifies output format (default: console, options: console, sql, csv)\n");
    printf("    --list-ops lists all available GGML operations\n");
    printf("    --show-coverage shows test coverage\n");
    printf("    --test-file reads test operators from a test file generated by test-export-graph-ops\n");
    printf("    -j <n> runs tests using <n> parallel worker threads (default: 1, test mode only)\n");
}

int main(int argc, char ** argv) {
    test_mode mode = MODE_TEST;
    output_formats output_format = CONSOLE;
    const char * op_names_filter = nullptr;
    const char * backend_filter = nullptr;
    const char * params_filter = nullptr;
    const char * test_file_path = nullptr;
    int parallel_workers = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "test") == 0) {
            mode = MODE_TEST;
        } else if (strcmp(argv[i], "perf") == 0) {
            mode = MODE_PERF;
        } else if (strcmp(argv[i], "grad") == 0) {
            mode = MODE_GRAD;
        } else if (strcmp(argv[i], "support") == 0) {
            mode = MODE_SUPPORT;
        } else if (strcmp(argv[i], "-o") == 0) {
            if (i + 1 < argc) {
                op_names_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0) {
            if (i + 1 < argc) {
                backend_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-p") == 0) {
            if (i + 1 < argc) {
                params_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--output") == 0) {
            if (i + 1 < argc) {
                if (!output_format_from_str(argv[++i], output_format)) {
                    usage(argv);
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--list-ops") == 0) {
            list_all_ops();
            return 0;
        } else if (strcmp(argv[i], "--show-coverage") == 0) {
            show_test_coverage();
            return 0;
        } else if (strcmp(argv[i], "--test-file") == 0) {
            if (i + 1 < argc) {
                test_file_path = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-j") == 0) {
            if (i + 1 < argc) {
                parallel_workers = atoi(argv[++i]);
                if (parallel_workers < 1) {
                    usage(argv);
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else {
            usage(argv);
            return 1;
        }
    }

    // load and enumerate backends
    ggml_backend_load_all();

    // Create printer for output format
    std::unique_ptr<printer> output_printer = create_printer(output_format);
    if (output_printer) {
        output_printer->print_header();
    }

    output_printer->print_testing_start(testing_start_info(ggml_backend_dev_count()));

    size_t n_ok = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        if (backend_filter != NULL && strcmp(backend_filter, ggml_backend_dev_name(dev)) != 0) {
            output_printer->print_backend_init(
                backend_init_info(i, ggml_backend_dev_count(), ggml_backend_dev_name(dev), true, "Skipping"));
            n_ok++;
            continue;
        }

        if (backend_filter == NULL && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && mode != MODE_GRAD) {
            output_printer->print_backend_init(backend_init_info(
                i, ggml_backend_dev_count(), ggml_backend_dev_name(dev), true, "Skipping CPU backend"));
            n_ok++;
            continue;
        }

        ggml_backend_ptr backend(ggml_backend_dev_init(dev, NULL));
        GGML_ASSERT(backend != NULL);

        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            // TODO: better value for n_threads
            ggml_backend_set_n_threads_fn(backend.get(), N_THREADS);
        }

        size_t free, total;  // NOLINT
        ggml_backend_dev_memory(dev, &free, &total);
        output_printer->print_backend_init(backend_init_info(i, ggml_backend_dev_count(), ggml_backend_dev_name(dev),
                                                             false, "", ggml_backend_dev_description(dev),
                                                             total / 1024 / 1024, free / 1024 / 1024, true));

        bool ok = test_backend(backend.get(), dev, mode, op_names_filter, params_filter, output_printer.get(), test_file_path, parallel_workers);

        if (ok) {
            n_ok++;
        }
        output_printer->print_backend_status(
            backend_status_info(ggml_backend_name(backend.get()), ok ? test_status_t::OK : test_status_t::FAIL));
    }

    ggml_quantize_free();

    if (output_printer) {
        output_printer->print_footer();
    }

    output_printer->print_overall_summary(
        overall_summary_info(n_ok, ggml_backend_dev_count(), n_ok == ggml_backend_dev_count()));

    if (n_ok != ggml_backend_dev_count()) {
        return 1;
    }

    return 0;
}
