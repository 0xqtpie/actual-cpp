#import "ggml-metal-device.h"
#import "ggml-metal-fusion.h"

#import "../ggml-apple-memory.h"
#import "ggml-impl.h"
#import "ggml-backend-impl.h"
#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"

#include <Foundation/Foundation.h>

#include <Metal/Metal.h>

#include <stdatomic.h>

#ifndef TARGET_OS_VISION
#define TARGET_OS_VISION 0
#endif

// create residency sets only on macOS >= 15.0
#if !TARGET_CPU_X86_64 && TARGET_OS_OSX && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000 || \
    TARGET_OS_IOS && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000 || \
    TARGET_OS_TV && __TV_OS_VERSION_MAX_ALLOWED >= 180000 || \
    TARGET_OS_VISION && __VISION_OS_VERSION_MAX_ALLOWED >= 200000
#define GGML_METAL_HAS_RESIDENCY_SETS 1
#endif

// overload of MTLGPUFamilyMetalX (not available in some environments)
static const NSInteger MTLGPUFamilyMetal3_GGML = 5001;
static const NSInteger MTLGPUFamilyMetal4_GGML = 5002;

// overload of MTLGPUFamilyAppleX (not available in some environments)
static const NSInteger MTLGPUFamilyApple10_GGML = 1010;

// MTLLanguageVersion4_0 is not present in older SDKs
static const NSUInteger MTLLanguageVersion4_0_GGML = 4 << 16;

#if !GGML_METAL_EMBED_LIBRARY
// Here to assist with NSBundle Path Hack
@interface GGMLMetalClass : NSObject
@end
@implementation GGMLMetalClass
@end
#endif

//
// MTLFunctionConstantValues wrapper
//

struct ggml_metal_cv {
    MTLFunctionConstantValues * obj;
};

ggml_metal_cv_t ggml_metal_cv_init(void) {
    ggml_metal_cv_t res = calloc(1, sizeof(struct ggml_metal_cv));

    res->obj = [[MTLFunctionConstantValues alloc] init];

    return res;
}

void ggml_metal_cv_free(ggml_metal_cv_t cv) {
    [cv->obj release];
    free(cv);
}

void ggml_metal_cv_set_int16(ggml_metal_cv_t cv, int16_t value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeShort atIndex:idx];
}

void ggml_metal_cv_set_int32(ggml_metal_cv_t cv, int32_t value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeInt atIndex:idx];
}

void ggml_metal_cv_set_bool(ggml_metal_cv_t cv, bool value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeBool atIndex:idx];
}

//
// MTLComputePipelineState wrapper
//

struct ggml_metal_pipeline {
    id<MTLComputePipelineState> obj;
    char name[128];
};

ggml_metal_pipeline_t ggml_metal_pipeline_init(void) {
    ggml_metal_pipeline_t res = calloc(1, sizeof(struct ggml_metal_pipeline));

    *res = (struct ggml_metal_pipeline) {
        /*.obj  =*/ nil,
        /*.name =*/ { 0 },
    };

    return res;
}

void ggml_metal_pipeline_free(ggml_metal_pipeline_t pipeline) {
    [pipeline->obj release];

    free(pipeline);
}

int ggml_metal_pipeline_max_theads_per_threadgroup(struct ggml_metal_pipeline_with_params pipeline) {
    return pipeline.pipeline->obj.maxTotalThreadsPerThreadgroup;
}

//
// MTLLibrary collection (one library per op-source, compiled separately)
//

// Single source of truth for the per-kind metal libraries. The order here
// defines the enum values and every per-kind table below, so adding a library
// is a one-line change here (plus adding its source to CMakeLists.txt).
//   X(suffix, name): name is both the kernels/<name>.metal basename and the
//   ggml_metallib_<name>_{start,end} embed-symbol stem.
#define GGML_METAL_LIBS \
    X(FA_AUX,          fa_aux)         \
    X(FA_F8_E4M3,      fa_f8_e4m3)     \
    X(FA_F16,          fa_f16)         \
    X(FA_F32,          fa_f32)         \
    X(FA_Q4_0,         fa_q4_0)        \
    X(FA_Q4_1,         fa_q4_1)        \
    X(FA_Q5_0,         fa_q5_0)        \
    X(FA_Q5_1,         fa_q5_1)        \
    X(FA_Q8_0,         fa_q8_0)        \
    X(FA_TENSOR,       fa_tensor)      \
    X(FA_VEC_F8_E4M3,  fa_vec_f8_e4m3) \
    X(FA_VEC_F16,      fa_vec_f16)     \
    X(FA_VEC_F32,      fa_vec_f32)     \
    X(FA_VEC_Q4_0,     fa_vec_q4_0)    \
    X(FA_VEC_Q4_1,     fa_vec_q4_1)    \
    X(FA_VEC_Q5_0,     fa_vec_q5_0)    \
    X(FA_VEC_Q5_1,     fa_vec_q5_1)    \
    X(FA_VEC_Q8_0,     fa_vec_q8_0)    \
    X(MUL_MV,          mul_mv)         \
    X(MUL_MV_MMA,      mul_mv_mma)     \
    X(MUL_MM,          mul_mm)         \
    X(MUL_MM_TENSOR,   mul_mm_tensor)  \
    X(QUANTIZE,        quantize)       \
    X(SOFTMAX,         softmax)        \
    X(NORM,            norm)           \
    X(UNARY,           unary)          \
    X(BINBCAST,        binbcast)       \
    X(REDUCE,          reduce)         \
    X(TRI,             tri)            \
    X(SSM,             ssm)            \
    X(WKV,             wkv)            \
    X(GATED_DELTA_NET, gated_delta_net)\
    X(SOLVE_TRI,       solve_tri)      \
    X(ROPE,            rope)           \
    X(CONV,            conv)           \
    X(UPSCALE,         upscale)        \
    X(ARGSORT,         argsort)        \
    X(POOL,            pool)           \
    X(MISC,            misc)

enum ggml_metal_lib_kind {
#define X(e, s) GGML_METAL_LIB_##e,
    GGML_METAL_LIBS
#undef X
    GGML_METAL_LIB_COUNT,
};

static const char * const k_lib_names[GGML_METAL_LIB_COUNT] = {
#define X(e, s) [GGML_METAL_LIB_##e] = #s,
    GGML_METAL_LIBS
#undef X
};

struct ggml_metal_library {
    // Per-kind compiled libraries. When single_library is true, the whole library
    // (e.g. a pre-compiled default.metallib or a from-source build) lives at
    // objs[0] and the remaining slots are nil.
    id<MTLLibrary> objs[GGML_METAL_LIB_COUNT];
    bool single_library; // true: combined library at objs[0]; false: per-kind libs in objs[*]

    // Routing table: kernel function name -> objs[] index, populated from each
    // compiled library's -[MTLLibrary functionNames]. The actual compiled
    // libraries are the single source of truth for which library owns a kernel,
    // so adding kernels later requires no manual routing maintenance.
    // nil in single_library mode (everything resolves to objs[0]).
    NSMutableDictionary<NSString *, NSNumber *> * fn_to_lib;

    // kernels from a second metallib, resolved ahead of the combined library
    NSSet<NSString *> * override_fns;

    ggml_metal_device_t dev;
    ggml_metal_pipelines_t pipelines; // cache of compiled pipelines

    NSLock * lock;
};

// Build the fn_to_lib routing table by querying each compiled library's public
// function names. Call once after all per-kind libraries have been compiled.
static void ggml_metal_library_build_index(ggml_metal_library_t lib) {
    @autoreleasepool {
        NSMutableDictionary<NSString *, NSNumber *> * index = [[NSMutableDictionary alloc] init];
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            for (NSString * fname in [lib->objs[kind] functionNames]) {
                index[fname] = @(kind);
            }
        }
        lib->fn_to_lib = index;
    }
}

// note: defined below, after struct ggml_metal_device
static void ggml_metal_device_disable_tensor(ggml_metal_device_t dev);

// the tensor API headers are exposed to the shader compiler only at Metal language version 4.0
static void ggml_metal_compile_options_set_lang(MTLCompileOptions * options, bool has_tensor) {
    if (!has_tensor) {
        return;
    }

    options.languageVersion = (MTLLanguageVersion) MTLLanguageVersion4_0_GGML;
}

// Parse a `#include "name"` line. Returns the quoted name in *include_name on
// success. Whitespace-tolerant; ignores `#include <...>` (system headers).
static bool ggml_metal_library_parse_quoted_include(NSString * line, NSString ** include_name) {
    NSScanner * scanner = [NSScanner scannerWithString:line];
    scanner.charactersToBeSkipped = [NSCharacterSet whitespaceCharacterSet];

    if (![scanner scanString:@"#" intoString:NULL] ||
        ![scanner scanString:@"include" intoString:NULL] ||
        ![scanner scanString:@"\"" intoString:NULL]) {
        return false;
    }

    NSString * name = nil;
    if (![scanner scanUpToString:@"\"" intoString:&name]) {
        return false;
    }

    if (include_name) {
        *include_name = name;
    }
    return true;
}

// Recursively inline `#include "name"` directives. System includes (<...>),
// `#if/#else/#endif`, and other preprocessor lines are passed through to the
// Metal compiler unchanged. `#pragma once` is dropped since `seen` already
// guards against double-inclusion.
static bool ggml_metal_library_flatten_file(NSMutableString * dst, NSString * path,
                                            NSArray<NSString *> * search_paths,
                                            NSMutableSet<NSString *> * seen, NSError ** error) {
    NSString * key = [path stringByStandardizingPath];
    if ([seen containsObject:key]) {
        return true;
    }
    [seen addObject:key];

    NSString * src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:error];
    if (!src) {
        return false;
    }

    NSFileManager * fm = [NSFileManager defaultManager];
    for (NSString * line in [src componentsSeparatedByString:@"\n"]) {
        NSString * trimmed = [line stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        if ([trimmed isEqualToString:@"#pragma once"]) {
            continue;
        }

        NSString * include_name = nil;
        if (ggml_metal_library_parse_quoted_include(line, &include_name)) {
            NSString * resolved = nil;
            for (NSString * dir in search_paths) {
                NSString * candidate = [dir stringByAppendingPathComponent:include_name];
                if ([fm isReadableFileAtPath:candidate]) {
                    resolved = candidate;
                    break;
                }
            }
            if (!resolved) {
                if (error) {
                    NSString * msg = [NSString stringWithFormat:@"could not resolve include \"%@\" from '%@'", include_name, path];
                    *error = [NSError errorWithDomain:@"ggml-metal-source-flatten" code:1
                                             userInfo:@{NSLocalizedDescriptionKey: msg}];
                }
                return false;
            }
            if (!ggml_metal_library_flatten_file(dst, resolved, search_paths, seen, error)) {
                return false;
            }
            continue;
        }

        [dst appendString:line];
        [dst appendString:@"\n"];
    }

    return true;
}

static NSString * ggml_metal_library_flatten_source(NSString * path_source, NSError ** error) {
    // Search paths cover both runtime layout (build/bin/kernels + build/bin)
    // and source-tree layout (ggml/src/ggml-metal/kernels + ggml/src/ggml-metal + ggml/src).
    NSString * path_kernels = [path_source stringByDeletingLastPathComponent];
    NSString * path_base    = [path_kernels stringByDeletingLastPathComponent];
    NSArray<NSString *> * search_paths = @[
        path_kernels,
        path_base,
        [path_base stringByDeletingLastPathComponent],
    ];

    NSMutableString * src = [[NSMutableString alloc] init];
    NSMutableSet<NSString *> * seen = [NSMutableSet set];

    if (!ggml_metal_library_flatten_file(src, path_source, search_paths, seen, error)) {
        [src release];
        return nil;
    }
    return src;
}

// Compile all per-kind libraries in parallel. `source_for_kind` returns the MSL
// source for a kind (the helper takes ownership and releases it), or nil with
// *err set on failure. On success the objs[] slots are populated and the routing
// index is built; on any failure every error is logged and false is returned
// (the caller is responsible for freeing `res`).
static bool ggml_metal_library_compile_all(
        ggml_metal_library_t res,
        id<MTLDevice> device,
        NSDictionary * prep,
        NSString * (^source_for_kind)(int kind, NSError ** err),
        const char * origin) {
    const int64_t t_start = ggml_time_us();

    int64_t  * t_per_lib   = calloc(GGML_METAL_LIB_COUNT, sizeof(int64_t));
    NSError ** err_per_lib = calloc(GGML_METAL_LIB_COUNT, sizeof(NSError *));
    __block atomic_bool any_failure = false;

    dispatch_group_t group = dispatch_group_create();
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        dispatch_group_async(group, queue, ^{

            const int64_t t0 = ggml_time_us();

            NSError * error = nil;

            NSString * src = source_for_kind(kind, &error);
            if (!src) {
                err_per_lib[kind] = [error retain];
                atomic_store(&any_failure, true);
                return;
            }

            id<MTLLibrary> lib = nil;

            @autoreleasepool {
                MTLCompileOptions * options = [MTLCompileOptions new];
                options.preprocessorMacros = prep;
                ggml_metal_compile_options_set_lang(options, ggml_metal_device_get_props(res->dev)->has_tensor);

                lib = [device newLibraryWithSource:src options:options error:&error];

                [options release];

                // retain the error before the autorelease pool drains it
                if (!lib) {
                    err_per_lib[kind] = [error retain];
                }
            }

            [src release];

            t_per_lib[kind] = ggml_time_us() - t0;

            if (!lib) {
                atomic_store(&any_failure, true);
                return;
            }

            res->objs[kind] = lib;
        });
    }
    dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    dispatch_release(group);

    const bool ok = !atomic_load(&any_failure);

    if (ok) {
        const int64_t t_total = ggml_time_us() - t_start;
        int64_t t_max = 0;
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            GGML_LOG_DEBUG("%s: compiled '%s' library in %.3f sec\n",
                           __func__, k_lib_names[kind], t_per_lib[kind] / 1e6);
            if (t_per_lib[kind] > t_max) t_max = t_per_lib[kind];
        }
        GGML_LOG_INFO("%s: loaded %d libraries from %s in %.3f sec (max single = %.3f sec)\n",
                      __func__, GGML_METAL_LIB_COUNT, origin, t_total / 1e6, t_max / 1e6);

        ggml_metal_library_build_index(res);
    } else {
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            if (err_per_lib[kind]) {
                GGML_LOG_ERROR("%s: failed to build '%s' library: %s\n", __func__,
                               k_lib_names[kind], [[err_per_lib[kind] description] UTF8String]);
                [err_per_lib[kind] release];
            }
        }
    }

    free(err_per_lib);
    free(t_per_lib);

    return ok;
}

// look for <name>.metallib as a bundle resource, then next to the running binary
static NSString * ggml_metal_find_metallib(NSBundle * bundle, NSString * name) {
    NSError * error = nil;

    NSString * path_lib = [bundle pathForResource:name ofType:@"metallib"];
    if (path_lib == nil) {
        // Try to find the resource in the directory where the current binary located.
        NSString * bin_cur = [[NSProcessInfo processInfo] arguments][0];
        NSString * bin_dir = [bin_cur stringByDeletingLastPathComponent];

        NSString * path_lib_default = [NSString pathWithComponents:@[bin_dir, [name stringByAppendingPathExtension:@"metallib"]]];
        if ([[NSFileManager defaultManager] isReadableFileAtPath:path_lib_default]) {
            GGML_LOG_INFO("%s: found '%s'\n", __func__, [path_lib_default UTF8String]);

            NSDictionary * atts = [[NSFileManager defaultManager] attributesOfItemAtPath:path_lib_default error:&error];
            if (atts && atts[NSFileType] == NSFileTypeSymbolicLink) {
                // Optionally, if this is a symlink, try to resolve it.
                path_lib_default = [[NSFileManager defaultManager] destinationOfSymbolicLinkAtPath:path_lib_default error:&error];
                if (path_lib_default && [path_lib_default length] > 0 && ![[path_lib_default substringToIndex:1] isEqualToString:@"/"]) {
                    // It is a relative path, adding the binary directory as directory prefix.
                    path_lib_default = [NSString pathWithComponents:@[bin_dir, path_lib_default]];
                }
                if (!path_lib_default || ![[NSFileManager defaultManager] isReadableFileAtPath:path_lib_default]) {
                    // Link to the resource could not be resolved.
                    path_lib_default = nil;
                } else {
                    GGML_LOG_INFO("%s: symlink resolved '%s'\n", __func__, [path_lib_default UTF8String]);
                }
            }
        } else {
            // The resource couldn't be found in the binary's directory.
            path_lib_default = nil;
        }

        path_lib = path_lib_default;
    }

    return path_lib;
}

ggml_metal_library_t ggml_metal_library_init(ggml_metal_device_t dev) {
    id<MTLDevice> device = ggml_metal_device_get_obj(dev);

    ggml_metal_library_t res = calloc(1, sizeof(struct ggml_metal_library));
    res->dev       = dev;
    res->pipelines = ggml_metal_pipelines_init();
    res->lock      = [NSLock new];

    // shared MTLCompileOptions preprocessor macros (matches the build-time defines)
    NSMutableDictionary * prep = [NSMutableDictionary dictionary];
    if (ggml_metal_device_get_props(dev)->has_bfloat) {
        [prep setObject:@"1" forKey:@"GGML_METAL_HAS_BF16"];
    }
    if (ggml_metal_device_get_props(dev)->has_tensor) {
        [prep setObject:@"1" forKey:@"GGML_METAL_HAS_TENSOR"];
    }
#if GGML_METAL_EMBED_LIBRARY
    [prep setObject:@"1" forKey:@"GGML_METAL_EMBED_LIBRARY"];
#endif

#if GGML_METAL_EMBED_LIBRARY
    GGML_LOG_INFO("%s: using embedded metal library\n", __func__);

    // start/end symbols emitted by CMake (see CMakeLists.txt), one pair per kind
#define X(e, s) extern const char ggml_metallib_##s##_start[]; extern const char ggml_metallib_##s##_end[];
    GGML_METAL_LIBS
#undef X

    static const char * const lib_start[GGML_METAL_LIB_COUNT] = {
#define X(e, s) [GGML_METAL_LIB_##e] = ggml_metallib_##s##_start,
    GGML_METAL_LIBS
#undef X
    };
    static const char * const lib_end[GGML_METAL_LIB_COUNT] = {
#define X(e, s) [GGML_METAL_LIB_##e] = ggml_metallib_##s##_end,
    GGML_METAL_LIBS
#undef X
    };

    const bool ok = ggml_metal_library_compile_all(res, device, prep,
        ^NSString * (int kind, NSError ** err) {
            (void) err;
            return [[NSString alloc] initWithBytes:lib_start[kind]
                                            length:(lib_end[kind] - lib_start[kind])
                                          encoding:NSUTF8StringEncoding];
        }, "embedded data");

    if (!ok) {
        ggml_metal_library_free(res);
        return NULL;
    }

    return res;
#else
#ifdef SWIFT_PACKAGE
    NSBundle * bundle = SWIFTPM_MODULE_BUNDLE;
#else
    NSBundle * bundle = [NSBundle bundleForClass:[GGMLMetalClass class]];
#endif

    const int64_t t_start = ggml_time_us();

    NSError * error = nil;
    NSString * path_lib = ggml_metal_find_metallib(bundle, @"default");

    if (path_lib != nil) {
        // pre-compiled library found: a single combined default.metallib
        NSURL * libURL = [NSURL fileURLWithPath:path_lib];
        GGML_LOG_INFO("%s: loading '%s'\n", __func__, [path_lib UTF8String]);

        res->objs[0]        = [device newLibraryWithURL:libURL error:&error];
        res->single_library = true;
        if (!res->objs[0]) {
            GGML_LOG_ERROR("%s: error: %s\n", __func__, [[error description] UTF8String]);
            ggml_metal_library_free(res);
            return NULL;
        }

        // the tensor API kernels are built into a separate metallib
        if (ggml_metal_device_get_props(dev)->has_tensor) {
            NSString * path_mm = ggml_metal_find_metallib(bundle, @"ggml-tensor");

            id<MTLLibrary> lib_mm = nil;
            if (path_mm != nil) {
                lib_mm = [device newLibraryWithURL:[NSURL fileURLWithPath:path_mm] error:&error];
                if (!lib_mm && error) {
                    GGML_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
                }
            }

            if (lib_mm) {
                GGML_LOG_INFO("%s: loaded '%s'\n", __func__, [path_mm UTF8String]);

                res->objs[GGML_METAL_LIB_MUL_MM] = [lib_mm retain];
                res->override_fns                = [[NSSet setWithArray:[lib_mm functionNames]] retain];
            } else {
                GGML_LOG_INFO("%s: ggml-tensor.metallib not found - disabling the tensor API\n", __func__);

                ggml_metal_device_disable_tensor(dev);
            }
        }

        GGML_LOG_INFO("%s: loaded in %.3f sec\n", __func__, (ggml_time_us() - t_start) / 1e6);
        return res;
    }

    // no pre-compiled metallib: fall back to compiling each kernel source separately
    GGML_LOG_INFO("%s: default.metallib not found, loading kernel sources\n", __func__);

    NSString * path_resource = [[NSProcessInfo processInfo].environment objectForKey:@"GGML_METAL_PATH_RESOURCES"];
    if (path_resource) {
        GGML_LOG_INFO("%s: GGML_METAL_PATH_RESOURCES = %s\n", __func__, [path_resource UTF8String]);
    }

    // resolve each kind's source path up front (file lookup/logging stays on the calling thread)
    NSString ** path_per_kind = calloc(GGML_METAL_LIB_COUNT, sizeof(NSString *));
    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        NSString * rel = [NSString stringWithFormat:@"kernels/%s.metal", k_lib_names[kind]];

        NSString * path_source = nil;
        if (path_resource) {
            path_source = [path_resource stringByAppendingPathComponent:rel];
        } else {
            NSString * stem = [NSString stringWithFormat:@"kernels/%s", k_lib_names[kind]];
            path_source = [bundle pathForResource:stem ofType:@"metal"];
        }

        if (path_source == nil || ![[NSFileManager defaultManager] isReadableFileAtPath:path_source]) {
            GGML_LOG_WARN("%s: could not locate %s in bundle, falling back to cwd\n", __func__, [rel UTF8String]);
            path_source = rel;
        }

        GGML_LOG_DEBUG("%s: loading '%s'\n", __func__, [path_source UTF8String]);

        path_per_kind[kind] = [path_source retain];
    }

    const bool ok = ggml_metal_library_compile_all(res, device, prep,
        ^NSString * (int kind, NSError ** err) {
            return ggml_metal_library_flatten_source(path_per_kind[kind], err);
        }, "source");

    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        [path_per_kind[kind] release];
    }
    free(path_per_kind);

    if (!ok) {
        ggml_metal_library_free(res);
        return NULL;
    }

    return res;
#endif
}

ggml_metal_library_t ggml_metal_library_init_from_source(ggml_metal_device_t dev, const char * source, bool verbose) {
    if (source == NULL) {
        GGML_LOG_ERROR("%s: source is NULL\n", __func__);
        return NULL;
    }

    id<MTLDevice> device = ggml_metal_device_get_obj(dev);
    id<MTLLibrary> library = nil;
    NSError * error = nil;

    const int64_t t_start = ggml_time_us();

    NSString * src = [[NSString alloc] initWithBytes:source
                                              length:strlen(source)
                                            encoding:NSUTF8StringEncoding];
    if (!src) {
        GGML_LOG_ERROR("%s: failed to create NSString from source\n", __func__);
        return NULL;
    }

    @autoreleasepool {
        NSMutableDictionary * prep = [NSMutableDictionary dictionary];

        MTLCompileOptions * options = [MTLCompileOptions new];
        options.preprocessorMacros = prep;
        ggml_metal_compile_options_set_lang(options, ggml_metal_device_get_props(dev)->has_tensor);

        library = [device newLibraryWithSource:src options:options error:&error];
        if (error) {
            if (verbose) {
                GGML_LOG_ERROR("%s: error compiling source: %s\n", __func__, [[error description] UTF8String]);
            } else {
                GGML_LOG_ERROR("%s: error compiling source\n", __func__);
            }
            library = nil;
        }

        [options release];
    }

    [src release];

    if (!library) {
        if (verbose) {
            GGML_LOG_ERROR("%s: failed to create Metal library from source\n", __func__);
        }

        return NULL;
    }

    if (verbose) {
        GGML_LOG_INFO("%s: compiled in %.3f sec\n", __func__, (ggml_time_us() - t_start) / 1e6);
    }

    ggml_metal_library_t res = calloc(1, sizeof(struct ggml_metal_library));
    if (!res) {
        GGML_LOG_ERROR("%s: calloc failed\n", __func__);
        return NULL;
    }

    res->objs[0]        = library;
    res->single_library = true;
    res->dev            = dev;
    res->pipelines      = ggml_metal_pipelines_init();
    res->lock           = [NSLock new];

    return res;
}

void ggml_metal_library_free(ggml_metal_library_t lib) {
    if (!lib) {
        return;
    }

    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        if (lib->objs[kind]) {
            [lib->objs[kind] release];
        }
    }

    if (lib->fn_to_lib) {
        [lib->fn_to_lib release];
    }

    if (lib->override_fns) {
        [lib->override_fns release];
    }

    ggml_metal_pipelines_free(lib->pipelines);

    [lib->lock release];

    free(lib);
}

ggml_metal_device_t ggml_metal_library_get_device(ggml_metal_library_t lib) {
    return lib->dev;
}

struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline(ggml_metal_library_t lib, const char * name) {
    [lib->lock lock];

    struct ggml_metal_pipeline_with_params res = {
        /*.pipeline =*/ nil,
        /*.nsg      =*/ 0,
        /*.nr0      =*/ 0,
        /*.nr1      =*/ 0,
        /*.smem     =*/ 0,
        /*.c4       =*/ false,
        /*.cnt      =*/ false,
    };

    res.pipeline = ggml_metal_pipelines_get(lib->pipelines, name);

    [lib->lock unlock];

    return res;
}

struct ggml_metal_pipeline_with_params ggml_metal_library_compile_pipeline(ggml_metal_library_t lib, const char * base, const char * name, ggml_metal_cv_t cv) {
    struct ggml_metal_pipeline_with_params res = {
        /*.pipeline =*/ nil,
        /*.nsg      =*/ 0,
        /*.nr0      =*/ 0,
        /*.nr1      =*/ 0,
        /*.smem     =*/ 0,
        /*.c4       =*/ false,
        /*.cnt      =*/ false,
    };

    [lib->lock lock];

    res.pipeline = ggml_metal_pipelines_get(lib->pipelines, name);
    if (res.pipeline) {
        [lib->lock unlock];

        return res;
    }

    @autoreleasepool {
        NSError * error = nil;

        NSString * base_func = [NSString stringWithUTF8String:base];

        GGML_LOG_DEBUG("%s: compiling pipeline: base = '%s', name = '%s'\n", __func__, base, name);

        // route to the library that actually defines this kernel; fn_to_lib is
        // built from -[MTLLibrary functionNames] so it's always in sync
        int lib_idx = 0;
        if (lib->override_fns && [lib->override_fns containsObject:base_func]) {
            lib_idx = GGML_METAL_LIB_MUL_MM;
        } else if (!lib->single_library) {
            NSNumber * idx = lib->fn_to_lib[base_func];
            if (!idx) {
                [lib->lock unlock];

                GGML_LOG_ERROR("%s: kernel not found in any metal library: base = '%s', name = '%s'\n", __func__, base, name);

                return res;
            }
            lib_idx = [idx intValue];
        }

        id<MTLLibrary> mtl_lib = lib->objs[lib_idx];

        id<MTLFunction> mtl_function;
        if (!cv) {
            mtl_function = [mtl_lib newFunctionWithName:base_func];
        } else {
            mtl_function = [mtl_lib newFunctionWithName:base_func constantValues:cv->obj error:&error];
        }
        if (!mtl_function) {
            [lib->lock unlock];

            GGML_LOG_ERROR("%s: failed to compile pipeline: base = '%s', name = '%s'\n", __func__, base, name);
            if (error) {
                GGML_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
            }

            return res;
        }

        id<MTLDevice> device = ggml_metal_device_get_obj(lib->dev);
        id<MTLComputePipelineState> obj = [device newComputePipelineStateWithFunction:mtl_function error:&error];

        [mtl_function release];

        if (!obj) {
            [lib->lock unlock];

            GGML_LOG_ERROR("%s: failed to create pipeline state: base = '%s', name = '%s'\n", __func__, base, name);
            if (error) {
                GGML_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
            }

            return res;
        }

        GGML_LOG_DEBUG("%s: loaded %-40s %16p | th_max = %4d | th_width = %4d\n", __func__, name,
                (void *) obj,
                (int)    obj.maxTotalThreadsPerThreadgroup,
                (int)    obj.threadExecutionWidth);

        if (obj.maxTotalThreadsPerThreadgroup == 0 || obj.threadExecutionWidth == 0) {
            [obj release];

            [lib->lock unlock];

            GGML_LOG_ERROR("%s: incompatible pipeline %s\n", __func__, name);

            return res;
        }

        res.pipeline = ggml_metal_pipeline_init();
        res.pipeline->obj = obj;
        snprintf(res.pipeline->name, sizeof(res.pipeline->name), "%s", name);

        ggml_metal_pipelines_add(lib->pipelines, name, res.pipeline);
    }

    [lib->lock unlock];

    return res;
}

//
// MTLComputeCommandEncoder wrapper
//

struct ggml_metal_encoder {
    id<MTLComputeCommandEncoder> obj;
    bool record;
    char pipes[512];
};

ggml_metal_encoder_t ggml_metal_encoder_init(ggml_metal_cmd_buf_t cmd_buf_raw, bool concurrent) {
    ggml_metal_encoder_t res = calloc(1, sizeof(struct ggml_metal_encoder));

    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;

    if (concurrent) {
        res->obj = [cmd_buf computeCommandEncoderWithDispatchType: MTLDispatchTypeConcurrent];
    } else {
        res->obj = [cmd_buf computeCommandEncoder];
    }

    [res->obj retain];

    return res;
}

void ggml_metal_encoder_free(ggml_metal_encoder_t encoder) {
    [encoder->obj release];
    free(encoder);
}

void ggml_metal_encoder_debug_group_push(ggml_metal_encoder_t encoder, const char * name) {
    @autoreleasepool {
        [encoder->obj pushDebugGroup:[NSString stringWithCString:name encoding:NSUTF8StringEncoding]];
    }
}

void ggml_metal_encoder_debug_group_pop (ggml_metal_encoder_t encoder) {
    [encoder->obj popDebugGroup];
}

void ggml_metal_encoder_set_pipeline(ggml_metal_encoder_t encoder, struct ggml_metal_pipeline_with_params pipeline) {
    if (!pipeline.pipeline) {
        GGML_ABORT("%s: nil Metal pipeline (missing kernel; see compile_pipeline log above)\n", __func__);
    }

    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];

    if (!encoder->record) {
        return;
    }

    const size_t n = strlen(encoder->pipes);
    if (n + 2 < sizeof(encoder->pipes)) {
        snprintf(encoder->pipes + n, sizeof(encoder->pipes) - n, "%s%s", n ? "+" : "", pipeline.pipeline->name);
    }
}

void ggml_metal_encoder_record_pipelines(ggml_metal_encoder_t encoder) {
    encoder->record = true;
}

const char * ggml_metal_encoder_get_pipelines(ggml_metal_encoder_t encoder) {
    return encoder->pipes;
}

void ggml_metal_encoder_set_bytes(ggml_metal_encoder_t encoder, void * data, size_t size, int idx) {
    [encoder->obj setBytes:data length:size atIndex:idx];
}

void ggml_metal_encoder_set_buffer(ggml_metal_encoder_t encoder, struct ggml_metal_buffer_id buffer, int idx) {
    [encoder->obj setBuffer:buffer.metal offset:buffer.offs atIndex:idx];
}

void ggml_metal_encoder_set_threadgroup_memory_size(ggml_metal_encoder_t encoder, size_t size, int idx) {
    // ref: https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setthreadgroupmemorylength(_:index:)
    GGML_ASSERT(size % 16 == 0);

    [encoder->obj setThreadgroupMemoryLength:size atIndex:idx];
}

void ggml_metal_encoder_dispatch_threadgroups(ggml_metal_encoder_t encoder, int tg0, int tg1, int tg2, int tptg0, int tptg1, int tptg2) {
    [encoder->obj dispatchThreadgroups:MTLSizeMake(tg0, tg1, tg2) threadsPerThreadgroup:MTLSizeMake(tptg0, tptg1, tptg2)];
}

void ggml_metal_encoder_memory_barrier(ggml_metal_encoder_t encoder) {
    [encoder->obj memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void ggml_metal_encoder_end_encoding(ggml_metal_encoder_t encoder) {
    [encoder->obj endEncoding];
}

struct ggml_metal_device {
    id<MTLDevice> mtl_device;

    // a single global queue shared by all Metal backends
    // technically not needed for devices with unified memory, but enables discrete GPUs support
    // ref: https://github.com/ggml-org/llama.cpp/pull/15906
    id<MTLCommandQueue> mtl_queue;

    ggml_metal_rsets_t rsets;

    ggml_metal_library_t library;
    ggml_metal_library_t library_q8i; // compiled only when GGML_METAL_Q8_0_INT8 is set, see ggml_metal_device_init_q8i
    ggml_metal_library_t library_q4kt; // compiled unless GGML_METAL_Q4K_TENSOR=0 and GGML_METAL_Q8_0_TENSOR=0, see ggml_metal_device_init_q4kt

    struct ggml_metal_device_props props;

    // shared fusion debugging context
    struct ggml_metal_fusion_info * finfo;

    // virtual address for GPU memory allocations
    atomic_uintptr_t addr_virt;
};

//
// MTLResidenceSet wrapper
//

struct ggml_metal_rsets {
    NSLock * lock;

    NSMutableArray * data;

    // number of seconds since the last graph computation
    // keep the residency sets wired for that amount of time to avoid being collected by the OS
    int keep_alive_s;
    int loops_per_s;
    int time_per_loop_ms;

    // background heartbeat thread to keep the residency sets alive
    atomic_bool d_stop;
    atomic_int  d_loop;

    dispatch_group_t d_group;
};

#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
static void ggml_metal_dummy_work(ggml_metal_device_t dev) {
    if (dev->mtl_queue == nil) {
        return;
    }

    @autoreleasepool {
        // perform a minimal dummy operation on the GPU
        id<MTLBuffer> buf = [dev->mtl_device newBufferWithLength:1 options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cmd_buf = [dev->mtl_queue commandBuffer];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder fillBuffer:buf range:NSMakeRange(0, 1) value:0];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [buf release];
    }
}
#endif

ggml_metal_rsets_t ggml_metal_rsets_init(ggml_metal_device_t dev) {
    ggml_metal_rsets_t res = calloc(1, sizeof(struct ggml_metal_rsets));

    res->lock = [[NSLock alloc] init];
    res->data = [[NSMutableArray alloc] init];

    // by default keep the memory wired for 3 minutes
    res->keep_alive_s = 3*60;

    const char * GGML_METAL_RESIDENCY_KEEP_ALIVE_S = getenv("GGML_METAL_RESIDENCY_KEEP_ALIVE_S");
    if (GGML_METAL_RESIDENCY_KEEP_ALIVE_S) {
        res->keep_alive_s = atoi(GGML_METAL_RESIDENCY_KEEP_ALIVE_S);
    }

    if (res->keep_alive_s <= 0) {
        res->keep_alive_s = 3*60;
    }

    res->time_per_loop_ms = 5;
    res->loops_per_s = 1000/res->time_per_loop_ms;

    GGML_LOG_INFO("%s: creating a residency set collection (keep_alive = %d s)\n", __func__, res->keep_alive_s);

    atomic_store_explicit(&res->d_stop, false, memory_order_relaxed);
    atomic_store_explicit(&res->d_loop, res->loops_per_s*res->keep_alive_s, memory_order_relaxed);

    res->d_group = dispatch_group_create();

    // start a background thread that periodically requests residency for all the currently active sets in the collection
    // the requests stop after a certain amount of time (keep_alive_s) of inactivity
    dispatch_queue_t d_queue = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    dispatch_group_async(res->d_group, d_queue, ^{
#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
        if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
              while (!atomic_load_explicit(&res->d_stop, memory_order_relaxed)) {
                  if (atomic_load_explicit(&res->d_loop, memory_order_relaxed) > 0) {
                      [res->lock lock];

                      for (int i = 0; i < (int) res->data.count; ++i) {
                          [res->data[i] requestResidency];
                      }

                      atomic_fetch_sub_explicit(&res->d_loop, 1, memory_order_relaxed);

                      [res->lock unlock];
                  }

                  usleep(res->time_per_loop_ms * 1000);
              }
        }
#endif
    });

#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        // workaround for residency set memory not being released if no GPU operation occurs
        // https://developer.apple.com/forums/thread/839089
        // https://github.com/ggml-org/llama.cpp/issues/25937
        ggml_metal_dummy_work(dev);
    }
#endif

    return res;
}

void ggml_metal_rsets_free(ggml_metal_rsets_t rsets) {
    if (rsets == NULL) {
        return;
    }

    // note: if you hit this assert, most likely you haven't deallocated all Metal resources before exiting
    GGML_ASSERT([rsets->data count] == 0);

    atomic_store_explicit(&rsets->d_stop, true, memory_order_relaxed);

    dispatch_group_wait(rsets->d_group, DISPATCH_TIME_FOREVER);
    dispatch_release(rsets->d_group);

    [rsets->data release];
    [rsets->lock release];

    free(rsets);
}

static const struct {
    const char *              name;
    const char *              token;
    enum ggml_metal_device_id id;
} k_metal_devices[] = {
#define DEV(name, id) { name, #id, id }
    DEV("M1",       GGML_METAL_DEVICE_M1),
    DEV("M1 Pro",   GGML_METAL_DEVICE_M1_PRO),
    DEV("M1 Max",   GGML_METAL_DEVICE_M1_MAX),
    DEV("M1 Ultra", GGML_METAL_DEVICE_M1_ULTRA),
    DEV("M2",       GGML_METAL_DEVICE_M2),
    DEV("M2 Pro",   GGML_METAL_DEVICE_M2_PRO),
    DEV("M2 Max",   GGML_METAL_DEVICE_M2_MAX),
    DEV("M2 Ultra", GGML_METAL_DEVICE_M2_ULTRA),
    DEV("M3",       GGML_METAL_DEVICE_M3),
    DEV("M3 Pro",   GGML_METAL_DEVICE_M3_PRO),
    DEV("M3 Max",   GGML_METAL_DEVICE_M3_MAX),
    DEV("M3 Ultra", GGML_METAL_DEVICE_M3_ULTRA),
    DEV("M4",       GGML_METAL_DEVICE_M4),
    DEV("M4 Pro",   GGML_METAL_DEVICE_M4_PRO),
    DEV("M4 Max",   GGML_METAL_DEVICE_M4_MAX),
    DEV("M5",       GGML_METAL_DEVICE_M5),
    DEV("M5 Pro",   GGML_METAL_DEVICE_M5_PRO),
    DEV("M5 Max",   GGML_METAL_DEVICE_M5_MAX),
    DEV("M5 Ultra", GGML_METAL_DEVICE_M5_ULTRA),
    DEV("A18 Pro",  GGML_METAL_DEVICE_A18_PRO),
#undef DEV
};

static enum ggml_metal_device_id ggml_metal_device_id_parse(const char * name) {
    if (!name) {
        return GGML_METAL_DEVICE_GENERIC;
    }

    static const char prefix[] = "Apple ";
    if (strncmp(name, prefix, sizeof(prefix) - 1) != 0) {
        return GGML_METAL_DEVICE_GENERIC;
    }
    const char * suffix = name + sizeof(prefix) - 1;

    for (size_t i = 0; i < sizeof(k_metal_devices)/sizeof(k_metal_devices[0]); ++i) {
        if (strcmp(suffix, k_metal_devices[i].name) == 0) {
            return k_metal_devices[i].id;
        }
    }
    return GGML_METAL_DEVICE_GENERIC;
}

const char * ggml_metal_device_id_token(enum ggml_metal_device_id id) {
    for (size_t i = 0; i < sizeof(k_metal_devices)/sizeof(k_metal_devices[0]); ++i) {
        if (k_metal_devices[i].id == id) {
            return k_metal_devices[i].token;
        }
    }
    return "GGML_METAL_DEVICE_GENERIC";
}

//
// int8 Q8_0 GEMM (GGML_METAL_Q8_0_INT8): compiled on request and enabled only after an on-device self-test
//

#if GGML_METAL_EMBED_LIBRARY
extern const char ggml_metallib_mul_mm_q8i_start[];
extern const char ggml_metallib_mul_mm_q8i_end[];
extern const char ggml_metallib_mul_mm_q4kt_start[];
extern const char ggml_metallib_mul_mm_q4kt_end[];
#endif

// A kernel source compiled on request (METALLIB_KERNEL_SOURCES_LAZY) into its own library.
// name: the source file name without extension, e.g. "mul_mm_q8i".
static ggml_metal_library_t ggml_metal_library_init_lazy(ggml_metal_device_t dev, const char * name, const char * embed_start, const char * embed_end) {
    NSError * error = nil;

#if GGML_METAL_EMBED_LIBRARY
    GGML_UNUSED(name);
    NSString * src = [[NSString alloc] initWithBytes:embed_start
                                              length:(embed_end - embed_start)
                                            encoding:NSUTF8StringEncoding];
#else
    GGML_UNUSED(embed_start);
    GGML_UNUSED(embed_end);
#ifdef SWIFT_PACKAGE
    NSBundle * bundle = SWIFTPM_MODULE_BUNDLE;
#else
    NSBundle * bundle = [NSBundle bundleForClass:[GGMLMetalClass class]];
#endif
    NSString * path_resource = [[NSProcessInfo processInfo].environment objectForKey:@"GGML_METAL_PATH_RESOURCES"];
    NSString * path_source = path_resource
        ? [path_resource stringByAppendingPathComponent:[NSString stringWithFormat:@"kernels/%s.metal", name]]
        : [bundle pathForResource:[NSString stringWithFormat:@"kernels/%s", name] ofType:@"metal"];
    if (path_source == nil || ![[NSFileManager defaultManager] isReadableFileAtPath:path_source]) {
        GGML_LOG_WARN("%s: kernels/%s.metal not found\n", __func__, name);
        return NULL;
    }
    NSString * src = ggml_metal_library_flatten_source(path_source, &error);
#endif
    if (!src) {
        GGML_LOG_WARN("%s: failed to read the source: %s\n", __func__, error ? [[error description] UTF8String] : "");
        return NULL;
    }

    id<MTLLibrary> library = nil;
    @autoreleasepool {
        NSMutableDictionary * prep = [NSMutableDictionary dictionary];
        [prep setObject:@"1" forKey:@"GGML_METAL_HAS_TENSOR"];
        if (dev->props.has_bfloat) {
            [prep setObject:@"1" forKey:@"GGML_METAL_HAS_BF16"];
        }
#if GGML_METAL_EMBED_LIBRARY
        [prep setObject:@"1" forKey:@"GGML_METAL_EMBED_LIBRARY"];
#endif
        MTLCompileOptions * options = [MTLCompileOptions new];
        options.preprocessorMacros = prep;
        ggml_metal_compile_options_set_lang(options, true);

        library = [dev->mtl_device newLibraryWithSource:src options:options error:&error];
        if (!library) {
            GGML_LOG_WARN("%s: compile failed: %s\n", __func__, [[error description] UTF8String]);
        }
        [options release];
    }
    [src release];

    if (!library) {
        return NULL;
    }

    ggml_metal_library_t res = calloc(1, sizeof(struct ggml_metal_library));
    res->objs[0]        = library;
    res->single_library = true;
    res->dev            = dev;
    res->pipelines      = ggml_metal_pipelines_init();
    res->lock           = [NSLock new];

    return res;
}

#if GGML_METAL_EMBED_LIBRARY
#define GGML_METAL_LAZY_EMBED(name) ggml_metallib_##name##_start, ggml_metallib_##name##_end
#else
#define GGML_METAL_LAZY_EMBED(name) NULL, NULL
#endif

static ggml_metal_library_t ggml_metal_library_init_q8i(ggml_metal_device_t dev) {
    return ggml_metal_library_init_lazy(dev, "mul_mm_q8i", GGML_METAL_LAZY_EMBED(mul_mm_q8i));
}

// The destination element map of the kernel's 32x32 int8 op as the API reports it on this device.
// api_ok: every element in range and the 32x32 tile covered exactly once (the API-map kernel is correct).
// fm_ok:  additionally exactly the fixed map of kernel_mul_mm_q8_0_i8_fm.
static bool ggml_metal_q8i_check_map(ggml_metal_device_t dev, ggml_metal_library_t lib, bool * api_ok, bool * fm_ok) {
    *api_ok = false;
    *fm_ok  = false;

    struct ggml_metal_pipeline_with_params ppl = ggml_metal_library_compile_pipeline(lib, "kernel_mul_mm_q8i_map", "kernel_mul_mm_q8i_map", nil);
    if (!ppl.pipeline) {
        return false;
    }

    enum { CAP = 32, N_OUT = 1 + 3*32*CAP };
    id<MTLBuffer> buf = [dev->mtl_device newBufferWithLength:N_OUT*sizeof(int32_t) options:MTLResourceStorageModeShared];

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [dev->mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ppl.pipeline->obj];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            [buf release];
            return false;
        }
    }

    const int32_t * out = (const int32_t *) buf.contents;
    const int cap = out[0];

    bool api = cap >= 1 && cap <= CAP;
    bool fm  = cap == CAP;
    int seen[32][32] = { { 0 } };
    for (int lane = 0; lane < 32 && api; ++lane) {
        const int32_t * e = out + 1 + 3*lane*CAP;
        const int tn = e[1], tm = e[2];
        fm = fm && e[0] && tn % 4 == 0;
        for (int i = 0; i < cap && api; ++i) {
            const int valid = e[3*i + 0], n = e[3*i + 1], m = e[3*i + 2];
            if (!valid) {
                fm = false;
                continue;
            }
            if (n < 0 || n >= 32 || m < 0 || m >= 32 || seen[n][m]++) {
                api = false;
                break;
            }
            fm = fm && n == tn + (i & 3) + 16*((i >> 3) & 1) && m == tm + 8*(((i >> 2) & 1) + 2*(i >> 4));
        }
    }
    for (int n = 0; n < 32 && api; ++n) {
        for (int m = 0; m < 32; ++m) {
            api = api && seen[n][m] == 1;
        }
    }

    [buf release];

    *api_ok = api;
    *fm_ok  = api && fm;
    return true;
}

// Run the quantizer and one GEMM variant on a small problem with a token tail, a zero block and an
// outlier, and compare every output bitwise with the C oracle of the numerics contract.
static bool ggml_metal_q8i_self_test(ggml_metal_device_t dev, ggml_metal_library_t lib, bool fm) {
    struct ggml_metal_pipeline_with_params pq = ggml_metal_library_get_pipeline_quantize_q8_x(lib);
    struct ggml_metal_pipeline_with_params pm = ggml_metal_library_get_pipeline_mul_mm_q8_0_i8(lib, fm);
    if (!pq.pipeline || !pm.pipeline) {
        return false;
    }
    if ((int) pm.pipeline->obj.maxTotalThreadsPerThreadgroup < 32*pm.nsg || (size_t) pm.smem > dev->props.max_theadgroup_memory_size) {
        GGML_LOG_WARN("%s: pipeline limits too small (max threads %d, need %d)\n", __func__,
                (int) pm.pipeline->obj.maxTotalThreadsPerThreadgroup, 32*pm.nsg);
        return false;
    }

    enum { M = 200, MP = 256, N = 128, K = 256, KB = K/32, NB01 = 34*KB };

    id<MTLBuffer> bw  = [dev->mtl_device newBufferWithLength:N*NB01            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bx  = [dev->mtl_device newBufferWithLength:M*K*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxq = [dev->mtl_device newBufferWithLength:MP*K               options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxd = [dev->mtl_device newBufferWithLength:MP*KB*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> by  = [dev->mtl_device newBufferWithLength:M*N*sizeof(float) options:MTLResourceStorageModeShared];

    uint8_t * w = (uint8_t *) bw.contents;
    float   * x = (float   *) bx.contents;

    uint32_t rng = 0x12345678u;
#define Q8I_RND() (rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5, rng)
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < KB; ++b) {
            uint8_t * blk = w + n*NB01 + 34*b;
            const ggml_fp16_t d = ggml_fp32_to_fp16(0.001f + 0.02f*(Q8I_RND() % 1000)/1000.0f);
            memcpy(blk, &d, 2);
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = (uint8_t) (int8_t) ((int) (Q8I_RND() % 255) - 127);
            }
        }
    }
    for (int i = 0; i < M*K; ++i) {
        x[i] = 2.0f*(Q8I_RND() % 100000)/100000.0f - 1.0f;
    }
#undef Q8I_RND
    for (int i = 0; i < 32; ++i) {
        x[3*K + 32 + i] = 0.0f;
    }
    x[5*K + 70] = 1000.0f;

    const ggml_metal_kargs_mul_mm_q8i args = {
        /*.ne00 =*/ K,
        /*.ne01 =*/ N,
        /*.ne11 =*/ M,
        /*.ne0  =*/ N,
        /*.nb01 =*/ NB01,
        /*.nb11 =*/ K*sizeof(float),
    };

    bool ok = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [dev->mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pq.pipeline->obj];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bx  offset:0 atIndex:1];
        [enc setBuffer:bxq offset:0 atIndex:2];
        [enc setBuffer:bxd offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((MP*KB + 255)/256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pm.pipeline->obj];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bw  offset:0 atIndex:1];
        [enc setBuffer:bxq offset:0 atIndex:2];
        [enc setBuffer:bxd offset:0 atIndex:3];
        [enc setBuffer:by  offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:pm.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((M + pm.nr1 - 1)/pm.nr1, N/pm.nr0, 1) threadsPerThreadgroup:MTLSizeMake(32, pm.nsg, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        ok = cmd.status == MTLCommandBufferStatusCompleted;
    }

    // C oracle: q = round(x*(127/amax)), dx = 1/(127/amax); y = sequential fma over blocks of (float) dot * RN(dw*dx)
    int n_bad = 0;
    if (ok) {
        int8_t * xq = malloc(M*K);
        float  * xd = malloc(M*KB*sizeof(float));
        for (int m = 0; m < M; ++m) {
            for (int b = 0; b < KB; ++b) {
                const float * xb = x + m*K + 32*b;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    amax = fmaxf(amax, fabsf(xb[i]));
                }
                const float dinv = 127.0f/amax;
                for (int i = 0; i < 32; ++i) {
                    xq[m*K + 32*b + i] = amax == 0.0f ? 0 : (int8_t) roundf(xb[i]*dinv);
                }
                xd[b*M + m] = amax == 0.0f ? 0.0f : 1.0f/dinv;
            }
        }
        const float * y = (const float *) by.contents;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int b = 0; b < KB; ++b) {
                    const uint8_t * blk = w + n*NB01 + 34*b;
                    ggml_fp16_t dh;
                    memcpy(&dh, blk, 2);
                    int32_t dot = 0;
                    for (int i = 0; i < 32; ++i) {
                        dot += (int32_t) (int8_t) blk[2 + i] * (int32_t) xq[m*K + 32*b + i];
                    }
                    const float p = ggml_fp16_to_fp32(dh) * xd[b*M + m];
                    acc = fmaf((float) dot, p, acc);
                }
                n_bad += memcmp(&acc, &y[m*N + n], sizeof(float)) != 0;
            }
        }
        free(xq);
        free(xd);
        ok = n_bad == 0;
    }

    GGML_LOG_INFO("%s: %s map: %d/%d outputs bitwise equal to the oracle\n", __func__, fm ? "fixed" : "API", M*N - n_bad, M*N);

    [bw release];
    [bx release];
    [bxq release];
    [bxd release];
    [by release];

    return ok;
}

// The fused FFN kernel (gate/up GEMMs + swiglu + quantize for ffn_down) against the unfused sequence it replaces,
// run on this device: two plain GEMMs, the main library's kernel_swiglu_f32 and the quantizer. Both images (int8
// and scales, pad rows included) must be bitwise equal. This also checks the pipeline limits of the fused kernel.
static bool ggml_metal_q8i_self_test_glu(ggml_metal_device_t dev, ggml_metal_library_t lib) {
    struct ggml_metal_pipeline_with_params pq = ggml_metal_library_get_pipeline_quantize_q8_x(lib);
    struct ggml_metal_pipeline_with_params pm = ggml_metal_library_get_pipeline_mul_mm_q8_0_i8(lib, true);
    struct ggml_metal_pipeline_with_params pf = ggml_metal_library_get_pipeline_mul_mm_q8_0_i8_swiglu(lib);
    struct ggml_metal_pipeline_with_params ps = ggml_metal_library_get_pipeline(dev->library, "kernel_swiglu_f32");
    if (!ps.pipeline) {
        ps = ggml_metal_library_compile_pipeline(dev->library, "kernel_swiglu_f32", "kernel_swiglu_f32", nil);
    }
    if (!pq.pipeline || !pm.pipeline || !pf.pipeline || !ps.pipeline) {
        GGML_LOG_WARN("%s: fused FFN pipelines unavailable\n", __func__);
        return false;
    }
    if ((int) pf.pipeline->obj.maxTotalThreadsPerThreadgroup < 32*pf.nsg || (size_t) pf.smem > dev->props.max_theadgroup_memory_size) {
        GGML_LOG_WARN("%s: fused FFN pipeline limits too small (max threads %d, need %d; smem %zu, max %zu)\n", __func__,
                (int) pf.pipeline->obj.maxTotalThreadsPerThreadgroup, 32*pf.nsg, (size_t) pf.smem,
                (size_t) dev->props.max_theadgroup_memory_size);
        return false;
    }

    enum { M = 200, MP = 256, N = 128, K = 256, KB = K/32, NB01 = 34*KB, NBQ = MP*N, NBD = MP*(N/32)*4 };

    id<MTLBuffer> bwg = [dev->mtl_device newBufferWithLength:N*NB01              options:MTLResourceStorageModeShared];
    id<MTLBuffer> bwu = [dev->mtl_device newBufferWithLength:N*NB01              options:MTLResourceStorageModeShared];
    id<MTLBuffer> bx  = [dev->mtl_device newBufferWithLength:M*K*sizeof(float)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxq = [dev->mtl_device newBufferWithLength:MP*K                options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxd = [dev->mtl_device newBufferWithLength:MP*KB*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bg  = [dev->mtl_device newBufferWithLength:M*N*sizeof(float)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bu  = [dev->mtl_device newBufferWithLength:M*N*sizeof(float)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bh  = [dev->mtl_device newBufferWithLength:M*N*sizeof(float)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bq0 = [dev->mtl_device newBufferWithLength:NBQ options:MTLResourceStorageModeShared];
    id<MTLBuffer> bd0 = [dev->mtl_device newBufferWithLength:NBD options:MTLResourceStorageModeShared];
    id<MTLBuffer> bq1 = [dev->mtl_device newBufferWithLength:NBQ options:MTLResourceStorageModeShared];
    id<MTLBuffer> bd1 = [dev->mtl_device newBufferWithLength:NBD options:MTLResourceStorageModeShared];

    uint32_t rng = 0x9e3779b9u;
#define Q8I_RND() (rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5, rng)
    for (int t = 0; t < 2; ++t) {
        uint8_t * w = (uint8_t *) (t == 0 ? bwg : bwu).contents;
        for (int n = 0; n < N; ++n) {
            for (int b = 0; b < KB; ++b) {
                uint8_t * blk = w + n*NB01 + 34*b;
                const ggml_fp16_t d = ggml_fp32_to_fp16(0.001f + 0.02f*(Q8I_RND() % 1000)/1000.0f);
                memcpy(blk, &d, 2);
                for (int i = 0; i < 32; ++i) {
                    blk[2 + i] = (uint8_t) (int8_t) ((int) (Q8I_RND() % 255) - 127);
                }
            }
        }
    }
    float * x = (float *) bx.contents;
    for (int i = 0; i < M*K; ++i) {
        x[i] = 2.0f*(Q8I_RND() % 100000)/100000.0f - 1.0f;
    }
#undef Q8I_RND
    // a zero token (h = 0, so amax == 0 in every block), a large token (silu saturates) and a zero block
    memset(x + 7*K, 0, K*sizeof(float));
    for (int i = 0; i < K; ++i) {
        x[11*K + i] *= 400.0f;
    }
    for (int i = 0; i < 32; ++i) {
        x[3*K + 32 + i] = 0.0f;
    }
    memset(bq0.contents, 0x5a, NBQ);
    memset(bd0.contents, 0x5a, NBD);
    memset(bq1.contents, 0xa5, NBQ);
    memset(bd1.contents, 0xa5, NBD);

    const ggml_metal_kargs_mul_mm_q8i args = {
        /*.ne00 =*/ K,
        /*.ne01 =*/ N,
        /*.ne11 =*/ M,
        /*.ne0  =*/ N,
        /*.nb01 =*/ NB01,
        /*.nb11 =*/ K*sizeof(float),
    };
    // the quantizer reads only ne00, ne11 and nb11
    const ggml_metal_kargs_mul_mm_q8i hargs = {
        /*.ne00 =*/ N,
        /*.ne01 =*/ 0,
        /*.ne11 =*/ M,
        /*.ne0  =*/ 0,
        /*.nb01 =*/ 0,
        /*.nb11 =*/ N*sizeof(float),
    };
    const ggml_metal_kargs_glu gargs = {
        /*.ne00 =*/ N,
        /*.nb01 =*/ N*sizeof(float),
        /*.ne10 =*/ N,
        /*.nb11 =*/ N*sizeof(float),
        /*.ne0  =*/ N,
        /*.nb1  =*/ N*sizeof(float),
        /*.i00  =*/ 0,
        /*.i10  =*/ 0,
        /*.alpha=*/ 0.0f,
        /*.limit=*/ 0.0f,
    };

    bool ok = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [dev->mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pq.pipeline->obj];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bx  offset:0 atIndex:1];
        [enc setBuffer:bxq offset:0 atIndex:2];
        [enc setBuffer:bxd offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((MP*KB + 255)/256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // unfused: gate, up, swiglu, quantize
        for (int t = 0; t < 2; ++t) {
            [enc setComputePipelineState:pm.pipeline->obj];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:(t == 0 ? bwg : bwu) offset:0 atIndex:1];
            [enc setBuffer:bxq offset:0 atIndex:2];
            [enc setBuffer:bxd offset:0 atIndex:3];
            [enc setBuffer:(t == 0 ? bg : bu) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:pm.smem atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((M + pm.nr1 - 1)/pm.nr1, N/pm.nr0, 1) threadsPerThreadgroup:MTLSizeMake(32, pm.nsg, 1)];
        }

        [enc setComputePipelineState:ps.pipeline->obj];
        [enc setBytes:&gargs length:sizeof(gargs) atIndex:0];
        [enc setBuffer:bg offset:0 atIndex:1];
        [enc setBuffer:bu offset:0 atIndex:2];
        [enc setBuffer:bh offset:0 atIndex:3];
        // kernel_swiglu takes the row from the y coordinate of the grid
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN((int) ps.pipeline->obj.maxTotalThreadsPerThreadgroup, N/2), 1, 1)];

        [enc setComputePipelineState:pq.pipeline->obj];
        [enc setBytes:&hargs length:sizeof(hargs) atIndex:0];
        [enc setBuffer:bh  offset:0 atIndex:1];
        [enc setBuffer:bq0 offset:0 atIndex:2];
        [enc setBuffer:bd0 offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((MP*(N/32) + 255)/256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // fused
        [enc setComputePipelineState:pf.pipeline->obj];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bwg offset:0 atIndex:1];
        [enc setBuffer:bxq offset:0 atIndex:2];
        [enc setBuffer:bxd offset:0 atIndex:3];
        [enc setBuffer:bq1 offset:0 atIndex:4];
        [enc setBuffer:bwu offset:0 atIndex:5];
        [enc setBuffer:bd1 offset:0 atIndex:6];
        [enc setThreadgroupMemoryLength:pf.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((M + pf.nr1 - 1)/pf.nr1, N/pf.nr0, 1) threadsPerThreadgroup:MTLSizeMake(32, pf.nsg, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        ok = cmd.status == MTLCommandBufferStatusCompleted;
    }

    int n_bad = -1;
    if (ok) {
        const uint8_t * q0 = (const uint8_t *) bq0.contents;
        const uint8_t * q1 = (const uint8_t *) bq1.contents;
        const uint8_t * d0 = (const uint8_t *) bd0.contents;
        const uint8_t * d1 = (const uint8_t *) bd1.contents;
        n_bad = 0;
        for (int i = 0; i < NBQ; ++i) {
            n_bad += q0[i] != q1[i];
        }
        for (int i = 0; i < NBD; i += 4) {
            n_bad += memcmp(d0 + i, d1 + i, 4) != 0;
        }
        ok = n_bad == 0;
    }

    GGML_LOG_INFO("%s: fused FFN: %d of %d int8 values and scales differ from the unfused sequence\n", __func__,
            n_bad, NBQ + NBD/4);

    [bwg release];
    [bwu release];
    [bx  release];
    [bxq release];
    [bxd release];
    [bg  release];
    [bu  release];
    [bh  release];
    [bq0 release];
    [bd0 release];
    [bq1 release];
    [bd1 release];

    return ok;
}

static void ggml_metal_device_init_q8i(ggml_metal_device_t dev) {
    dev->props.has_q8i = false;
    dev->props.q8i_fm  = false;
    dev->props.q8i_glu = false;

    const int64_t t_start = ggml_time_us();

    ggml_metal_library_t lib = ggml_metal_library_init_q8i(dev);
    if (!lib) {
        GGML_LOG_WARN("%s: int8 Q8_0 GEMM unavailable (compile) - using the existing kernels\n", __func__);
        return;
    }

    bool api_ok = false;
    bool fm_ok  = false;
    if (!ggml_metal_q8i_check_map(dev, lib, &api_ok, &fm_ok)) {
        GGML_LOG_WARN("%s: int8 Q8_0 GEMM unavailable (map probe) - using the existing kernels\n", __func__);
        ggml_metal_library_free(lib);
        return;
    }

    const char * env_map = getenv("GGML_METAL_Q8_0_INT8_MAP");
    if (env_map && strcmp(env_map, "api") == 0) {
        fm_ok = false;
    }

    bool ok = false;
    if (fm_ok) {
        ok = ggml_metal_q8i_self_test(dev, lib, true);
        dev->props.q8i_fm = ok;
    }
    if (!ok && api_ok) {
        ok = ggml_metal_q8i_self_test(dev, lib, false);
    }

    if (!ok) {
        GGML_LOG_WARN("%s: int8 Q8_0 GEMM failed its self-test (map: API %s, fixed %s) - using the existing kernels\n", __func__,
                api_ok ? "ok" : "bad", fm_ok ? "ok" : "bad");
        ggml_metal_library_free(lib);
        return;
    }

    dev->library_q8i   = lib;
    dev->props.has_q8i = true;

    // a failure here disables only the fusion: the plain int8 GEMM runs gate, up and ffn_down
    if (dev->props.q8i_fm && ggml_metal_q8i_glu_enabled()) {
        dev->props.q8i_glu = ggml_metal_q8i_self_test_glu(dev, lib);
        if (!dev->props.q8i_glu) {
            GGML_LOG_WARN("%s: fused int8 FFN failed its self-test - gate/up/swiglu/down run unfused\n", __func__);
        }
    }

    GGML_LOG_INFO("%s: int8 Q8_0 GEMM enabled (%s element map, fused FFN %s, self-test in %.3f sec)\n", __func__,
            dev->props.q8i_fm ? "fixed" : "API", dev->props.q8i_glu ? "on" : "off", (ggml_time_us() - t_start)/1e6);
}

//
// Q4_K/Q6_K/Q8_0 f16 tensor-op GEMM (GGML_METAL_Q4K_TENSOR, GGML_METAL_Q8_0_TENSOR): compiled on request, each
// weight type enabled only when it reproduces kernel_mul_mm bit for bit on this device
//

// Run kernel_mul_mm (the main library's tensor path) and the new GEMM on one small problem per type and compare
// every output bitwise. The problem has three 64-row weight tiles, three 128-token tiles (the last a tail), two
// super-blocks (16 Q8_0 blocks) and a subnormal (super-)block scale (Q4_K's d/16 loses bits in half; Q8_0's d*q
// rounds to a subnormal or normal half). Q8_0 also gets a row of blocks whose d*q overflow half (master's Inf).
// Every token tile mixes rows of very different scales (x1, x1e3, x1e-6, x1e-20, all zero, one 700 among values
// below 1, x2^30), so a per-token scale applied to the wrong token changes outputs. Tile 0 also holds the rows the
// conversion must refuse (f16-overflowing next to f16-subnormal values, |x| ~ 2^114, 2^70 next to 2^-100, |x| in
// [2^40, 2^41)) and takes the f32 fallback; tiles 1 and 2 take the scaled half path, tile 1 with a row just below
// the 2^40 bound. The fallback flags must be set on exactly the refused rows. Unless GGML_METAL_Q4KT_EXACT=1, the
// f16-overflowing/subnormal row 7 is not refused (it still runs f32 with its tile), and tile 1 gets a copy of it,
// row 133, which runs the half operand: its finite outputs must stay within 2^-20 of the row's largest finite
// |output| of kernel_mul_mm, every other output bitwise equal.
// The 32- and 64-token tiles (ops of 17..64 tokens) then run the same problem from the exact conversion and must
// match bitwise everywhere, the 64-token one with a 48-row last weight tile.
static bool ggml_metal_q4kt_self_test(ggml_metal_device_t dev, ggml_metal_library_t lib, enum ggml_type type) {
    enum { M = 328, N = 192, K = 512 };
    const int bs   = type == GGML_TYPE_Q4_K ? 144 : type == GGML_TYPE_Q6_K ? 210 : 34;
    const int qk   = type == GGML_TYPE_Q8_0 ? 32 : 256;
    const int doff = type == GGML_TYPE_Q6_K ? 208 : 0;   // offset of d in a block
    const int nb01 = bs*(K/qk);

    struct ggml_tensor t0 = { 0 };
    struct ggml_tensor t1 = { 0 };
    struct ggml_tensor td = { 0 };
    t0.type = type;           t0.ne[0] = K; t0.ne[1] = N; t0.ne[2] = 1; t0.ne[3] = 1;
    t1.type = GGML_TYPE_F32;  t1.ne[0] = K; t1.ne[1] = M; t1.ne[2] = 1; t1.ne[3] = 1;
    td.type = GGML_TYPE_F32;  td.ne[0] = N; td.ne[1] = M; td.ne[2] = 1; td.ne[3] = 1;
    td.op = GGML_OP_MUL_MAT; td.src[0] = &t0; td.src[1] = &t1;

    struct ggml_metal_pipeline_with_params pr = ggml_metal_library_get_pipeline_mul_mm(dev->library, &td);
    struct ggml_metal_pipeline_with_params pc = ggml_metal_library_get_pipeline_cvt_q4kt(lib, false);
    struct ggml_metal_pipeline_with_params pm = ggml_metal_library_get_pipeline_mul_mm_q4kt(lib, type, 128);
    // the tiles of ops under 64 tokens (32 tokens) and of 33..64 tokens (64 tokens), which run the exact conversion
    struct ggml_metal_pipeline_with_params pce  = ggml_metal_library_get_pipeline_cvt_q4kt(lib, true);
    struct ggml_metal_pipeline_with_params pm32 = ggml_metal_library_get_pipeline_mul_mm_q4kt(lib, type, 32);
    struct ggml_metal_pipeline_with_params pm64 = ggml_metal_library_get_pipeline_mul_mm_q4kt(lib, type, 64);
    if (!pr.pipeline || !pc.pipeline || !pm.pipeline || !pce.pipeline || !pm32.pipeline || !pm64.pipeline) {
        return false;
    }
    if ((int) pm.pipeline->obj.maxTotalThreadsPerThreadgroup < 32*pm.nsg || (size_t) pm.smem > dev->props.max_theadgroup_memory_size ||
        (int) pc.pipeline->obj.maxTotalThreadsPerThreadgroup < 32*pc.nsg || (size_t) pc.smem > dev->props.max_theadgroup_memory_size) {
        GGML_LOG_WARN("%s: pipeline limits too small (max threads: GEMM %d, need %d; conversion %d, need %d)\n", __func__,
                (int) pm.pipeline->obj.maxTotalThreadsPerThreadgroup, 32*pm.nsg,
                (int) pc.pipeline->obj.maxTotalThreadsPerThreadgroup, 32*pc.nsg);
        return false;
    }

    id<MTLBuffer> bw  = [dev->mtl_device newBufferWithLength:N*nb01            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bx  = [dev->mtl_device newBufferWithLength:M*K*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxh = [dev->mtl_device newBufferWithLength:M*K*2             options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxs = [dev->mtl_device newBufferWithLength:M*sizeof(float)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxf = [dev->mtl_device newBufferWithLength:M*sizeof(int32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> byr = [dev->mtl_device newBufferWithLength:M*N*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> byc = [dev->mtl_device newBufferWithLength:M*N*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxe = [dev->mtl_device newBufferWithLength:M*K*2             options:MTLResourceStorageModeShared];
    id<MTLBuffer> bes = [dev->mtl_device newBufferWithLength:M*sizeof(float)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bef = [dev->mtl_device newBufferWithLength:M*sizeof(int32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> by32 = [dev->mtl_device newBufferWithLength:M*N*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> by64 = [dev->mtl_device newBufferWithLength:M*N*sizeof(float) options:MTLResourceStorageModeShared];
    memset(by64.contents, 0, M*N*sizeof(float));

    uint8_t * w = (uint8_t *) bw.contents;
    float   * x = (float   *) bx.contents;

    uint32_t rng = 0x2545F491u;
#define Q4KT_RND() (rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5, rng)
    for (int i = 0; i < N*nb01; ++i) {
        w[i] = (uint8_t) Q4KT_RND();
    }
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < K/qk; ++b) {
            uint8_t * blk = w + n*nb01 + b*bs;
            const ggml_fp16_t d  = ggml_fp32_to_fp16(1e-5f + 2e-3f*(Q4KT_RND() % 1000)/1000.0f);
            const ggml_fp16_t dm = ggml_fp32_to_fp16(1e-5f + 2e-3f*(Q4KT_RND() % 1000)/1000.0f);
            memcpy(blk + doff, &d, 2);
            if (type == GGML_TYPE_Q4_K) {
                memcpy(blk + 2, &dm, 2);
            }
        }
    }
    {
        const ggml_fp16_t sub = 0x0013; // subnormal (super-)block scale
        memcpy(w + 5*nb01 + doff, &sub, 2);
    }
    if (type == GGML_TYPE_Q8_0) {
        // row 70: d = 2^-14 * 1.x, q*d spans normal and subnormal halves; row 131: d = 1024, |q*d| up to 2^17
        // (Inf in half, as in dequantize_q8_0); every block of both rows
        for (int b = 0; b < K/qk; ++b) {
            const ggml_fp16_t dlo = 0x0400 | (ggml_fp16_t) (Q4KT_RND() & 0x3FF);
            const ggml_fp16_t dhi = ggml_fp32_to_fp16(1024.0f);
            memcpy(w +  70*nb01 + b*bs, &dlo, 2);
            memcpy(w + 131*nb01 + b*bs, &dhi, 2);
        }
        // weight column 0 is zero, so token 30's 2^70 drops out and its 2^-100 values decide its outputs: the
        // scaled half operand would flush them to zero, only the f32 fallback keeps them
        for (int n = 0; n < N; ++n) {
            w[n*nb01 + 2] = 0;
        }
    }
    for (int i = 0; i < M*K; ++i) {
        x[i] = 2.0f*(Q4KT_RND() % 100000)/100000.0f - 1.0f;
    }
    // (1 + u)*2^e with a random sign
#define Q4KT_RND_POW2(e) (Q4KT_RND(), ldexpf(((rng >> 7) & 1 ? -1.0f : 1.0f)*(1.0f + (rng % 1000)/1000.0f), (e)))
    static const float row_scale[] = { 1.0f, 1e3f, 1e-6f, 1e-20f, 0.0f, 1.0f, 1073741824.0f };
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < K; ++i) {
            x[m*K + i] *= row_scale[m % 7];
        }
        if (m % 7 == 5) {
            x[m*K + (13*m) % K] = 700.0f;
        }
    }
    const float special[] = { 60000.0f, -65504.0f, 65519.0f, 70000.0f, -65520.0f, 1e-6f, -3e-7f, 1e-9f, -0.0f, 0.0f, 6.1e-5f, 1.0f/3.0f, 1e-40f };
    const bool exact = ggml_metal_q4kt_exact() != 0;
    const int  m_soft = exact ? -1 : 133;
    for (int i = 0; i < (int) (sizeof(special)/sizeof(special[0])); ++i) {
        x[7*K + 33*i] = special[i];
    }
    if (m_soft >= 0) {
        memcpy(x + m_soft*K, x + 7*K, K*sizeof(float));
    }
    for (int i = 0; i < K; ++i) {
        x[ 20*K + i] = Q4KT_RND_POW2(114);
        x[ 30*K + i] = i == 0 ? ldexpf(1.0f, 70) : Q4KT_RND_POW2(-100);
        x[ 40*K + i] = Q4KT_RND_POW2(40);
        x[150*K + i] = Q4KT_RND_POW2(39);
    }
#undef Q4KT_RND_POW2
#undef Q4KT_RND

    const ggml_metal_kargs_mul_mm ar = {
        /*.ne00 =*/ K,
        /*.ne02 =*/ 1,
        /*.nb01 =*/ (uint64_t) nb01,
        /*.nb02 =*/ (uint64_t) nb01*N,
        /*.nb03 =*/ (uint64_t) nb01*N,
        /*.ne12 =*/ 1,
        /*.nb10 =*/ sizeof(float),
        /*.nb11 =*/ K*sizeof(float),
        /*.nb12 =*/ (uint64_t) M*K*sizeof(float),
        /*.nb13 =*/ (uint64_t) M*K*sizeof(float),
        /*.ne0  =*/ N,
        /*.ne1  =*/ M,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };
    const ggml_metal_kargs_mul_mm_q8i ac = {
        /*.ne00 =*/ K,
        /*.ne01 =*/ N,
        /*.ne11 =*/ M,
        /*.ne0  =*/ N,
        /*.nb01 =*/ (uint64_t) nb01,
        /*.nb11 =*/ K*sizeof(float),
    };
    // the 64-token tile also gets weight rows that are not a multiple of 64 (N_PART % 64 == 48, as the 48-row
    // projections under 64 tokens): its last weight tile must store 48 rows and leave the rest of dst alone
    enum { N_PART = N - 16 };
    ggml_metal_kargs_mul_mm_q8i ap = ac;
    ap.ne01 = N_PART;

    bool ok = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [dev->mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pr.pipeline->obj];
        [enc setBytes:&ar length:sizeof(ar) atIndex:0];
        [enc setBuffer:bw  offset:0 atIndex:1];
        [enc setBuffer:bx  offset:0 atIndex:2];
        [enc setBuffer:byr offset:0 atIndex:3];
        [enc setThreadgroupMemoryLength:pr.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((M + pr.nr1 - 1)/pr.nr1, (N + pr.nr0 - 1)/pr.nr0, 1) threadsPerThreadgroup:MTLSizeMake(32, pr.nsg, 1)];

        [enc setComputePipelineState:pc.pipeline->obj];
        [enc setBytes:&ac length:sizeof(ac) atIndex:0];
        [enc setBuffer:bx  offset:0 atIndex:1];
        [enc setBuffer:bxh offset:0 atIndex:2];
        [enc setBuffer:bxs offset:0 atIndex:3];
        [enc setBuffer:bxf offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:pc.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32*pc.nsg, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:pm.pipeline->obj];
        [enc setBytes:&ac length:sizeof(ac) atIndex:0];
        [enc setBuffer:bw  offset:0 atIndex:1];
        [enc setBuffer:bx  offset:0 atIndex:2];
        [enc setBuffer:bxh offset:0 atIndex:3];
        [enc setBuffer:bxs offset:0 atIndex:4];
        [enc setBuffer:bxf offset:0 atIndex:5];
        [enc setBuffer:byc offset:0 atIndex:6];
        [enc setThreadgroupMemoryLength:pm.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((M + pm.nr1 - 1)/pm.nr1, (N + pm.nr0 - 1)/pm.nr0, 1) threadsPerThreadgroup:MTLSizeMake(32, pm.nsg, 1)];

        [enc setComputePipelineState:pce.pipeline->obj];
        [enc setBytes:&ac length:sizeof(ac) atIndex:0];
        [enc setBuffer:bx  offset:0 atIndex:1];
        [enc setBuffer:bxe offset:0 atIndex:2];
        [enc setBuffer:bes offset:0 atIndex:3];
        [enc setBuffer:bef offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:pce.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32*pce.nsg, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        for (int v = 0; v < 2; ++v) {
            const struct ggml_metal_pipeline_with_params pv = v == 0 ? pm32 : pm64;
            const int nv = v == 0 ? N : N_PART;
            [enc setComputePipelineState:pv.pipeline->obj];
            [enc setBytes:(v == 0 ? &ac : &ap) length:sizeof(ac) atIndex:0];
            [enc setBuffer:bw  offset:0 atIndex:1];
            [enc setBuffer:bx  offset:0 atIndex:2];
            [enc setBuffer:bxe offset:0 atIndex:3];
            [enc setBuffer:bes offset:0 atIndex:4];
            [enc setBuffer:bef offset:0 atIndex:5];
            [enc setBuffer:(v == 0 ? by32 : by64) offset:0 atIndex:6];
            [enc setThreadgroupMemoryLength:pv.smem atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((M + pv.nr1 - 1)/pv.nr1, (nv + pv.nr0 - 1)/pv.nr0, 1) threadsPerThreadgroup:MTLSizeMake(32, pv.nsg, 1)];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        ok = cmd.status == MTLCommandBufferStatusCompleted;
    }

    int n_bad      = 0;
    int n_flag_bad = 0;
    if (ok) {
        // the problem must exercise both paths: the refused rows (all in tile 0) take the f32 fallback, every other
        // row fits the scaled half operand
        const int32_t * xf = (const int32_t *) bxf.contents;
        for (int m = 0; m < M; ++m) {
            const bool refused = (exact && m == 7) || m == 20 || m == 30 || m == 40;
            if ((xf[m] != 0) != refused) {
                if (n_flag_bad < 4) {
                    GGML_LOG_WARN("%s: %s: token %d: fallback flag %d, expected %d\n", __func__, ggml_type_name(type), m, xf[m], refused);
                }
                n_flag_bad++;
            }
        }

        const float * yr = (const float *) byr.contents;
        const float * yc = (const float *) byc.contents;
        float soft_max = 0.0f;
        for (int j = 0; m_soft >= 0 && j < N; ++j) {
            if (isfinite(yr[m_soft*N + j])) {
                soft_max = fmaxf(soft_max, fabsf(yr[m_soft*N + j]));
            }
        }
        for (int i = 0; i < M*N; ++i) {
            // Q8_0's weight row 131 is Inf in half: both paths give non-finite outputs there
            const bool soft_ok = i/N == m_soft && (isfinite(yr[i]) ? isfinite(yc[i]) && fabsf(yc[i] - yr[i]) <= ldexpf(soft_max, -20) : !isfinite(yc[i]));
            if (memcmp(&yr[i], &yc[i], sizeof(float)) != 0 && !soft_ok) {
                if (n_bad < 4) {
                    GGML_LOG_WARN("%s: %s: token %d row %d: kernel_mul_mm %.9g, tensor GEMM %.9g\n", __func__,
                            ggml_type_name(type), i/N, i%N, (double) yr[i], (double) yc[i]);
                }
                n_bad++;
            }
        }
        // the 32- and 64-token tiles with the exact conversion: every output bitwise equal, and nothing stored past
        // the 64-token run's N_PART weight rows
        const float * y32 = (const float *) by32.contents;
        const float * y64 = (const float *) by64.contents;
        int n_bad_tile = 0;
        for (int i = 0; i < M*N; ++i) {
            const bool bad32 = memcmp(&yr[i], &y32[i], sizeof(float)) != 0;
            const bool bad64 = i%N < N_PART ? memcmp(&yr[i], &y64[i], sizeof(float)) != 0 : memcmp(&y64[i], &(uint32_t){ 0 }, sizeof(float)) != 0;
            if (bad32 || bad64) {
                if (n_bad_tile < 4) {
                    GGML_LOG_WARN("%s: %s: token %d row %d: kernel_mul_mm %.9g, 32-token tile %.9g, 64-token tile %.9g\n", __func__,
                            ggml_type_name(type), i/N, i%N, (double) yr[i], (double) y32[i], (double) y64[i]);
                }
                n_bad_tile++;
            }
        }
        GGML_LOG_INFO("%s: %s: %d/%d outputs bitwise equal to kernel_mul_mm, %d/%d fallback flags as expected, %d mismatches on the 32- and 64-token tiles\n", __func__,
                ggml_type_name(type), M*N - n_bad, M*N, M - n_flag_bad, M, n_bad_tile);
        ok = n_bad == 0 && n_flag_bad == 0 && n_bad_tile == 0;
    } else {
        GGML_LOG_WARN("%s: %s: command buffer failed\n", __func__, ggml_type_name(type));
    }

    [bw release];
    [bx release];
    [bxh release];
    [bxs release];
    [bxf release];
    [byr release];
    [byc release];
    [bxe release];
    [bes release];
    [bef release];
    [by32 release];
    [by64 release];

    return ok;
}

// Q4_K/Q6_K (GGML_METAL_Q4K_TENSOR) and Q8_0 (GGML_METAL_Q8_0_TENSOR) are on unless set to 0, each after its own self-test;
// the two share the library
static void ggml_metal_device_init_q4kt(ggml_metal_device_t dev) {
    dev->props.has_q4kt = false;
    dev->props.has_q8t  = false;

    const int64_t t_start = ggml_time_us();

    ggml_metal_library_t lib = ggml_metal_library_init_lazy(dev, "mul_mm_q4kt", GGML_METAL_LAZY_EMBED(mul_mm_q4kt));
    if (!lib) {
        GGML_LOG_WARN("%s: Q4_K/Q6_K/Q8_0 tensor GEMM unavailable (compile) - using kernel_mul_mm\n", __func__);
        return;
    }

    if (ggml_metal_q4kt_mode() != 0) {
        if (ggml_metal_q4kt_self_test(dev, lib, GGML_TYPE_Q4_K) && ggml_metal_q4kt_self_test(dev, lib, GGML_TYPE_Q6_K)) {
            dev->props.has_q4kt = true;
            GGML_LOG_INFO("%s: Q4_K/Q6_K tensor GEMM enabled (self-test in %.3f sec)\n", __func__, (ggml_time_us() - t_start)/1e6);
        } else {
            GGML_LOG_WARN("%s: Q4_K/Q6_K tensor GEMM failed its self-test - using kernel_mul_mm\n", __func__);
        }
    }

    if (ggml_metal_q8t_mode() != 0) {
        if (ggml_metal_q4kt_self_test(dev, lib, GGML_TYPE_Q8_0)) {
            dev->props.has_q8t = true;
            GGML_LOG_INFO("%s: Q8_0 tensor GEMM enabled (self-test in %.3f sec)\n", __func__, (ggml_time_us() - t_start)/1e6);
        } else {
            GGML_LOG_WARN("%s: Q8_0 tensor GEMM failed its self-test - using kernel_mul_mm\n", __func__);
        }
    }

    if (!dev->props.has_q4kt && !dev->props.has_q8t) {
        ggml_metal_library_free(lib);
        return;
    }

    dev->library_q4kt = lib;
}

static bool ggml_metal_has_tensor(id<MTLDevice> device) {
    if (![device supportsFamily:MTLGPUFamilyMetal4_GGML]) {
        return false;
    }

    if (getenv("GGML_METAL_TENSOR_DISABLE") != NULL) {
        return false;
    }

    if (getenv("GGML_METAL_TENSOR_ENABLE") != NULL) {
        return true;
    }

    // enable the tensor API by default for M5+ and A19+
    // disable it for older chips because with the current implementation it is not useful
    // - M2 Ultra:   ~5% slower
    // - M4, M4 Max: no significant difference
    //
    // TODO: try to update the tensor API kernels to at least match the simdgroup performance
    if ([device supportsFamily:MTLGPUFamilyApple10_GGML]) {
        return true;
    }

    GGML_LOG_INFO("%s: tensor API disabled for pre-M5 and pre-A19 devices\n", __func__);
    return false;
}

ggml_metal_device_t ggml_metal_device_init(int device, int n_devices) {
    ggml_metal_device_t dev = calloc(1, sizeof(struct ggml_metal_device));

    assert(dev != NULL);

    @autoreleasepool {
        if (dev->mtl_device == nil) {
            dev->mtl_device = MTLCreateSystemDefaultDevice();

            if (dev->mtl_device) {
                dev->mtl_queue = [dev->mtl_device newCommandQueue];
                if (dev->mtl_queue == nil) {
                    GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
                }

                dev->addr_virt = 0x000000400ULL;

                dev->props.device = device;

                // the Metal backend uses the system default device as the single physical device;
                // additional (virtual) devices are emulated on top of it via GGML_METAL_DEVICES
                dev->props.device_phys = 0;
                dev->props.device_virt = device;

                dev->props.has_simdgroup_reduction  = [dev->mtl_device supportsFamily:MTLGPUFamilyApple7];
                dev->props.has_simdgroup_reduction |= [dev->mtl_device supportsFamily:MTLGPUFamilyMetal3_GGML];

                dev->props.has_simdgroup_mm = [dev->mtl_device supportsFamily:MTLGPUFamilyApple7];
                dev->props.has_unified_memory = dev->mtl_device.hasUnifiedMemory;

                dev->props.has_bfloat  = [dev->mtl_device supportsFamily:MTLGPUFamilyMetal3_GGML];
                dev->props.has_bfloat |= [dev->mtl_device supportsFamily:MTLGPUFamilyApple6];
                if (getenv("GGML_METAL_BF16_DISABLE") != NULL) {
                    dev->props.has_bfloat = false;
                }

                dev->props.has_tensor = ggml_metal_has_tensor(dev->mtl_device);

                // double-check that the tensor API compiles
                if (dev->props.has_tensor) {
                    const char * src_tensor_f16 = "\n"
                        "#include <metal_stdlib> \n"
                        "#include <metal_tensor> \n"
                        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> \n"
                        " \n"
                        "using namespace metal; \n"
                        "using namespace mpp::tensor_ops; \n"
                        " \n"
                        "kernel void dummy_kernel( \n"
                        "    tensor<device  half, dextents<int32_t, 2>> A [[buffer(0)]], \n"
                        "    tensor<device  half, dextents<int32_t, 2>> B [[buffer(1)]], \n"
                        "    device float * C [[buffer(2)]], \n"
                        "    uint2 tgid [[threadgroup_position_in_grid]]) \n"
                        "{ \n"
                        "    auto tA = A.slice(0, (int)tgid.y); \n"
                        "    auto tB = B.slice((int)tgid.x, 0); \n"
                        " \n"
                        "    matmul2d< \n"
                        "        matmul2d_descriptor(16, 16, dynamic_extent), \n"
                        "        execution_simdgroups<4>> mm; \n"
                        " \n"
                        "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \n"
                        " \n"
                        "    auto sA = tA.slice(0, 0); \n"
                        "    auto sB = tB.slice(0, 0); \n"
                        "    mm.run(sB, sA, cT); \n"
                        " \n"
                        "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16)); \n"
                        " \n"
                        "    cT.store(tC); \n"
                        "}";

                    GGML_LOG_INFO("%s: testing tensor API for f16 support\n", __func__);
                    ggml_metal_library_t lib = ggml_metal_library_init_from_source(dev, src_tensor_f16, false);
                    if (lib == NULL) {
                        GGML_LOG_WARN("%s: - the tensor API is not supported in this environment - disabling\n", __func__);
                        dev->props.has_tensor = false;
                    } else {
                        struct ggml_metal_pipeline_with_params ppl = ggml_metal_library_compile_pipeline(lib, "dummy_kernel", "dummy_kernel", nil);
                        if (!ppl.pipeline) {
                            GGML_LOG_WARN("%s: - the tensor API is not supported in this environment - disabling\n", __func__);
                            dev->props.has_tensor = false;
                        }

                        ggml_metal_library_free(lib);
                    }
                }

                // try to compile a dummy kernel to determine if the tensor API is supported for bfloat
                if (dev->props.has_tensor && dev->props.has_bfloat) {
                    const char * src_tensor_bf16 = "\n"
                        "#include <metal_stdlib> \n"
                        "#include <metal_tensor> \n"
                        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> \n"
                        " \n"
                        "using namespace metal; \n"
                        "using namespace mpp::tensor_ops; \n"
                        " \n"
                        "kernel void dummy_kernel( \n"
                        "    tensor<device bfloat, dextents<int32_t, 2>> A [[buffer(0)]], \n"
                        "    tensor<device bfloat, dextents<int32_t, 2>> B [[buffer(1)]], \n"
                        "    device float * C [[buffer(2)]], \n"
                        "    uint2 tgid [[threadgroup_position_in_grid]]) \n"
                        "{ \n"
                        "    auto tA = A.slice(0, (int)tgid.y); \n"
                        "    auto tB = B.slice((int)tgid.x, 0); \n"
                        " \n"
                        "    matmul2d< \n"
                        "        matmul2d_descriptor(16, 16, dynamic_extent), \n"
                        "        execution_simdgroups<4>> mm; \n"
                        " \n"
                        "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \n"
                        " \n"
                        "    auto sA = tA.slice(0, 0); \n"
                        "    auto sB = tB.slice(0, 0); \n"
                        "    mm.run(sB, sA, cT); \n"
                        " \n"
                        "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16)); \n"
                        " \n"
                        "    cT.store(tC); \n"
                        "}";

                    GGML_LOG_INFO("%s: testing tensor API for bfloat support\n", __func__);
                    ggml_metal_library_t lib = ggml_metal_library_init_from_source(dev, src_tensor_bf16, false);
                    if (lib == NULL) {
                        GGML_LOG_WARN("%s: - the tensor API does not support bfloat - disabling bfloat support\n", __func__);
                        dev->props.has_bfloat = false;
                    } else {
                        struct ggml_metal_pipeline_with_params ppl = ggml_metal_library_compile_pipeline(lib, "dummy_kernel", "dummy_kernel", nil);
                        if (!ppl.pipeline) {
                            GGML_LOG_WARN("%s: - the tensor API does not support bfloat - disabling bfloat support\n", __func__);
                            dev->props.has_bfloat = false;
                        }

                        ggml_metal_library_free(lib);
                    }
                }

                dev->props.use_residency_sets = true;
#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
                dev->props.use_residency_sets = getenv("GGML_METAL_NO_RESIDENCY") == nil;
#endif

                dev->props.use_shared_buffers = dev->props.has_unified_memory;
#if TARGET_OS_OSX && TARGET_CPU_X86_64
                // In case of eGPU, shared memory may be preferable.
                dev->props.use_shared_buffers |= [dev->mtl_device location] == MTLDeviceLocationExternal;
#endif
                if (getenv("GGML_METAL_SHARED_BUFFERS_DISABLE") != NULL) {
                    dev->props.use_shared_buffers = false;
                }
                if (getenv("GGML_METAL_SHARED_BUFFERS_ENABLE") != NULL) {
                    dev->props.use_shared_buffers = true;
                }

                dev->props.device_id = ggml_metal_device_id_parse([[dev->mtl_device name] UTF8String]);

                dev->props.op_offload_min_batch_size  = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

                dev->props.max_buffer_size            = dev->mtl_device.maxBufferLength;
                dev->props.max_theadgroup_memory_size = dev->mtl_device.maxThreadgroupMemoryLength;
                if (@available(macOS 10.12, iOS 16.0, *)) {
                    dev->props.max_working_set_size   = dev->mtl_device.recommendedMaxWorkingSetSize;
                } else {
                    dev->props.max_working_set_size   = dev->mtl_device.maxBufferLength;
                }

                {
                    const char * val = getenv("GGML_METAL_FUSION_DEBUG");
                    dev->finfo = ggml_metal_fusion_info_init(
                            getenv("GGML_METAL_FUSION_DISABLE") == nil,
                            val ? atoi(val) : 0);
                }

                snprintf(dev->props.name, sizeof(dev->props.name), "%s%d", "MTL", device);
                const char * gpu_name = [[dev->mtl_device name] UTF8String];
                if (n_devices > 1) {
                    snprintf(dev->props.desc, sizeof(dev->props.desc), "%s (dev p%d/v%d)",
                             gpu_name, dev->props.device_phys, dev->props.device_virt);
                } else {
                    snprintf(dev->props.desc, sizeof(dev->props.desc), "%s", gpu_name);
                }

                dev->library = ggml_metal_library_init(dev);
                if (!dev->library) {
                    GGML_LOG_ERROR("%s: error: failed to create library\n", __func__);
                }

                if (dev->library && dev->props.has_tensor && ggml_metal_q8i_mode() != 0) {
                    ggml_metal_device_init_q8i(dev);
                }

                if (dev->library && dev->props.has_tensor && (ggml_metal_q4kt_mode() != 0 || ggml_metal_q8t_mode() != 0)) {
                    ggml_metal_device_init_q4kt(dev);
                }

                if (dev->props.use_residency_sets) {
                    dev->rsets = ggml_metal_rsets_init(dev);
                } else {
                    dev->rsets = nil;
                }

                // print MTL GPU family:
                GGML_LOG_INFO("%s: GPU name:   %s (%s)\n", __func__, dev->props.name, dev->props.desc);

                // determine max supported GPU family
                // https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
                // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
                {
                    for (int i = MTLGPUFamilyApple1 + 20; i >= MTLGPUFamilyApple1; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            dev->props.gpu_family = i - (int) MTLGPUFamilyApple1 + 1;
                            GGML_LOG_INFO("%s: GPU family: MTLGPUFamilyApple%d  (%d)\n", __func__, dev->props.gpu_family, i);
                            break;
                        }
                    }

#if TARGET_CPU_X86_64
                    for (int i = MTLGPUFamilyCommon1 + 5; i >= MTLGPUFamilyCommon1; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            GGML_LOG_INFO("%s: GPU family: MTLGPUFamilyCommon%d (%d)\n", __func__, i - (int) MTLGPUFamilyCommon1 + 1, i);
                            break;
                        }
                    }
#endif

                    for (int i = MTLGPUFamilyMetal3_GGML + 5; i >= MTLGPUFamilyMetal3_GGML; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            GGML_LOG_INFO("%s: GPU family: MTLGPUFamilyMetal%d  (%d)\n", __func__, i - (int) MTLGPUFamilyMetal3_GGML + 3, i);
                            break;
                        }
                    }
                }

                GGML_LOG_INFO("%s: simdgroup reduction   = %s\n", __func__, dev->props.has_simdgroup_reduction ? "true" : "false");
                GGML_LOG_INFO("%s: simdgroup matrix mul. = %s\n", __func__, dev->props.has_simdgroup_mm        ? "true" : "false");
                GGML_LOG_INFO("%s: has unified memory    = %s\n", __func__, dev->props.has_unified_memory      ? "true" : "false");
                GGML_LOG_INFO("%s: has bfloat            = %s\n", __func__, dev->props.has_bfloat              ? "true" : "false");
                GGML_LOG_INFO("%s: has tensor            = %s\n", __func__, dev->props.has_tensor              ? "true" : "false");
                GGML_LOG_INFO("%s: use residency sets    = %s\n", __func__, dev->props.use_residency_sets      ? "true" : "false");
                GGML_LOG_INFO("%s: use shared buffers    = %s\n", __func__, dev->props.use_shared_buffers      ? "true" : "false");

#if TARGET_OS_OSX || (TARGET_OS_IOS && __clang_major__ >= 15)
                if (@available(macOS 10.12, iOS 16.0, *)) {
                    GGML_LOG_INFO("%s: recommendedMaxWorkingSetSize  = %8.2f MB\n", __func__, dev->props.max_working_set_size / 1e6);
                }
#endif
            }
        }
    }

    return dev;
}

void ggml_metal_device_free(ggml_metal_device_t dev) {
    assert(dev != NULL);

    @autoreleasepool {
        ggml_metal_fusion_info_free(dev->finfo);

        ggml_metal_rsets_free(dev->rsets);

        ggml_metal_library_free(dev->library);
        dev->library = NULL;
        ggml_metal_library_free(dev->library_q8i);
        dev->library_q8i = NULL;

        ggml_metal_library_free(dev->library_q4kt);
        dev->library_q4kt = NULL;

        if (dev->mtl_queue) {
            [dev->mtl_queue release];
            dev->mtl_queue = nil;
        }

        if (dev->mtl_device) {
            [dev->mtl_device release];
            dev->mtl_device = nil;
        }
    }

    free(dev);
}

void * ggml_metal_device_get_obj(ggml_metal_device_t dev) {
    return dev->mtl_device;
}

void * ggml_metal_device_get_queue(ggml_metal_device_t dev) {
    return dev->mtl_queue;
}

ggml_metal_library_t ggml_metal_device_get_library(ggml_metal_device_t dev) {
    return dev->library;
}

ggml_metal_library_t ggml_metal_device_get_library_q8i(ggml_metal_device_t dev) {
    return dev->props.has_q8i ? dev->library_q8i : NULL;
}

ggml_metal_library_t ggml_metal_device_get_library_q4kt(ggml_metal_device_t dev) {
    return dev->props.has_q4kt || dev->props.has_q8t ? dev->library_q4kt : NULL;
}

void ggml_metal_device_rsets_add(ggml_metal_device_t dev, ggml_metal_rset_t rset) {
    if (rset == nil) {
        return;
    }

    GGML_ASSERT(dev->rsets);

    [dev->rsets->lock lock];

    [dev->rsets->data addObject:rset];

    [dev->rsets->lock unlock];
}

void ggml_metal_device_rsets_rm(ggml_metal_device_t dev, ggml_metal_rset_t rset) {
    if (rset == nil) {
        return;
    }

    GGML_ASSERT(dev->rsets);

    [dev->rsets->lock lock];

    [dev->rsets->data removeObject:rset];

    [dev->rsets->lock unlock];
}

void ggml_metal_device_rsets_keep_alive(ggml_metal_device_t dev) {
    if (dev->rsets == NULL) {
        return;
    }

    atomic_store_explicit(&dev->rsets->d_loop, dev->rsets->loops_per_s*dev->rsets->keep_alive_s, memory_order_relaxed);
}

struct ggml_metal_event {
    void * obj; // id<MTLSharedEvent>

    atomic_int value;

    _Atomic(void *) queue_signal; // id<MTLCommandQueue> of the latest signal
};

void ggml_metal_event_encode_signal(ggml_metal_event_t ev, ggml_metal_cmd_buf_t cmd_buf_raw) {
    id<MTLSharedEvent> event = (id<MTLSharedEvent>)ev->obj;

    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;

    [cmd_buf encodeSignalEvent:event value:atomic_fetch_add_explicit(&ev->value, 1, memory_order_relaxed) + 1];

    atomic_store_explicit(&ev->queue_signal, (void *) [cmd_buf commandQueue], memory_order_relaxed);
}

bool ggml_metal_event_signaled_on_queue(ggml_metal_event_t ev, ggml_metal_device_t dev) {
    if (atomic_load_explicit(&ev->value, memory_order_relaxed) == 0) {
        return true;
    }

    return atomic_load_explicit(&ev->queue_signal, memory_order_relaxed) == (void *) dev->mtl_queue;
}

void ggml_metal_event_encode_wait(ggml_metal_event_t ev, ggml_metal_cmd_buf_t cmd_buf_raw) {
    id<MTLSharedEvent> event = (id<MTLSharedEvent>)ev->obj;

    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;

    [cmd_buf encodeWaitForEvent:event value:atomic_load_explicit(&ev->value, memory_order_relaxed)];
}

ggml_metal_event_t ggml_metal_device_event_init(ggml_metal_device_t dev) {
    id<MTLSharedEvent> event = [dev->mtl_device newSharedEvent];

    ggml_metal_event_t ev = calloc(1, sizeof(struct ggml_metal_event));

    ev->obj = (__bridge void *)event;
    ev->value = 0;

    return ev;
}

void ggml_metal_device_event_free(ggml_metal_device_t dev, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLSharedEvent> event = ev->obj;
        [event release];

        free(ev);

        GGML_UNUSED(dev);
    }
}

void ggml_metal_device_event_synchronize(ggml_metal_device_t dev, ggml_metal_event_t ev) {
    id<MTLSharedEvent> event = ev->obj;
    const bool res = [event waitUntilSignaledValue:atomic_load_explicit(&ev->value, memory_order_relaxed) timeoutMS:60000];
    if (!res) {
        GGML_ABORT("%s: failed to wait for event\n", __func__);
    }

    GGML_UNUSED(dev);
}

void ggml_metal_device_get_memory(ggml_metal_device_t dev, size_t * free, size_t * total) {
    if (@available(macOS 10.12, iOS 16.0, *)) {
        *total     = dev->mtl_device.recommendedMaxWorkingSetSize;
        size_t cur = dev->mtl_device.currentAllocatedSize;
        // it's possible to allocate more than `recommendedMaxWorkingSetSize`
        *free      = *total > cur ? *total - cur : 0;
        // the working set only counts this process; other processes compete for the same unified memory
        const uint64_t avail = ggml_apple_memory_available();
        if (avail > 0 && avail < *free) {
            *free = (size_t) avail;
        }
    } else {
        *free = 0;
        *total = 0;
    }
}

static bool ggml_metal_supports_mul_mat_src1_prec(const struct ggml_tensor * op, bool has_bfloat) {
    GGML_ASSERT(op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID);

    const enum ggml_prec prec = ggml_prec_get_src(op, 1);

    if (prec == GGML_PREC_F32) {
        return true;
    }
    if (prec == GGML_PREC_BF16) {
        return has_bfloat && op->src[1]->type == GGML_TYPE_F32;
    }
    return true;
}

static bool ggml_metal_supports_mul_mat_op(
        bool has_simdgroup_reduction,
        const struct ggml_tensor * op,
        bool src0_f16_has_mv,
        bool mm_path) {
    if (!has_simdgroup_reduction ||
        op->src[0]->type == GGML_TYPE_TQ1_0 ||
        op->src[0]->type == GGML_TYPE_PTQ1_0) {
        return false;
    }

    if (op->src[0]->type == GGML_TYPE_F8_E4M3) {
        return true;
    }

    // BF16 src1 kernels: mul_mv for F32 and BF16 src0, mul_mm for BF16 src0
    if (op->src[1]->type == GGML_TYPE_BF16) {
        return op->op == GGML_OP_MUL_MAT && (op->src[0]->type == GGML_TYPE_BF16 || (op->src[0]->type == GGML_TYPE_F32 && !mm_path));
    }

    if (op->src[1]->type != GGML_TYPE_F16) {
        return true;
    }

    if (op->src[0]->type == GGML_TYPE_BF16) {
        return false;
    }

    if (src0_f16_has_mv && op->src[0]->type == GGML_TYPE_F16) {
        return true;
    }

    return mm_path;
}

static bool ggml_metal_supports_cpy_type(enum ggml_type tsrc, enum ggml_type tdst) {
    if (tsrc == GGML_TYPE_F8_E4M3) {
        return tdst == GGML_TYPE_F8_E4M3 ||
            tdst == GGML_TYPE_F32 ||
            tdst == GGML_TYPE_F16 ||
            tdst == GGML_TYPE_BF16;
    }
    if (tdst == GGML_TYPE_F8_E4M3) {
        return tsrc == GGML_TYPE_F32 ||
            tsrc == GGML_TYPE_F16 ||
            tsrc == GGML_TYPE_BF16;
    }
    switch (tsrc) {
        case GGML_TYPE_F32:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q1_0:
                case GGML_TYPE_Q2_0:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_TQ2_0:
                case GGML_TYPE_I32:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_F16:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_BF16:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_BF16:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_NVFP4:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_I32:
            return tdst == GGML_TYPE_F32 || tdst == GGML_TYPE_I32;
        default:
            return false;
    }
}

bool ggml_metal_device_supports_op(ggml_metal_device_t dev, const struct ggml_tensor * op) {
    const bool has_simdgroup_mm        = dev->props.has_simdgroup_mm;
    const bool has_simdgroup_reduction = dev->props.has_simdgroup_reduction;
    const bool has_bfloat              = dev->props.has_bfloat;

    if (!has_bfloat) {
        if (op->type == GGML_TYPE_BF16) {
            return false;
        }

        for (size_t i = 0, n = 3; i < n; ++i) {
            if (op->src[i] != NULL && op->src[i]->type == GGML_TYPE_BF16) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_SCALE:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);
        case GGML_OP_FILL:
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                case GGML_UNARY_OP_XIELU:
                    return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
                default:
                    return false;
            }
        case GGML_OP_SILU_BACK:
            return (op->src[0]->type == GGML_TYPE_F32) &&
                (op->src[1]->type == GGML_TYPE_F32) &&
                (op->type == GGML_TYPE_F32) &&
                ggml_is_contiguous(op->src[0]) &&
                ggml_is_contiguous(op->src[1]) &&
                ggml_is_contiguous(op) &&
                ggml_are_same_shape(op->src[0], op->src[1]);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_is_contiguous_1(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
               default:
                    return false;
            }
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;
        case GGML_OP_CONCAT:
            {
                const enum ggml_type src0_type = op->src[0]->type;
                const enum ggml_type src1_type = op->src[1]->type;
                if (src0_type != src1_type || src0_type != op->type) {
                    return false;
                }
                switch (src0_type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_I8:
                    case GGML_TYPE_I16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_I64:
                        return true;
                    case GGML_TYPE_BF16:
                        return has_bfloat;
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (!ggml_is_contiguous_rows(op->src[0]) || !ggml_is_contiguous_rows(op->src[1])) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F8_E4M3) {
                return op->type == GGML_TYPE_F8_E4M3 &&
                    (op->src[1]->type == GGML_TYPE_F32 ||
                     op->src[1]->type == GGML_TYPE_F16 ||
                     (op->src[1]->type == GGML_TYPE_BF16 && has_bfloat));
            }
            return op->src[0]->type == op->src[1]->type &&
                op->src[0]->type == op->type &&
                (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD_ID:
            return ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_I32;
        case GGML_OP_ACC:
            return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_REPEAT:
        case GGML_OP_CONV_TRANSPOSE_1D:
            return true;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_COL2IM_1D:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                op->type == op->src[0]->type &&
                ggml_is_contiguous(op->src[0]) &&
                ggml_is_contiguous(op);
        case GGML_OP_CONV_3D:
            return ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_SUM:
            return has_simdgroup_reduction && ggml_is_contiguous(op->src[0]);
        case GGML_OP_TRI:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CUMSUM:
        case GGML_OP_MEAN:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_L2_NORM:
            return has_simdgroup_reduction && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32 &&
                ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_COUNT_EQUAL:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_I32 &&
                op->src[1]->type == GGML_TYPE_I32 &&
                op->type == GGML_TYPE_I64;
        case GGML_OP_ARGMAX:
            return has_simdgroup_reduction;
        case GGML_OP_NORM:
            return has_simdgroup_reduction && (ggml_is_contiguous_rows(op->src[0]));
        case GGML_OP_RMS_NORM:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && (ggml_is_contiguous_rows(op->src[0]));
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return ggml_rope_get_truncate(op) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_IM2COL:
            return ggml_is_contiguous(op->src[1]) && op->src[1]->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16);
        case GGML_OP_CONV_2D:
            return ggml_is_contiguous(op->src[0]) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
        case GGML_OP_CONV_2D_DW:
            return op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 || op->src[0]->type == GGML_TYPE_F32);
        case GGML_OP_UPSCALE:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_LEAKY_RELU:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_ROLL:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_FLASH_ATTN_EXT:
            if (ggml_flash_attn_ext_has_bias(op)) {
                return false;
            }
            // K/V streams picked by index (ggml_flash_attn_ext_set_kv_streams) are not implemented
            if (op->src[GGML_FLASH_ATTN_EXT_SRC_KV_STREAMS] != NULL) {
                return false;
            }
            // K/V row lists (ggml_flash_attn_ext_rows): one list of cache rows per q slice
            if (op->src[5] != NULL) {
                const struct ggml_tensor * kv_rows = op->src[5];

                if (kv_rows->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(kv_rows) ||
                    kv_rows->ne[2] != 1 || kv_rows->ne[3] != 1 ||
                    kv_rows->ne[1] != op->src[0]->ne[3] ||
                    !op->src[3] || op->src[1]->ne[3] != 1 || op->src[2]->ne[3] != 1) {
                    return false;
                }

                // the non-vec kernels attend over a contiguous copy of the referenced rows:
                // - F16/BF16/F8_E4M3 K/V is gathered directly in the K/V cache type
                // - quantized K/V is first dequantized with kernel_flash_attn_ext_kv_*_f16
                // - other types keep attending to the whole cache (dense mask)
                switch (op->src[1]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                        break;
                    case GGML_TYPE_BF16:
                        if (!has_bfloat) {
                            return false;
                        }
                        break;
                    default:
                        return false;
                }

                // the row gather copies 4 values at a time
                if (op->src[2]->ne[0] % 4 != 0) {
                    return false;
                }
            }
            // for new head sizes, add checks here
            if (op->src[0]->ne[0] != 32 &&
                op->src[0]->ne[0] != 40 &&
                op->src[0]->ne[0] != 48 &&
                op->src[0]->ne[0] != 64 &&
                op->src[0]->ne[0] != 72 &&
                op->src[0]->ne[0] != 80 &&
                op->src[0]->ne[0] != 96 &&
                op->src[0]->ne[0] != 112 &&
                op->src[0]->ne[0] != 128 &&
                op->src[0]->ne[0] != 192 &&
                op->src[0]->ne[0] != 256 &&
                op->src[0]->ne[0] != 320 &&
                op->src[0]->ne[0] != 512 &&
                op->src[0]->ne[0] != 576) {
                return false;
            }
            // the kernels exist for K == V and for these K > V pairs only
            if (op->src[1]->ne[0] != op->src[2]->ne[0] &&
                !(op->src[1]->ne[0] ==  96 && op->src[2]->ne[0] ==  64) &&
                !(op->src[1]->ne[0] == 128 && op->src[2]->ne[0] ==  96) &&
                !(op->src[1]->ne[0] == 192 && op->src[2]->ne[0] == 128) &&
                !(op->src[1]->ne[0] == 320 && op->src[2]->ne[0] == 256) &&
                !(op->src[1]->ne[0] == 576 && op->src[2]->ne[0] == 512)) {
                return false;
            }
            if (op->src[1]->type != op->src[2]->type) {
                return false;
            }
            switch (op->src[1]->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                    break;
                case GGML_TYPE_F8_E4M3:
                    if (op->src[1]->ne[0] % 32 != 0 || op->src[2]->ne[0] % 32 != 0) {
                        return false;
                    }
                    break;
                case GGML_TYPE_BF16:
                    if (!has_bfloat) {
                        return false;
                    }
                    break;
                default:
                    return false;
            }
            return has_simdgroup_mm; // TODO: over-restricted for vec-kernels
        case GGML_OP_LIGHTNING_INDEXER:
            if (op->src[0]->ne[0] != OP_LIGHTNING_INDEXER_DK) {
                return false;
            }
            if (!has_simdgroup_mm ||
                op->src[0]->type != GGML_TYPE_F32 ||
                op->src[2]->type != GGML_TYPE_F32 ||
                op->src[3]->type != GGML_TYPE_F16 ||
                op->type         != GGML_TYPE_F32 ||
                !ggml_is_contiguous_rows(op->src[0]) ||
                !ggml_is_contiguous_rows(op->src[1]) ||
                !ggml_is_contiguous_rows(op->src[2]) ||
                !ggml_is_contiguous_rows(op->src[3])) {
                return false;
            }
            switch (op->src[1]->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_F8_E4M3:
                    return true;
                case GGML_TYPE_BF16:
                    return has_bfloat;
                default:
                    return false;
            }
        case GGML_OP_DSV4_HC_COMB:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                op->type         == GGML_TYPE_F32 &&
                op->src[0]->ne[0] == 24 &&
                op->src[1]->ne[0] >= 3 &&
                op->src[2]->ne[0] == 24 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                ggml_is_contiguous_rows(op->src[2]);
        case GGML_OP_DSV4_HC_PRE:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type         == GGML_TYPE_F32 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]);
        case GGML_OP_DSV4_HC_POST:
            return ggml_get_op_params_f32(op, 1) == 0.0f &&
                has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                (op->src[3] == NULL || op->src[3]->type == GGML_TYPE_F32) &&
                op->type         == GGML_TYPE_F32 &&
                op->src[1]->ne[1] == 4 &&
                op->src[2]->ne[0] == 4 &&
                (op->src[3] == NULL || (op->src[3]->ne[0] == 4 && op->src[3]->ne[1] == 4)) &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                ggml_is_contiguous_rows(op->src[2]) &&
                (op->src[3] == NULL || ggml_is_contiguous_rows(op->src[3]));
        case GGML_OP_TOP_K_MASK:
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                op->src[0]->type == op->type &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
                op->nb[0] == ggml_type_size(op->type) &&
                op->src[1]->type == GGML_TYPE_I32 &&
                (op->src[2] == NULL || op->src[2]->type == GGML_TYPE_F32) &&
                (op->src[3] == NULL || op->src[3]->type == GGML_TYPE_I32) &&
                (op->src[4] == NULL || op->src[4]->type == GGML_TYPE_I32);
        case GGML_OP_SSM_SCAN:
            return has_simdgroup_reduction;
        case GGML_OP_SSM_CONV:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && op->src[2]->ne[0] % 32 == 0;
        case GGML_OP_SOLVE_TRI:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_MUL_MAT:
            if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (!ggml_metal_supports_mul_mat_src1_prec(op, dev->props.has_bfloat)) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F8_E4M3 && op->src[0]->ne[0] % 32 != 0) {
                return false;
            }
            // the FWHT kernels read an F16 source directly; every other F16 src1 path
            // still goes through ggml_metal_supports_mul_mat_op
            if (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F16 &&
                ggml_metal_op_mul_mat_use_fwht(op, dev->props.max_theadgroup_memory_size)) {
                return has_simdgroup_reduction;
            }
            return ggml_metal_supports_mul_mat_op(
                    has_simdgroup_reduction, op, true,
                    ggml_metal_op_mul_mat_use_mm(op, has_simdgroup_mm));
        case GGML_OP_MUL_MAT_ID:
            if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (!ggml_metal_supports_mul_mat_src1_prec(op, dev->props.has_bfloat)) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F8_E4M3 && op->src[0]->ne[0] % 32 != 0) {
                return false;
            }
            return ggml_metal_supports_mul_mat_op(
                    has_simdgroup_reduction, op, false,
                    ggml_metal_op_mul_mat_id_use_mm(op, has_simdgroup_mm));
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            return ggml_metal_supports_cpy_type(op->src[0]->type, op->type);
        case GGML_OP_SET:
            return ggml_metal_supports_cpy_type(op->src[0]->type, op->type) &&
                   ggml_metal_supports_cpy_type(op->src[1]->type, op->type);
        case GGML_OP_GET_ROWS:
            return op->src[0]->type != GGML_TYPE_TQ1_0 &&
                   op->src[0]->type != GGML_TYPE_PTQ1_0;
        case GGML_OP_SET_ROWS:
            {
                if (op->src[0]->type == GGML_TYPE_F16) {
                    return op->type == GGML_TYPE_F16 ||
                        op->type == GGML_TYPE_F8_E4M3;
                }

                if (op->src[0]->type == GGML_TYPE_BF16) {
                    return op->type == GGML_TYPE_F8_E4M3;
                }

                if (op->src[0]->type != GGML_TYPE_F32) {
                    return false;
                }

                switch (op->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_TQ2_0:
                        return true;
                    default:
                        return false;
                };
            }
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            return has_simdgroup_reduction;
        default:
            return false;
    }
}

const struct ggml_metal_device_props * ggml_metal_device_get_props(ggml_metal_device_t dev) {
    return &dev->props;
}

static void ggml_metal_device_disable_tensor(ggml_metal_device_t dev) {
    dev->props.has_tensor = false;
}

struct ggml_metal_fusion_info * ggml_metal_device_get_fusion_info(ggml_metal_device_t dev) {
    return dev->finfo;
}

//
// device buffers
//

// max memory buffers that can be mapped to the device
#define GGML_METAL_MAX_BUFFERS 64

struct ggml_metal_buffer_wrapper {
    void   * data;
    size_t   size;

    id<MTLBuffer> metal;
};

struct ggml_metal_buffer {
    void * all_data;
    size_t all_size;

    // if false, the Metal buffer data is allocated in private GPU memory and is not shared with the host
    bool is_shared;
    bool owned;

    // multiple buffers are used only to avoid the maximum buffer size limitation when using mmap
    int n_buffers;
    struct ggml_metal_buffer_wrapper buffers[GGML_METAL_MAX_BUFFERS];

    bool use_residency_sets;

    // optional MTLResidencySet
    // note: cannot use explicitly "id<MTLResidencySet>" here because it is not available on certain OSes
    id rset;

    // pointers to global device
    ggml_metal_device_t dev;
};

static void ggml_metal_log_allocated_size(id<MTLDevice> device, size_t size_aligned) {
#ifndef GGML_METAL_NDEBUG
#if TARGET_OS_OSX || (TARGET_OS_IOS && __clang_major__ >= 15)
    if (@available(macOS 10.12, iOS 16.0, *)) {
        GGML_LOG_DEBUG("%s: allocated buffer, size = %8.2f MiB, (%8.2f / %8.2f)\n",
                __func__,
                size_aligned / 1024.0 / 1024.0,
                device.currentAllocatedSize / 1024.0 / 1024.0,
                device.recommendedMaxWorkingSetSize / 1024.0 / 1024.0);

        if (device.currentAllocatedSize > device.recommendedMaxWorkingSetSize) {
            GGML_LOG_WARN("%s: warning: current allocated size is greater than the recommended max working set size\n", __func__);
        }
    } else {
        GGML_LOG_INFO("%s: allocated buffer, size = %8.2f MiB, (%8.2f)\n",
                __func__,
                size_aligned / 1024.0 / 1024.0,
                device.currentAllocatedSize / 1024.0 / 1024.0);
    }
#endif
#endif
    GGML_UNUSED(device);
    GGML_UNUSED(size_aligned);
}

// rset init
static bool ggml_metal_buffer_rset_init(ggml_metal_buffer_t buf) {
    buf->rset = nil;

    if (!buf->use_residency_sets) {
        return true;
    }

#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        MTLResidencySetDescriptor * desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"ggml_metal";
        desc.initialCapacity = buf->n_buffers;

        NSError * error;
        buf->rset = [buf->dev->mtl_device newResidencySetWithDescriptor:desc error:&error];
        if (error) {
            GGML_LOG_ERROR("%s: error: %s\n", __func__, [[error description] UTF8String]);
            [desc release];
            return false;
        }

        [desc release];

        for (int i = 0; i < buf->n_buffers; i++) {
            [buf->rset addAllocation:buf->buffers[i].metal];
        }

        [buf->rset commit];
        [buf->rset requestResidency];

        return true;
    }
#endif

    return true;
}

// rset free
static void ggml_metal_buffer_rset_free(ggml_metal_buffer_t buf) {
#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        if (buf->rset) {
            [buf->rset endResidency];
            [buf->rset removeAllAllocations];
            [buf->rset commit];
            [buf->rset release];
        }
    }
#else
    GGML_UNUSED(buf);
#endif
}

static void * ggml_metal_host_malloc(size_t n) {
    void * data = NULL;

    kern_return_t err = vm_allocate((vm_map_t) mach_task_self(), (void *) &data, n, VM_FLAGS_ANYWHERE);
    if (err != KERN_SUCCESS) {
        GGML_LOG_ERROR("%s: error: vm_allocate failed\n", __func__);
        return NULL;
    }

    return data;
}

ggml_metal_buffer_t ggml_metal_buffer_init(ggml_metal_device_t dev, size_t size, bool shared) {
    ggml_metal_buffer_t res = calloc(1, sizeof(struct ggml_metal_buffer));

    res->dev = dev;

    const size_t size_page = sysconf(_SC_PAGESIZE);

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    shared = shared && props_dev->use_shared_buffers;

    // allocate shared buffer if the device supports it and it is required by the buffer type
    if (shared) {
        res->all_data = ggml_metal_host_malloc(size_aligned);
        res->is_shared = true;
    } else {
        // use virtual address
        res->all_data = (void *) atomic_fetch_add_explicit(&dev->addr_virt, size_aligned, memory_order_relaxed);
        res->is_shared = false;
    }
    res->all_size = size_aligned;

    res->owned = true;

    res->n_buffers = 1;

    if (res->all_data != NULL) {
        res->buffers[0].size  = size;
        res->buffers[0].metal = nil;

        if (size_aligned > 0) {
            if (props_dev->use_shared_buffers && shared) {
                res->buffers[0].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:res->all_data
                                                                  length:size_aligned
                                                                 options:MTLResourceStorageModeShared
                                                             deallocator:nil];
            } else {
                res->buffers[0].metal = [res->dev->mtl_device newBufferWithLength:size_aligned options:MTLResourceStorageModePrivate];
            }
        }

        res->buffers[0].data = res->all_data;
    }

    if (size_aligned > 0 && (res->all_data == NULL || res->buffers[0].metal == nil)) {
        GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_aligned / 1024.0 / 1024.0);
        free(res);
        return NULL;
    }

    res->use_residency_sets = props_dev->use_residency_sets;

    if (!ggml_metal_buffer_rset_init(res)) {
        GGML_LOG_ERROR("%s: error: failed to initialize residency set\n", __func__);
        free(res);
        return NULL;
    }

    ggml_metal_device_rsets_add(dev, res->rset);

    //ggml_metal_log_allocated_size(device, size_aligned);

    return res;
}

ggml_metal_buffer_t ggml_metal_buffer_map(ggml_metal_device_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    ggml_metal_buffer_t res = calloc(1, sizeof(struct ggml_metal_buffer));

    res->dev = dev;

    res->all_data = ptr;
    res->all_size = size;

    res->is_shared = true;
    res->owned = false;

    res->n_buffers = 0;

    const size_t size_page = sysconf(_SC_PAGESIZE);

    // page-align the data ptr
    {
        const uintptr_t offs = (uintptr_t) ptr % size_page;
        ptr  = (void *) ((char *) ptr - offs);
        size += offs;
    }

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    // the buffer fits into the max buffer size allowed by the device
    if (size_aligned <= props_dev->max_buffer_size) {
        res->buffers[res->n_buffers].data  = ptr;
        res->buffers[res->n_buffers].size  = size;
        res->buffers[res->n_buffers].metal = nil;

        if (size_aligned > 0) {
            res->buffers[res->n_buffers].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:ptr length:size_aligned options:MTLResourceStorageModeShared deallocator:nil];

            if (res->buffers[res->n_buffers].metal == nil) {
                GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_aligned / 1024.0 / 1024.0);
                free(res);
                return NULL;
            }
        }

        ggml_metal_log_allocated_size(res->dev->mtl_device, size_aligned);

        ++res->n_buffers;
    } else {
        // this overlap between the views will guarantee that the tensor with the maximum size will fully fit into
        // one of the views
        const size_t size_ovlp = ((max_tensor_size + size_page - 1) / size_page + 1) * size_page; // round-up 2 pages just in case
        const size_t size_step = props_dev->max_buffer_size - size_ovlp;
        const size_t size_view = props_dev->max_buffer_size;

        for (size_t i = 0; i < size; i += size_step) {
            const size_t size_step_aligned = (i + size_view <= size) ? size_view : (size_aligned - i);

            res->buffers[res->n_buffers].data  = (void *) ((uint8_t *) ptr + i);
            res->buffers[res->n_buffers].size  = size_step_aligned;
            res->buffers[res->n_buffers].metal = nil;

            if (size_step_aligned > 0) {
                res->buffers[res->n_buffers].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:(void *) ((uint8_t *) ptr + i) length:size_step_aligned options:MTLResourceStorageModeShared deallocator:nil];

                if (res->buffers[res->n_buffers].metal == nil) {
                    GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_step_aligned / 1024.0 / 1024.0);
                    free(res);
                    return NULL;
                }
            }

            ggml_metal_log_allocated_size(res->dev->mtl_device, size_step_aligned);

            if (i + size_step < size) {
                GGML_LOG_INFO("\n");
            }

            ++res->n_buffers;
        }
    }

    res->use_residency_sets = props_dev->use_residency_sets;

    if (!ggml_metal_buffer_rset_init(res)) {
        GGML_LOG_ERROR("%s: error: failed to initialize residency set\n", __func__);
        free(res);
        return NULL;
    }

    ggml_metal_device_rsets_add(dev, res->rset);

    return res;
}

void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {
    @autoreleasepool {
        ggml_metal_device_rsets_rm(buf->dev, buf->rset);

        for (int i = 0; i < buf->n_buffers; i++) {
            [buf->buffers[i].metal release];
        }

        ggml_metal_buffer_rset_free(buf);
    }

    if (buf->is_shared && buf->owned) {
        vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)buf->all_data, buf->all_size);
    }

    free(buf);
}

void * ggml_metal_buffer_get_base(ggml_metal_buffer_t buf) {
    return buf->all_data;
}

bool ggml_metal_buffer_is_shared(ggml_metal_buffer_t buf) {
    return buf->is_shared;
}

void ggml_metal_buffer_memset_tensor(ggml_metal_buffer_t buf, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (buf->is_shared) {
        memset((char *) tensor->data + offset, value, size);
        return;
    }

    @autoreleasepool {
        // dst
        struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(buf, tensor);
        bid_dst.offs += offset;

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder fillBuffer:bid_dst.metal
                          range:NSMakeRange(bid_dst.offs, size)
                          value:value];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
    }
}

void ggml_metal_buffer_set_tensor(ggml_metal_buffer_t buf, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (buf->is_shared) {
        memcpy((char *) tensor->data + offset, data, size);
        return;
    }

    @autoreleasepool {
        // src
        void * data_ptr = (void *)(uintptr_t) data; // "const cast" the src data
        id<MTLBuffer> buf_src = [buf->dev->mtl_device newBufferWithBytesNoCopy:data_ptr
                                                               length:size
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_src);

        // dst
        struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(buf, tensor);
        bid_dst.offs += offset;

        // note: for experimentation purposes, here we use a semaphore to wait for the copy to complete
        //       this is alternative to waitUntilCompleted, which should be faster, but don't seem to make much difference
        dispatch_semaphore_t completion_semaphore = dispatch_semaphore_create(0);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder copyFromBuffer:buf_src
                       sourceOffset:0
                           toBuffer:bid_dst.metal
                  destinationOffset:bid_dst.offs
                               size:size];

            [encoder endEncoding];
        }

        [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                             // TODO: can check for errors here
            GGML_UNUSED(cb);

            dispatch_semaphore_signal(completion_semaphore);
        }];

        [cmd_buf commit];

        dispatch_semaphore_wait(completion_semaphore, DISPATCH_TIME_FOREVER);
        dispatch_release(completion_semaphore);

        //[cmd_buf waitUntilCompleted];

        [buf_src release];
    }
}

void ggml_metal_buffer_get_tensor(ggml_metal_buffer_t buf, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (buf->is_shared) {
        memcpy(data, (const char *) tensor->data + offset, size);
        return;
    }

    @autoreleasepool {
        // src
        struct ggml_metal_buffer_id bid_src = ggml_metal_buffer_get_id(buf, tensor);
        bid_src.offs += offset;

        // dst
        id<MTLBuffer> buf_dst = [buf->dev->mtl_device newBufferWithBytesNoCopy:data
                                                               length:size
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_dst);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder copyFromBuffer:bid_src.metal
                       sourceOffset:bid_src.offs
                           toBuffer:buf_dst
                  destinationOffset:0
                               size:size];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        [buf_dst release];
    }
}

static bool ggml_metal_buffer_data_span(const void * const * data, const size_t * sizes, size_t n_tensors, uintptr_t * min_data, uintptr_t * max_data) {
    bool found = false;

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }

        const uintptr_t start = (uintptr_t) data[i];
        const uintptr_t end   = start + sizes[i];
        if (!found) {
            *min_data = start;
            *max_data = end;
            found = true;
        } else {
            if (start < *min_data) {
                *min_data = start;
            }
            if (end > *max_data) {
                *max_data = end;
            }
        }
    }

    return found;
}

void ggml_metal_buffer_set_tensor_n(ggml_metal_buffer_t buf, struct ggml_tensor * const * tensors, const void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    if (buf->is_shared) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
        }
        return;
    }

    uintptr_t min_data = 0, max_data = 0;
    if (!ggml_metal_buffer_data_span(data, sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    @autoreleasepool {
        void * data_ptr = (void *) min_data;
        id<MTLBuffer> buf_src = [buf->dev->mtl_device newBufferWithBytesNoCopy:data_ptr
                                                               length:max_data - min_data
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_src);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            for (size_t i = 0; i < n_tensors; i++) {
                if (sizes[i] == 0) {
                    continue;
                }

                ggml_backend_buffer_t tensor_buf_ggml = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
                ggml_metal_buffer_t tensor_buf = (ggml_metal_buffer_t) tensor_buf_ggml->context;
                struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(tensor_buf, tensors[i]);
                bid_dst.offs += offsets[i];

                [encoder copyFromBuffer:buf_src
                           sourceOffset:(uintptr_t) data[i] - min_data
                               toBuffer:bid_dst.metal
                      destinationOffset:bid_dst.offs
                                   size:sizes[i]];
            }

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        [buf_src release];
    }
}

void ggml_metal_buffer_get_tensor_n(ggml_metal_buffer_t buf, const struct ggml_tensor * const * tensors, void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    if (buf->is_shared) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            memcpy(data[i], (const char *) tensors[i]->data + offsets[i], sizes[i]);
        }
        return;
    }

    uintptr_t min_data = 0, max_data = 0;
    if (!ggml_metal_buffer_data_span((const void * const *) data, sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    @autoreleasepool {
        id<MTLBuffer> buf_dst = [buf->dev->mtl_device newBufferWithBytesNoCopy:(void *) min_data
                                                               length:max_data - min_data
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_dst);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            for (size_t i = 0; i < n_tensors; i++) {
                if (sizes[i] == 0) {
                    continue;
                }

                ggml_backend_buffer_t tensor_buf_ggml = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
                ggml_metal_buffer_t tensor_buf = (ggml_metal_buffer_t) tensor_buf_ggml->context;
                struct ggml_metal_buffer_id bid_src = ggml_metal_buffer_get_id(tensor_buf, tensors[i]);
                bid_src.offs += offsets[i];

                [encoder copyFromBuffer:bid_src.metal
                           sourceOffset:bid_src.offs
                               toBuffer:buf_dst
                      destinationOffset:(uintptr_t) data[i] - min_data
                                   size:sizes[i]];
            }

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        [buf_dst release];
    }
}

bool ggml_metal_buffer_cpy_tensor(ggml_metal_buffer_t buf_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_metal_buffer_t buf_src = (ggml_metal_buffer_t)src->buffer->context;

    const size_t size = ggml_nbytes(src);

    // if both buffers are shared, we can use memcpy directly
    if (buf_dst->is_shared && buf_src->is_shared) {
        memcpy(dst->data, src->data, size);
        return true;
    }

    // for private buffers, we need to use Metal blit commands
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_buffer_get_id(buf_src, src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(buf_dst, dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandBuffer> cmd_buf = [buf_dst->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder copyFromBuffer:bid_src.metal
                       sourceOffset:bid_src.offs
                           toBuffer:bid_dst.metal
                  destinationOffset:bid_dst.offs
                               size:size];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
    }

    return true;
}

bool ggml_metal_buffer_cpy_tensor_n(ggml_metal_buffer_t buf_dst, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return true;
    }

    bool all_shared = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_metal_buffer_t buf_src = (ggml_metal_buffer_t) src_buf->context;
        if (!buf_dst->is_shared || !buf_src->is_shared) {
            all_shared = false;
            break;
        }
    }

    if (all_shared) {
        for (size_t i = 0; i < n_tensors; ++i) {
            memcpy(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]));
        }
        return true;
    }

    // for private buffers, we need to use Metal blit commands
    @autoreleasepool {
        struct ggml_metal_buffer_id * bid_srcs = malloc(n_tensors * sizeof(struct ggml_metal_buffer_id));
        struct ggml_metal_buffer_id * bid_dsts = malloc(n_tensors * sizeof(struct ggml_metal_buffer_id));

        for (size_t i = 0; i < n_tensors; ++i) {
            ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
            ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
            ggml_metal_buffer_t buf_src = (ggml_metal_buffer_t) src_buf->context;
            ggml_metal_buffer_t buf_dst_i = (ggml_metal_buffer_t) dst_buf->context;
            bid_srcs[i] = ggml_metal_buffer_get_id(buf_src, srcs[i]);
            bid_dsts[i] = ggml_metal_buffer_get_id(buf_dst_i, dsts[i]);

            if (bid_srcs[i].metal == nil || bid_dsts[i].metal == nil) {
                free(bid_srcs);
                free(bid_dsts);
                return false;
            }
        }

        id<MTLCommandBuffer> cmd_buf = [buf_dst->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            for (size_t i = 0; i < n_tensors; ++i) {
                [encoder copyFromBuffer:bid_srcs[i].metal
                           sourceOffset:bid_srcs[i].offs
                               toBuffer:bid_dsts[i].metal
                      destinationOffset:bid_dsts[i].offs
                                   size:ggml_nbytes(srcs[i])];
            }

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        free(bid_srcs);
        free(bid_dsts);
    }

    return true;
}

void ggml_metal_buffer_clear(ggml_metal_buffer_t buf, uint8_t value) {
    if (buf->is_shared) {
        memset(buf->all_data, value, buf->all_size);
        return;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder fillBuffer:buf->buffers[0].metal
                          range:NSMakeRange(0, buf->buffers[0].size)
                          value:value];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
    }
}

struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {
    struct ggml_metal_buffer_id res = { nil, 0 };

    const int64_t tsize = ggml_nbytes(t);

    // find the view that contains the tensor fully
    for (int i = 0; i < buf->n_buffers; ++i) {
        const int64_t ioffs = (int64_t) t->data - (int64_t) buf->buffers[i].data;

        //GGML_LOG_INFO("ioffs = %10ld, tsize = %10ld, sum = %10ld, buf->buffers[%d].size = %10ld\n", ioffs, tsize, ioffs + tsize, i, buf->buffers[i].size);
        if (ioffs >= 0 && ioffs + tsize <= (int64_t) buf->buffers[i].size) {
            res.metal = buf->buffers[i].metal;
            res.offs  = (size_t) ioffs;

            //GGML_LOG_INFO("%s: tensor '%16s', offs = %8ld\n", __func__, t->name, *offs);

            return res;
        }
    }

    GGML_LOG_ERROR("%s: error: tensor '%s' buffer is nil\n", __func__, t->name);

    return res;
}
