#pragma once

#ifdef __OBJC__
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

namespace fast_shared {

struct ComputePlanCounts {
    int total_ops = 0;
    int ane_ops = 0;
    int gpu_ops = 0;
    int cpu_ops = 0;
    int other_ops = 0;
    int cpu_runtime_ops = 0;
    int cpu_constexpr_ops = 0;
    int other_runtime_ops = 0;
    int other_constexpr_ops = 0;
    bool has_program = false;
    bool timed_out = false;
};

struct ComputePlanOptions {
    NSString* function_name = nil;
    bool skip_const_ops = false;
    bool require_program = false;
    int timeout_sec = 30;
    const char* retry_tag = "fast_shared_e5plan";
};

inline std::string format_nserror(NSError* err, const char* fallback = "unknown CoreML error") {
    if (err == nil) {
        return fallback ? std::string(fallback) : std::string("unknown CoreML error");
    }
    NSString* desc = [err localizedDescription];
    NSString* domain = [err domain];
    std::string out;
    if (domain != nil && domain.UTF8String != nullptr) {
        out += domain.UTF8String;
        out += "(" + std::to_string(static_cast<long long>([err code])) + "): ";
    }
    if (desc != nil && desc.UTF8String != nullptr) {
        out += desc.UTF8String;
    } else if (fallback) {
        out += fallback;
    }
    return out;
}

inline bool is_degenerate_compute_plan(const ComputePlanCounts& c) {
    return c.total_ops > 0 && c.ane_ops == 0 && c.gpu_ops == 0 && c.cpu_ops == 0;
}

namespace detail {

inline bool inspect_compute_plan_once(
    NSURL* url,
    MLModelConfiguration* cfg,
    const ComputePlanOptions& opts,
    ComputePlanCounts& out_counts,
    std::string& err_out
) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block MLComputePlan* captured = nil;
    __block NSError* captured_err = nil;

    [MLComputePlan loadContentsOfURL:url
                       configuration:cfg
                   completionHandler:^(MLComputePlan* _Nullable plan, NSError* _Nullable error) {
                       captured = plan;
                       captured_err = error;
                       dispatch_semaphore_signal(done);
                   }];

    const dispatch_time_t wait_time = (opts.timeout_sec > 0)
        ? dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(opts.timeout_sec) * NSEC_PER_SEC)
        : DISPATCH_TIME_FOREVER;
    if (dispatch_semaphore_wait(done, wait_time) != 0) {
        out_counts = ComputePlanCounts{};
        out_counts.timed_out = true;
        err_out = "MLComputePlan timed out after " + std::to_string(opts.timeout_sec) + "s";
        return false;
    }

    if (!captured || captured_err != nil) {
        out_counts = ComputePlanCounts{};
        err_out = format_nserror(captured_err, "MLComputePlan load failed");
        return false;
    }

    ComputePlanCounts counts{};
    MLModelStructureProgram* prog = captured.modelStructure.program;
    if (prog == nil) {
        out_counts = counts;
        if (opts.require_program) {
            err_out = "MLComputePlan missing MLProgram structure";
            return false;
        }
        return true;
    }

    counts.has_program = true;
    NSString* fn_key = opts.function_name;
    if (fn_key == nil || fn_key.length == 0) {
        if (@available(macOS 15.0, *)) {
            fn_key = cfg.functionName;
        }
    }
    if (fn_key == nil || fn_key.length == 0) {
        fn_key = @"main";
    }

    MLModelStructureProgramFunction* fn = prog.functions[fn_key];
    if (fn == nil && ![fn_key isEqualToString:@"main"]) {
        fn = prog.functions[@"main"];
    }
    if (fn == nil && prog.functions.count > 0) {
        fn = prog.functions.allValues.firstObject;
    }

    if (fn != nil) {
        for (MLModelStructureProgramOperation* op in fn.block.operations) {
            NSString* op_name = op.operatorName;
            if (opts.skip_const_ops && op_name != nil && [op_name isEqualToString:@"const"]) {
                continue;
            }
            ++counts.total_ops;
            MLComputePlanDeviceUsage* usage = [captured computeDeviceUsageForMLProgramOperation:op];
            id<MLComputeDeviceProtocol> dev = usage.preferredComputeDevice;
            if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                ++counts.ane_ops;
            } else if ([dev isKindOfClass:[MLGPUComputeDevice class]]) {
                ++counts.gpu_ops;
            } else if ([dev isKindOfClass:[MLCPUComputeDevice class]]) {
                ++counts.cpu_ops;
                if (op_name != nil && [op_name containsString:@"constexpr_"]) {
                    ++counts.cpu_constexpr_ops;
                } else {
                    ++counts.cpu_runtime_ops;
                }
            } else {
                ++counts.other_ops;
                if (op_name != nil && [op_name containsString:@"constexpr_"]) {
                    ++counts.other_constexpr_ops;
                } else {
                    ++counts.other_runtime_ops;
                }
            }
        }
    }

    out_counts = counts;
    return true;
}

inline bool inspect_compute_plan_via_clone(
    NSURL* resolved_src_url,
    MLModelConfiguration* cfg,
    NSString* subdir_name,
    const ComputePlanOptions& opts,
    ComputePlanCounts& out_counts,
    std::string& err_out
) {
    NSFileManager* fm = [NSFileManager defaultManager];
    NSString* base_dir = [NSTemporaryDirectory() stringByAppendingPathComponent:subdir_name];
    NSError* fs_err = nil;
    if (![fm createDirectoryAtPath:base_dir withIntermediateDirectories:YES attributes:nil error:&fs_err]) {
        err_out = "temp plan dir creation failed: " + format_nserror(fs_err, "mkdir failed");
        return false;
    }
    NSString* model_name = [resolved_src_url lastPathComponent];
    NSURL* dst_url = [NSURL fileURLWithPath:[base_dir stringByAppendingPathComponent:model_name]];
    [fm removeItemAtURL:dst_url error:nil];
    if (![fm copyItemAtURL:resolved_src_url toURL:dst_url error:&fs_err]) {
        err_out = "temp plan copy failed: " + format_nserror(fs_err, "copyItemAtURL failed");
        return false;
    }
    ComputePlanCounts retry_counts{};
    std::string retry_err;
    const bool ok = inspect_compute_plan_once(dst_url, cfg, opts, retry_counts, retry_err);
    [fm removeItemAtURL:dst_url error:nil];
    if (!ok) {
        out_counts = retry_counts;
        err_out = retry_err;
        return false;
    }
    out_counts = retry_counts;
    return true;
}

inline std::mutex& e5plan_fixed_retry_mutex() {
    static std::mutex mu;
    return mu;
}

}  // namespace detail

// Inspect CoreML MLComputePlan with a timeout guard (default 30s) and APFS CoW-clone retry
// to recover from macOS E5RT partially evicted stale e5bundlecache entries.
inline bool inspect_compute_plan(
    NSURL* url,
    MLModelConfiguration* cfg,
    ComputePlanCounts& out_counts,
    std::string& err_out,
    const ComputePlanOptions& opts = ComputePlanOptions{}
) {
    out_counts = ComputePlanCounts{};
    err_out.clear();
    if (!url || !cfg) {
        err_out = "invalid nil url or MLModelConfiguration";
        return false;
    }

    ComputePlanCounts counts{};
    std::string first_err;
    const bool ok = detail::inspect_compute_plan_once(url, cfg, opts, counts, first_err);
    if (ok && !is_degenerate_compute_plan(counts)) {
        out_counts = counts;
        return true;
    }
    if (counts.timed_out) {
        out_counts = counts;
        err_out = first_err;
        return false;
    }

    // macOS E5RT can retain partially evicted e5bundlecache entries (missing weights.bin
    // or empty analytics device usages). Retry against a clean APFS CoW clone of the
    // resolved .mlmodelc directory if it exists on disk.
    NSFileManager* fm = [NSFileManager defaultManager];
    NSURL* resolved_src = [url URLByResolvingSymlinksInPath];
    BOOL is_dir = NO;
    if (!resolved_src || ![fm fileExistsAtPath:[resolved_src path] isDirectory:&is_dir] || !is_dir) {
        if (ok) {
            out_counts = counts;
            return true;
        }
        err_out = first_err;
        return false;
    }

    const char* raw_tag = (opts.retry_tag && opts.retry_tag[0] != '\0') ? opts.retry_tag : "fast_shared_e5plan";
    NSString* tag = [NSString stringWithUTF8String:raw_tag];

    ComputePlanCounts retry_counts{};
    std::string retry_err;
    {
        std::lock_guard<std::mutex> lk(detail::e5plan_fixed_retry_mutex());
        NSString* fixed_dir = [NSString stringWithFormat:@"%@_retry", tag];
        if (detail::inspect_compute_plan_via_clone(resolved_src, cfg, fixed_dir, opts, retry_counts, retry_err) &&
            !is_degenerate_compute_plan(retry_counts)) {
            out_counts = retry_counts;
            return true;
        }
    }
    if (retry_counts.timed_out) {
        out_counts = retry_counts;
        err_out = retry_err;
        return false;
    }

    NSString* unique_dir = [NSString stringWithFormat:@"%@_%@", tag, [[NSUUID UUID] UUIDString]];
    const bool unique_ok =
        detail::inspect_compute_plan_via_clone(resolved_src, cfg, unique_dir, opts, retry_counts, retry_err);
    [fm removeItemAtPath:[NSTemporaryDirectory() stringByAppendingPathComponent:unique_dir] error:nil];
    if (unique_ok) {
        out_counts = retry_counts;
        return true;
    }
    if (retry_counts.timed_out) {
        out_counts = retry_counts;
        err_out = retry_err;
        return false;
    }

    if (ok) {
        out_counts = counts;
        return true;
    }
    err_out = first_err.empty() ? retry_err : first_err;
    return false;
}

inline bool is_dense_4d(MLMultiArray* arr) {
    NSArray<NSNumber*>* sh = arr.shape;
    NSArray<NSNumber*>* st = arr.strides;
    if (sh.count < 4 || st.count < 4) return false;
    const NSInteger s3 = sh[3].integerValue;
    const NSInteger s2 = sh[2].integerValue;
    const NSInteger s1 = sh[1].integerValue;
    return st[3].integerValue == 1 &&
           st[2].integerValue == s3 &&
           st[1].integerValue == s2 * s3 &&
           st[0].integerValue == s1 * s2 * s3;
}

inline MLMultiArray* make_f16_array(NSArray<NSNumber*>* shape, NSError** err_out = nil) {
    NSError* err = nil;
    MLMultiArray* a = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&err];
    if (err_out) *err_out = err;
    if (!a || err) return nil;
    return a;
}

inline void copy_to_mla_u16(MLMultiArray* dst, const uint16_t* src) {
    NSArray<NSNumber*>* sh = dst.shape;
    NSArray<NSNumber*>* st = dst.strides;
    uint16_t* dptr = reinterpret_cast<uint16_t*>(dst.dataPointer);
    const NSInteger d0 = sh[0].integerValue;
    const NSInteger d1 = sh[1].integerValue;
    const NSInteger d2 = sh[2].integerValue;
    const NSInteger d3 = sh[3].integerValue;
    if (is_dense_4d(dst)) {
        std::memcpy(dptr, src, static_cast<size_t>(d0 * d1 * d2 * d3) * sizeof(uint16_t));
        return;
    }
    const NSInteger st0 = st[0].integerValue;
    const NSInteger st1 = st[1].integerValue;
    const NSInteger st2 = st[2].integerValue;
    const NSInteger st3 = st[3].integerValue;
    for (NSInteger i0 = 0; i0 < d0; ++i0) {
        for (NSInteger i1 = 0; i1 < d1; ++i1) {
            for (NSInteger i2 = 0; i2 < d2; ++i2) {
                const uint16_t* srow = src + ((i0 * d1 + i1) * d2 + i2) * d3;
                uint16_t* drow = dptr + i0 * st0 + i1 * st1 + i2 * st2;
                if (st3 == 1) {
                    std::memcpy(drow, srow, static_cast<size_t>(d3) * sizeof(uint16_t));
                } else {
                    for (NSInteger i3 = 0; i3 < d3; ++i3) {
                        drow[i3 * st3] = srow[i3];
                    }
                }
            }
        }
    }
}

inline void copy_from_mla_u16(uint16_t* dst, MLMultiArray* src) {
    NSArray<NSNumber*>* sh = src.shape;
    NSArray<NSNumber*>* st = src.strides;
    const uint16_t* sptr = reinterpret_cast<const uint16_t*>(src.dataPointer);
    const NSInteger d0 = sh[0].integerValue;
    const NSInteger d1 = sh[1].integerValue;
    const NSInteger d2 = sh[2].integerValue;
    const NSInteger d3 = sh[3].integerValue;
    if (is_dense_4d(src)) {
        std::memcpy(dst, sptr, static_cast<size_t>(d0 * d1 * d2 * d3) * sizeof(uint16_t));
        return;
    }
    const NSInteger st0 = st[0].integerValue;
    const NSInteger st1 = st[1].integerValue;
    const NSInteger st2 = st[2].integerValue;
    const NSInteger st3 = st[3].integerValue;
    for (NSInteger i0 = 0; i0 < d0; ++i0) {
        for (NSInteger i1 = 0; i1 < d1; ++i1) {
            for (NSInteger i2 = 0; i2 < d2; ++i2) {
                uint16_t* drow = dst + ((i0 * d1 + i1) * d2 + i2) * d3;
                const uint16_t* srow = sptr + i0 * st0 + i1 * st1 + i2 * st2;
                if (st3 == 1) {
                    std::memcpy(drow, srow, static_cast<size_t>(d3) * sizeof(uint16_t));
                } else {
                    for (NSInteger i3 = 0; i3 < d3; ++i3) {
                        drow[i3] = srow[i3 * st3];
                    }
                }
            }
        }
    }
}

}  // namespace fast_shared
#endif
