// E8Q-FS support/sign layout. Each table supplies half of one 8D inner product.
#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

extern "C" void scan_c8(const uint8_t* codes, const uint8_t* tables,
                        const float* scale, const float* bias, const float* step,
                        const float* offset, int blocks, int n, int groups,
                        int nq, int threads, float* out) {
    constexpr int tile = 4;
    const int tasks = blocks * ((nq + tile - 1) / tile);
    auto work = [&](int start, int stop) {
        for (int task = start; task < stop; ++task) {
            const int block = task % blocks;
            const int first = (task / blocks) * tile;
            const int count = std::min(nq - first, tile);
            uint16x8_t low[tile], high[tile];
            for (int q = 0; q < count; ++q) {
                low[q] = high[q] = vdupq_n_u16(0);
            }
            for (int g = 0; g < groups; ++g) {
                const auto code = vld1q_u8(codes + (block * groups + g) * 16);
                const auto left = vshrq_n_u8(code, 2);
                const auto right = vandq_u8(code, vdupq_n_u8(63));
                for (int q = 0; q < count; ++q) {
                    const uint8_t* lut = tables + ((first + q) * groups + g) * 128;
                    const auto a = vqtbl4q_u8(vld1q_u8_x4(lut), left);
                    const auto b = vqtbl4q_u8(vld1q_u8_x4(lut + 64), right);
                    low[q] = vaddw_u8(vaddw_u8(low[q], vget_low_u8(a)), vget_low_u8(b));
                    high[q] = vaddw_u8(vaddw_u8(high[q], vget_high_u8(a)), vget_high_u8(b));
                }
            }
            for (int q = 0; q < count; ++q) {
                uint16_t sum[16];
                vst1q_u16(sum, low[q]);
                vst1q_u16(sum + 8, high[q]);
                for (int k = 0; k < 16 && block * 16 + k < n; ++k) {
                    const int id = block * 16 + k;
                    out[(first + q)*n + id] =
                        (sum[k]*step[first + q] + offset[first + q])*scale[id] + bias[id];
                }
            }
        }
    };
    const int workers = std::min(tasks, threads);
    std::vector<std::thread> pool;
    for (int i = 1; i < workers; ++i) {
        pool.emplace_back(work, tasks*i/workers, tasks*(i+1)/workers);
    }
    work(0, tasks/workers);
    for (auto& thread : pool) thread.join();
}
