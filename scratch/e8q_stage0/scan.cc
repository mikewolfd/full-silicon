// Fused 16-entry byte table scan, striped across 16 passages per NEON load.
#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

extern "C" void scan(const uint8_t* codes, const uint8_t* tables, const float* scale,
                     const float* bias, const float* step, const float* offset,
                     int blocks, int n, int groups, int nq, int threads, float* out) {
    constexpr int tile = 4;
    const int tiles = (nq + tile - 1) / tile;
    const int tasks = blocks * tiles;
    auto work = [&](int start, int stop) {
        for (int t = start; t < stop; ++t) {
            int block = t % blocks;
            int first = (t / blocks) * tile;
            int count = std::min(nq - first, tile);
            uint16x8_t lows[tile], highs[tile];
            for (int q = 0; q < count; ++q) lows[q] = highs[q] = vdupq_n_u16(0);
            const uint8_t* c = codes + block * (groups / 2) * 16;
            for (int g = 0; g < groups; g += 2, c += 16) {
                uint8x16_t code = vld1q_u8(c);
                uint8x16_t lo = vandq_u8(code, vdupq_n_u8(15)), hi = vshrq_n_u8(code, 4);
                for (int q = 0; q < count; ++q) {
                    const uint8_t* lut = tables + ((first + q) * groups + g) * 16;
                    uint8x16_t a = vqtbl1q_u8(vld1q_u8(lut), lo);
                    uint8x16_t b = vqtbl1q_u8(vld1q_u8(lut + 16), hi);
                    lows[q] = vaddw_u8(vaddw_u8(lows[q], vget_low_u8(a)), vget_low_u8(b));
                    highs[q] = vaddw_u8(vaddw_u8(highs[q], vget_high_u8(a)), vget_high_u8(b));
                }
            }
            for (int q = 0; q < count; ++q) {
                uint16_t sum[16];
                vst1q_u16(sum, lows[q]);
                vst1q_u16(sum + 8, highs[q]);
                for (int k = 0; k < 16 && block * 16 + k < n; ++k) {
                    int id = block * 16 + k;
                    out[(first + q) * n + id] =
                        (sum[k] * step[first + q] + offset[first + q]) * scale[id] + bias[id];
                }
            }
        }
    };
    int workers = std::min(tasks, threads);
    std::vector<std::thread> pool;
    for (int i = 1; i < workers; ++i) {
        pool.emplace_back(work, tasks*i/workers, tasks*(i+1)/workers);
    }
    work(0, tasks/workers);
    for (auto& t : pool) t.join();
}
