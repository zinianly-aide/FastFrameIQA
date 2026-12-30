// Native scanline gradient profiles. No OpenCV or learned weights.
// C ABI: input is contiguous row-major uint8, outputs length cols-1.
// Returns 0 on success; outputs must not overlap input or each other.
#include <cstdint>
#include <cstring>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

extern "C" int ff_profiles(const std::uint8_t* src, int rows, int cols,
                           std::int32_t* abs_sum, std::int32_t* signed_sum) {
    if (!src || !abs_sum || !signed_sum || rows <= 0 || rows > 65536 || cols < 2)
        return -1;
    const int n = cols - 1;
    std::memset(abs_sum, 0, sizeof(std::int32_t) * n);
    std::memset(signed_sum, 0, sizeof(std::int32_t) * n);
    for (int r = 0; r < rows; ++r) {
        const auto* p = src + static_cast<std::int64_t>(r) * cols;
        int j = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        for (; j + 8 <= n; j += 8) {
            const uint8x8_t left = vld1_u8(p + j);
            const uint8x8_t right = vld1_u8(p + j + 1);
            const int16x8_t d = vreinterpretq_s16_u16(vsubl_u8(right, left));
            const int16x8_t a = vabsq_s16(d);
            vst1q_s32(signed_sum + j, vaddq_s32(vld1q_s32(signed_sum + j), vmovl_s16(vget_low_s16(d))));
            vst1q_s32(signed_sum + j + 4, vaddq_s32(vld1q_s32(signed_sum + j + 4), vmovl_s16(vget_high_s16(d))));
            vst1q_s32(abs_sum + j, vaddq_s32(vld1q_s32(abs_sum + j), vmovl_s16(vget_low_s16(a))));
            vst1q_s32(abs_sum + j + 4, vaddq_s32(vld1q_s32(abs_sum + j + 4), vmovl_s16(vget_high_s16(a))));
        }
#endif
        for (; j < n; ++j) {
            const int d = static_cast<int>(p[j + 1]) - p[j];
            signed_sum[j] += d;
            abs_sum[j] += d < 0 ? -d : d;
        }
    }
    return 0;
}
