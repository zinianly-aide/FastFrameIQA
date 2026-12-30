// Portable parity test + kernel-only timing; no camera, network or files.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

extern "C" int ff_profiles(const std::uint8_t*, int, int, std::int32_t*, std::int32_t*);

int main() {
    std::mt19937 rng(20261230);
    for (int rows : {1, 7, 64}) {
        for (int cols : {2, 3, 8, 9, 17, 320, 1280, 1920, 3840}) {
            std::vector<std::uint8_t> data(rows * cols);
            for (auto& v : data) v = static_cast<std::uint8_t>(rng());
            std::vector<std::int32_t> a(cols - 1), s(cols - 1);
            if (ff_profiles(data.data(), rows, cols, a.data(), s.data())) return 1;
            for (int c = 0; c < cols - 1; ++c) {
                int ref_a = 0, ref_s = 0;
                for (int r = 0; r < rows; ++r) {
                    int d = static_cast<int>(data[r * cols+c+1]) - data[r * cols+c];
                    ref_a += d < 0 ? -d : d;
                    ref_s += d;
                }
                if (ref_a != a[c] || ref_s != s[c]) return 2;
            }
        }
    }
    std::puts("27/27 scalar parity cases passed");
    for (const int cols : {320, 1280, 1920, 3840}) {
        constexpr int rows = 64;
        std::vector<std::uint8_t> data(rows * cols);
        for (auto& v : data) v = static_cast<std::uint8_t>(rng());
        std::vector<std::int32_t> a(cols - 1), s(cols - 1);
        std::vector<double> times;
        for (int i = 0; i < 550; ++i) {
            const auto start = std::chrono::steady_clock::now();
            if (ff_profiles(data.data(), rows, cols, a.data(), s.data())) return 3;
            const auto stop = std::chrono::steady_clock::now();
            if (i >= 50) times.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
        }
        std::sort(times.begin(), times.end());
        std::printf("64x%d n=%zu P50=%.2fus P95=%.2fus checksum=%d\n",
                    cols,times.size(),times[250],times[474],a[cols/2]);
    }
}
