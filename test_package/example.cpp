#include <bm3dornl.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>

template<typename T>
using Filter = int32_t (*)(const bm3dornl_config *, bm3dornl_layout,
                          const T *, T *, bm3dornl_progress, void *);

static_assert(BM3DORNL_ABI_VERSION == 1, "Unsupported C ABI");
static_assert(std::is_same<decltype(&bm3dornl_image_f32), Filter<float>>::value, "image f32");
static_assert(std::is_same<decltype(&bm3dornl_image_f64), Filter<double>>::value, "image f64");
static_assert(std::is_same<decltype(&bm3dornl_stack_f32), Filter<float>>::value, "stack f32");
static_assert(std::is_same<decltype(&bm3dornl_stack_f64), Filter<double>>::value, "stack f64");

extern "C" int check_header(void);

int main() {
    if (check_header() != 0) return 1;
    constexpr size_t rows = 32, cols = 64;
    std::vector<float> input(rows * cols, 1.0f), output(rows * cols);
    for (size_t row = 0; row < rows; ++row) input[row * cols + 15] = 0.8f;

    bm3dornl_config cfg;
    int status = bm3dornl_config_init(&cfg, sizeof cfg, BM3DORNL_STREAK);
    if (status == BM3DORNL_OK) {
        const bm3dornl_layout layout{1, rows, cols, cols, 0, cols, 0};
        status = bm3dornl_image_f32(&cfg, layout, input.data(), output.data(), nullptr, nullptr);
    }
    if (status != BM3DORNL_OK) {
        std::fprintf(stderr, "%s\n", bm3dornl_status_string(status));
        return 1;
    }
    constexpr size_t height = 3;
    std::vector<float> projections(rows * height * cols);
    for (size_t angle = 0; angle < rows; ++angle) {
        for (size_t y = 0; y < height; ++y) {
            std::copy_n(input.data() + angle * cols, cols,
                        projections.data() + (angle * height + y) * cols);
        }
    }
    const bm3dornl_layout stack{height, rows, cols, height * cols, cols, height * cols, cols};
    status = bm3dornl_stack_f32(&cfg, stack, projections.data(), projections.data(), nullptr, nullptr);
    if (status != BM3DORNL_OK) {
        std::fprintf(stderr, "%s\n", bm3dornl_status_string(status));
        return 1;
    }
    for (size_t y = 0; y < height; ++y) {
        if (!(projections[y * cols + 15] > input[15])) return 1;
    }

    std::printf("bm3dornl %s: %.6f -> %.6f\n", bm3dornl_version(), input[15], output[15]);
    return std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); })
           && output[15] > input[15] ? 0 : 1;
}
