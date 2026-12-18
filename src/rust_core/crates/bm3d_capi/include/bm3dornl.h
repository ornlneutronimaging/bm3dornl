#ifndef BM3DORNL_H
#define BM3DORNL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BM3DORNL_ABI_VERSION 1
#define BM3DORNL_STREAK 0
#define BM3DORNL_MULTISCALE 1
#define BM3DORNL_GENERIC 2
#define BM3DORNL_OK 0
#define BM3DORNL_POINTER 1
#define BM3DORNL_LAYOUT 2
#define BM3DORNL_OVERLAP 3
#define BM3DORNL_CONFIG 4
#define BM3DORNL_NONFINITE 5
#define BM3DORNL_CANCELLED 6
#define BM3DORNL_FILTER 7
#define BM3DORNL_PANIC 8

/* Initialize for the selected mode with bm3dornl_config_init(&cfg, sizeof cfg, mode). */
typedef struct {
    size_t struct_size;
    uint32_t mode;
    uint32_t patch_size;
    uint32_t step_size;
    uint32_t search_window;
    uint32_t max_matches;
    uint32_t search_step;
    int32_t num_scales;
    uint32_t log_domain_input;
    uint32_t debin_iterations;
    double sigma_random;
    double threshold;
    double filter_strength;
} bm3dornl_config;

#define BM3DORNL_CONFIG_V1_SIZE (offsetof(bm3dornl_config, filter_strength) + sizeof(double))

/* Frozen by-value ABI 1 layout. Strides count elements. Columns are contiguous. */
typedef struct {
    size_t planes;
    size_t rows;
    size_t cols;
    size_t input_row_stride;
    size_t input_plane_stride;
    size_t output_row_stride;
    size_t output_plane_stride;
} bm3dornl_layout;

/* Called synchronously at zero and after each plane. Return nonzero to cancel before the next plane. */
typedef int32_t (*bm3dornl_progress)(size_t completed, size_t total, void *user);

uint32_t bm3dornl_abi_version(void);

/* Both strings are immutable and owned by the library. */
const char *bm3dornl_version(void);
const char *bm3dornl_status_string(int32_t status);
int32_t bm3dornl_config_init(bm3dornl_config *config, size_t size, uint32_t mode);

/* Borrow aligned, disjoint buffers for the call. In-place use requires matching active strides.
   The callback and user pointer may be NULL. Callbacks must not throw or access the buffers. */
int32_t bm3dornl_image_f32(const bm3dornl_config *config, bm3dornl_layout layout,
                           const float *input, float *output, bm3dornl_progress progress, void *user);
int32_t bm3dornl_image_f64(const bm3dornl_config *config, bm3dornl_layout layout,
                           const double *input, double *output, bm3dornl_progress progress, void *user);
int32_t bm3dornl_stack_f32(const bm3dornl_config *config, bm3dornl_layout layout,
                           const float *input, float *output, bm3dornl_progress progress, void *user);
int32_t bm3dornl_stack_f64(const bm3dornl_config *config, bm3dornl_layout layout,
                           const double *input, double *output, bm3dornl_progress progress, void *user);

#ifdef __cplusplus
}
#endif
#endif
