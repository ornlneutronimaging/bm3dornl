#include <bm3dornl.h>

static int32_t cancel(size_t completed, size_t total, void *user) {
    return completed == 0 && total == 1 && user != NULL;
}

int check_header(void) {
    bm3dornl_config cfg;
    bm3dornl_layout layout = {1, 8, 8, 8, 0, 8, 0};
    double input[64] = {0};
    double output[64] = {0};
    if (bm3dornl_abi_version() != BM3DORNL_ABI_VERSION) return 1;
    if (bm3dornl_config_init(&cfg, BM3DORNL_CONFIG_V1_SIZE, BM3DORNL_GENERIC) != BM3DORNL_OK)
        return 1;
    return bm3dornl_stack_f64(&cfg, layout, input, output, cancel, &cfg) != BM3DORNL_CANCELLED;
}
