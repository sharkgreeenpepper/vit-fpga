/*
 * Bare-metal Vitis ARM Cortex-A9 driver & verification harness for gemm_soc_p64 / gemm_soc.
 * Target hardware platform: build/gemm_soc_p64/gemm_soc_p64.xsa (S_AXI_CTRL @ 0x43C00000).
 * Target board: ALINX AX7Z035B V2.0 (XC7Z035-2FFG676I / xc7z035ffg676-2 confirmed per manual).
 * Ready to compile in Vitis once board DDR3/XDC presets and bitstream are finalized.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "xil_io.h"
#include "xil_cache.h"

#define GEMM_BASE_ADDR  0x43C00000U
#define REG_CTRL        0x00U
#define REG_STATUS      0x04U
#define REG_DIM_M       0x08U
#define REG_DIM_K       0x0CU
#define REG_DIM_N       0x10U
#define REG_TILE_CFG    0x14U
#define REG_A_BASE      0x18U
#define REG_B_BASE      0x1CU
#define REG_C_BASE      0x20U
#define REG_CYCLES_LO   0x24U
#define REG_CYCLES_HI   0x28U
#define REG_LOAD_LO     0x2CU
#define REG_COMP_LO     0x30U
#define REG_OVERLAP_LO  0x34U
#define REG_BYTES_A_LO  0x38U
#define REG_BYTES_B_LO  0x3CU

typedef struct {
    uint64_t cycles;
    uint32_t load_cycles;
    uint32_t comp_cycles;
    uint32_t overlap_cycles;
    uint32_t bytes_a;
    uint32_t bytes_b;
    uint32_t error;
} gemm_perf_t;

static inline int8_t det_a(uint32_t idx) { return (int8_t)(((idx * 17U) % 256U) - 128); }
static inline int8_t det_b(uint32_t idx) { return (int8_t)(((idx * 29U) % 256U) - 128); }

int gemm_run_hw(const int8_t *A, const int8_t *B, int32_t *C,
                uint16_t M, uint16_t K, uint16_t N,
                uint8_t tm, uint8_t tk, uint8_t tn,
                gemm_perf_t *perf)
{
    uint32_t a_bytes = (uint32_t)M * (uint32_t)K;
    uint32_t b_bytes = (uint32_t)K * (uint32_t)N;
    uint32_t c_bytes = (uint32_t)M * (uint32_t)N * sizeof(int32_t);

    /* Ensure A/B are flushed from ARM D-cache to DDR3 before PL HP0 reads them */
    Xil_DCacheFlushRange((UINTPTR)A, a_bytes);
    Xil_DCacheFlushRange((UINTPTR)B, b_bytes);
    Xil_DCacheInvalidateRange((UINTPTR)C, c_bytes);

    Xil_Out32(GEMM_BASE_ADDR + REG_DIM_M, M);
    Xil_Out32(GEMM_BASE_ADDR + REG_DIM_K, K);
    Xil_Out32(GEMM_BASE_ADDR + REG_DIM_N, N);
    Xil_Out32(GEMM_BASE_ADDR + REG_TILE_CFG, ((uint32_t)tn << 16) | ((uint32_t)tk << 8) | tm);
    Xil_Out32(GEMM_BASE_ADDR + REG_A_BASE, (uint32_t)(UINTPTR)A);
    Xil_Out32(GEMM_BASE_ADDR + REG_B_BASE, (uint32_t)(UINTPTR)B);
    Xil_Out32(GEMM_BASE_ADDR + REG_C_BASE, (uint32_t)(UINTPTR)C);

    /* Start accelerator */
    Xil_Out32(GEMM_BASE_ADDR + REG_CTRL, 0x1U);

    uint32_t st = 0;
    do {
        st = Xil_In32(GEMM_BASE_ADDR + REG_STATUS);
    } while ((st & 0x2U) == 0U);

    /* Invalidate ARM D-cache for C before CPU reads hardware output */
    Xil_DCacheInvalidateRange((UINTPTR)C, c_bytes);

    if (perf) {
        uint64_t lo = Xil_In32(GEMM_BASE_ADDR + REG_CYCLES_LO);
        uint64_t hi = Xil_In32(GEMM_BASE_ADDR + REG_CYCLES_HI);
        perf->cycles         = (hi << 32) | lo;
        perf->load_cycles    = Xil_In32(GEMM_BASE_ADDR + REG_LOAD_LO);
        perf->comp_cycles    = Xil_In32(GEMM_BASE_ADDR + REG_COMP_LO);
        perf->overlap_cycles = Xil_In32(GEMM_BASE_ADDR + REG_OVERLAP_LO);
        perf->bytes_a        = Xil_In32(GEMM_BASE_ADDR + REG_BYTES_A_LO);
        perf->bytes_b        = Xil_In32(GEMM_BASE_ADDR + REG_BYTES_B_LO);
        perf->error          = (st >> 2) & 0x1U;
    }
    return (st & 0x4U) ? -1 : 0;
}

static int verify_case(uint16_t M, uint16_t K, uint16_t N, uint8_t tm, uint8_t tk, uint8_t tn, const char *tag)
{
    int8_t  *A = (int8_t *)malloc((size_t)M * K);
    int8_t  *B = (int8_t *)malloc((size_t)K * N);
    int32_t *C = (int32_t *)malloc((size_t)M * N * sizeof(int32_t));
    if (!A || !B || !C) { printf("[%s] malloc failed\r\n", tag); return -1; }

    for (uint32_t i = 0; i < (uint32_t)M * K; ++i) A[i] = det_a(i);
    for (uint32_t i = 0; i < (uint32_t)K * N; ++i) B[i] = det_b(i);

    gemm_perf_t perf;
    int rc = gemm_run_hw(A, B, C, M, K, N, tm, tk, tn, &perf);
    if (rc != 0) { printf("[%s] HW error\r\n", tag); goto done; }

    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            int64_t acc = 0;
            for (uint32_t k = 0; k < K; ++k) acc += (int64_t)A[r * K + k] * (int64_t)B[k * N + c];
            if (C[r * N + c] != (int32_t)acc) {
                printf("[%s] Mismatch (%lu,%lu): got=%ld exp=%lld\r\n",
                       tag, (unsigned long)r, (unsigned long)c, (long)C[r * N + c], (long long)acc);
                rc = -2;
                goto done;
            }
        }
    }
    printf("[PASS] %s (%ux%ux%u, T=%ux%ux%u): cycles=%llu load=%lu comp=%lu overlap=%lu\r\n",
           tag, M, K, N, tm, tk, tn,
           (unsigned long long)perf.cycles,
           (unsigned long)perf.load_cycles,
           (unsigned long)perf.comp_cycles,
           (unsigned long)perf.overlap_cycles);
done:
    free(A); free(B); free(C);
    return rc;
}

int main(void)
{
    printf("=== Zynq-7035B gemm_soc_p64 Board Verification ===\r\n");
    if (verify_case(17,  33,   19, 16, 16, 16, "tail_17x33x19") != 0) return -1;
    if (verify_case(1,  192, 1000,  1, 32, 64, "deit_cls_head") != 0) return -1;
    if (verify_case(197, 64,  197, 32, 32, 64, "deit_attn_qk")  != 0) return -1;
    if (verify_case(197, 197,  64, 32, 32, 64, "deit_attn_av")  != 0) return -1;
    printf("ALL_BOARD_TESTS_PASS\r\n");
    return 0;
}
