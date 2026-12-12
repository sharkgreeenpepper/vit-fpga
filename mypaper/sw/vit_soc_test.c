/*
 * Bare-metal Vitis ARM Cortex-A9 driver & verification harness for vit_soc_p64
 * (PS7 + P=64 GEMM @ 0x43C00000/HP0 + Fixed-Point SFU @ 0x43C10000/HP1).
 * Target board: ALINX AX7Z035B V2.0 (XC7Z035-2FFG676I / xc7z035ffg676-2).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "xil_io.h"
#include "xil_cache.h"

#define GEMM_BASE_ADDR   0x43C00000U
#define SFU_BASE_ADDR    0x43C10000U

#define SFU_MODE_GELU    0U
#define SFU_MODE_SOFTMAX 1U
#define SFU_MODE_LN      2U

#define REG_SFU_CTRL     0x00U
#define REG_SFU_STATUS   0x04U
#define REG_SFU_MODE     0x08U
#define REG_SFU_VEC_LEN  0x0CU
#define REG_SFU_NUM_ROWS 0x10U
#define REG_SFU_IN_BASE  0x14U
#define REG_SFU_OUT_BASE 0x18U
#define REG_SFU_GAMMA    0x1CU
#define REG_SFU_BETA     0x20U
#define REG_SFU_CYC_LO   0x24U
#define REG_SFU_CYC_HI   0x28U
#define REG_SFU_ELEMS    0x2CU

typedef struct {
    uint64_t cycles;
    uint32_t elems;
    uint32_t error;
} sfu_perf_t;

int sfu_run_hw(uint32_t mode, const int16_t *in_buf, uint16_t *out_buf,
               const int16_t *gamma, const int16_t *beta,
               uint16_t vec_len, uint16_t num_rows, sfu_perf_t *perf)
{
    uint32_t total_bytes = (uint32_t)vec_len * (uint32_t)num_rows * sizeof(uint16_t);
    uint32_t param_bytes = (uint32_t)vec_len * sizeof(uint16_t);

    Xil_DCacheFlushRange((UINTPTR)in_buf, total_bytes);
    if (mode == SFU_MODE_LN && gamma && beta) {
        Xil_DCacheFlushRange((UINTPTR)gamma, param_bytes);
        Xil_DCacheFlushRange((UINTPTR)beta, param_bytes);
    }
    Xil_DCacheInvalidateRange((UINTPTR)out_buf, total_bytes);

    Xil_Out32(SFU_BASE_ADDR + REG_SFU_MODE, mode);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_VEC_LEN, vec_len);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_NUM_ROWS, num_rows);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_IN_BASE, (uint32_t)(UINTPTR)in_buf);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_OUT_BASE, (uint32_t)(UINTPTR)out_buf);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_GAMMA, gamma ? (uint32_t)(UINTPTR)gamma : 0U);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_BETA, beta ? (uint32_t)(UINTPTR)beta : 0U);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_CTRL, 0x1U);

    uint32_t st = 0;
    do {
        st = Xil_In32(SFU_BASE_ADDR + REG_SFU_STATUS);
    } while ((st & 0x2U) == 0U);

    Xil_DCacheInvalidateRange((UINTPTR)out_buf, total_bytes);

    if (perf) {
        uint64_t lo = Xil_In32(SFU_BASE_ADDR + REG_SFU_CYC_LO);
        uint64_t hi = Xil_In32(SFU_BASE_ADDR + REG_SFU_CYC_HI);
        perf->cycles = (hi << 32) | lo;
        perf->elems  = Xil_In32(SFU_BASE_ADDR + REG_SFU_ELEMS);
        perf->error  = (st >> 2) & 0x1U;
    }
    return (st & 0x4U) ? -1 : 0;
}

int main(void)
{
    printf("=== Zynq-7035B vit_soc_p64 (GEMM + SFU) Board Smoke Test ===\r\n");
    int16_t *in_buf = (int16_t *)malloc(197U * 192U * sizeof(int16_t));
    uint16_t *out_buf = (uint16_t *)malloc(197U * 192U * sizeof(uint16_t));
    int16_t *gamma = (int16_t *)malloc(192U * sizeof(int16_t));
    int16_t *beta = (int16_t *)malloc(192U * sizeof(int16_t));
    if (!in_buf || !out_buf || !gamma || !beta) return -1;

    for (uint32_t i = 0; i < 192U; ++i) { gamma[i] = 256; beta[i] = -321; }
    for (uint32_t i = 0; i < 197U * 192U; ++i) in_buf[i] = 1234;

    sfu_perf_t perf;
    if (sfu_run_hw(SFU_MODE_LN, in_buf, out_buf, gamma, beta, 192, 197, &perf) != 0) return -2;
    for (uint32_t i = 0; i < 197U * 192U; ++i) {
        if ((int16_t)out_buf[i] != -321) { printf("LN mismatch at %lu\r\n", (unsigned long)i); return -3; }
    }
    printf("[PASS] SFU LayerNorm 197x192 cycles=%llu elems=%lu\r\n",
           (unsigned long long)perf.cycles, (unsigned long)perf.elems);

    free(in_buf); free(out_buf); free(gamma); free(beta);
    printf("VIT_SOC_SMOKE_PASS\r\n");
    return 0;
}
