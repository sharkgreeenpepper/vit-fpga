/*
 * End-to-end 12-layer DeiT-Tiny (224x224, patch=16, batch=1) Bare-Metal Inference Runtime
 * for vit_soc_v5 (PS7 + GEMM Burst @ 0x43C00000/HP0 + Fixed-Point SFU @ 0x43C10000/HP1).
 * Target board: ALINX AX7Z035B V2.0 (XC7Z035-2FFG676I / xc7z035ffg676-2).
 */
#ifndef VIT_DEIT_RUNTIME_H
#define VIT_DEIT_RUNTIME_H

#include <stdint.h>

#define GEMM_BASE_ADDR   0x43C00000U
#define SFU_BASE_ADDR    0x43C10000U

/* GEMM AXI4-Lite registers */
#define REG_GEMM_CTRL       0x00U
#define REG_GEMM_STATUS     0x04U
#define REG_GEMM_DIM_M      0x08U
#define REG_GEMM_DIM_K      0x0CU
#define REG_GEMM_DIM_N      0x10U
#define REG_GEMM_TILE_CFG   0x14U
#define REG_GEMM_A_BASE     0x18U
#define REG_GEMM_B_BASE     0x1CU
#define REG_GEMM_C_BASE     0x20U
#define REG_GEMM_CYCLES_LO  0x24U
#define REG_GEMM_CYCLES_HI  0x28U
#define REG_GEMM_LOAD_LO    0x2CU
#define REG_GEMM_COMP_LO    0x30U
#define REG_GEMM_OVERLAP_LO 0x34U
#define REG_GEMM_BYTES_A    0x38U
#define REG_GEMM_BYTES_B    0x3CU

#define REG_FUSE_MODE       0x40U
#define REG_RQ_MULT         0x44U
#define REG_RQ_SHIFT        0x48U
#define REG_FUSE_ELEMS      0x4CU

/* SFU AXI4-Lite registers */
#define SFU_MODE_GELU       0U
#define SFU_MODE_SOFTMAX    1U
#define SFU_MODE_LN         2U

#define REG_SFU_CTRL        0x00U
#define REG_SFU_STATUS      0x04U
#define REG_SFU_MODE        0x08U
#define REG_SFU_VEC_LEN     0x0CU
#define REG_SFU_NUM_ROWS    0x10U
#define REG_SFU_IN_BASE     0x14U
#define REG_SFU_OUT_BASE    0x18U
#define REG_SFU_GAMMA       0x1CU
#define REG_SFU_BETA        0x20U
#define REG_SFU_CYC_LO      0x24U
#define REG_SFU_CYC_HI      0x28U
#define REG_SFU_ELEMS       0x2CU

typedef struct {
    uint64_t gemm_cycles_total;
    uint64_t gemm_bytes_total;
    uint64_t sfu_cycles_total;
    uint64_t sfu_elems_total;
    uint64_t t_e2e, t_pl_gemm, t_pl_sfu, t_arm_post_quant, t_cache_maint;
    uint32_t gemm_calls;
    uint32_t sfu_calls;
    int32_t  pred_class;
    float    pred_score;
} vit_infer_stats_t;

typedef struct {
    const uint8_t *weights_ddr;   /* Loaded deit_tiny_weights.bin base */
    uint8_t       *scratch_a;     /* >= 197 * 768 bytes */
    uint8_t       *scratch_b;     /* >= 224 * 768 bytes (including FC1 bias rows) */
    int32_t       *scratch_c;     /* >= 197 * 768 * 4 bytes */
    int16_t       *sfu_in;        /* >= 197 * 768 * 2 bytes (Q7.8) */
    uint16_t      *sfu_out;       /* >= 197 * 768 * 2 bytes (Q7.8 or UQ0.15) */
    float         *x_buf;         /* >= 197 * 768 floats */
    float         *qkv_buf;       /* >= 197 * 576 floats */
    float         *attn_buf;      /* >= 197 * 192 floats */
    float         *mlp_buf;       /* >= 197 * 768 floats */
    float         *logits;        /* 1000 floats */
    uint8_t        tile_tm;       /* e.g. 32 or 64 */
    uint8_t        tile_tk;       /* e.g. 32 */
    uint8_t        tile_tn;       /* 128 */
    uint8_t        fused;         /* 1 requires shared FC1 weight scale */
} vit_runtime_ctx_t;

int vit_deit_tiny_infer(vit_runtime_ctx_t *ctx, const float *img_patches_196x768,
                        vit_infer_stats_t *stats);

#endif /* VIT_DEIT_RUNTIME_H */
