/*
 * Full 12-Layer DeiT-Tiny (224x224, patch=16, batch=1) Bare-Metal Inference Engine
 * Orchestrating PL GEMM (P=64 @ HP0) + PL SFU (GELU/Softmax/LayerNorm @ HP1).
 * Note: Define -DVIT_SYNTAX_CHECK when syntax-checking with host gcc without Vitis BSP.
 */
#include "vit_deit_runtime.h"
#include "vit_model_layout.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#ifdef VIT_SYNTAX_CHECK
static volatile uint32_t g_dummy_reg = 0;
static inline void Xil_Out32(uintptr_t addr, uint32_t val) { (void)addr; g_dummy_reg = val; }
static inline uint32_t Xil_In32(uintptr_t addr) { (void)addr; return 0x2U; }
static inline void Xil_DCacheFlushRange(uintptr_t addr, uint32_t len) { (void)addr; (void)len; }
static inline void Xil_DCacheInvalidateRange(uintptr_t addr, uint32_t len) { (void)addr; (void)len; }
#else
#include "xil_io.h"
#include "xil_cache.h"
#endif

static inline int8_t clamp_i8(float v)
{
    int32_t iv = (int32_t)lroundf(v);
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return (int8_t)iv;
}

static inline int16_t float_to_q78(float v)
{
    int32_t q = (int32_t)lroundf(v * 256.0f);
    if (q > 32767) q = 32767;
    if (q < -32768) q = -32768;
    return (int16_t)q;
}

static float quantize_sym_i8(const float *src, int8_t *dst, uint32_t n)
{
    float amax = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    float scale = (amax > 1e-12f) ? (amax / 127.0f) : (1.0f / 127.0f);
    float inv_s = 1.0f / scale;
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = clamp_i8(src[i] * inv_s);
    }
    return scale;
}

static int hw_gemm_dispatch(const int8_t *a_ddr, const int8_t *b_ddr, int32_t *c_ddr,
                            uint16_t M, uint16_t K, uint16_t N,
                            uint8_t tm, uint8_t tk, uint8_t tn,
                            int flush_b, vit_infer_stats_t *st)
{
    uint32_t a_bytes = (uint32_t)M * (uint32_t)K;
    uint32_t b_bytes = (uint32_t)K * (uint32_t)N;
    uint32_t c_bytes = (uint32_t)M * (uint32_t)N * sizeof(int32_t);
    uint8_t eff_tm = (M < tm) ? (uint8_t)M : tm;

    Xil_DCacheFlushRange((uintptr_t)a_ddr, a_bytes);
    if (flush_b) Xil_DCacheFlushRange((uintptr_t)b_ddr, b_bytes);
    Xil_DCacheInvalidateRange((uintptr_t)c_ddr, c_bytes);

    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_DIM_M, M);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_DIM_K, K);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_DIM_N, N);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_TILE_CFG, ((uint32_t)tn << 16) | ((uint32_t)tk << 8) | eff_tm);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_A_BASE, (uint32_t)(uintptr_t)a_ddr);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_B_BASE, (uint32_t)(uintptr_t)b_ddr);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_C_BASE, (uint32_t)(uintptr_t)c_ddr);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_CTRL, 0x1U);

    uint32_t status = 0;
    do {
        status = Xil_In32(GEMM_BASE_ADDR + REG_GEMM_STATUS);
    } while ((status & 0x2U) == 0U);

    Xil_DCacheInvalidateRange((uintptr_t)c_ddr, c_bytes);

    if (st) {
        uint64_t lo = Xil_In32(GEMM_BASE_ADDR + REG_GEMM_CYCLES_LO);
        uint64_t hi = Xil_In32(GEMM_BASE_ADDR + REG_GEMM_CYCLES_HI);
        st->gemm_cycles_total += (hi << 32) | lo;
        st->gemm_bytes_total  += Xil_In32(GEMM_BASE_ADDR + REG_GEMM_BYTES_A)
                               + Xil_In32(GEMM_BASE_ADDR + REG_GEMM_BYTES_B);
        st->gemm_calls++;
    }
    return (status & 0x4U) ? -1 : 0;
}

static int hw_sfu_dispatch(uint32_t mode, const int16_t *in_ddr, uint16_t *out_ddr,
                           const int16_t *gamma_ddr, const int16_t *beta_ddr,
                           uint16_t vec_len, uint16_t num_rows, vit_infer_stats_t *st)
{
    uint32_t total_bytes = (uint32_t)vec_len * (uint32_t)num_rows * sizeof(uint16_t);
    Xil_DCacheFlushRange((uintptr_t)in_ddr, total_bytes);
    Xil_DCacheInvalidateRange((uintptr_t)out_ddr, total_bytes);

    Xil_Out32(SFU_BASE_ADDR + REG_SFU_MODE, mode);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_VEC_LEN, vec_len);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_NUM_ROWS, num_rows);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_IN_BASE, (uint32_t)(uintptr_t)in_ddr);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_OUT_BASE, (uint32_t)(uintptr_t)out_ddr);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_GAMMA, gamma_ddr ? (uint32_t)(uintptr_t)gamma_ddr : 0U);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_BETA, beta_ddr ? (uint32_t)(uintptr_t)beta_ddr : 0U);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_CTRL, 0x1U);

    uint32_t status = 0;
    do {
        status = Xil_In32(SFU_BASE_ADDR + REG_SFU_STATUS);
    } while ((status & 0x2U) == 0U);

    Xil_DCacheInvalidateRange((uintptr_t)out_ddr, total_bytes);

    if (st) {
        uint64_t lo = Xil_In32(SFU_BASE_ADDR + REG_SFU_CYC_LO);
        uint64_t hi = Xil_In32(SFU_BASE_ADDR + REG_SFU_CYC_HI);
        st->sfu_cycles_total += (hi << 32) | lo;
        st->sfu_elems_total  += Xil_In32(SFU_BASE_ADDR + REG_SFU_ELEMS);
        st->sfu_calls++;
    }
    return (status & 0x4U) ? -1 : 0;
}

static int run_linear_gemm(vit_runtime_ctx_t *ctx, const float *in_fp,
                           uint32_t off_wq, uint32_t off_ws, uint32_t off_b,
                           uint16_t M, uint16_t K, uint16_t N,
                           float *out_fp, int accumulate_residual, vit_infer_stats_t *st)
{
    int8_t *qa = (int8_t *)ctx->scratch_a;
    const int8_t *wq = (const int8_t *)(ctx->weights_ddr + off_wq);
    const float *ws = (const float *)(ctx->weights_ddr + off_ws);
    const float *bias = (const float *)(ctx->weights_ddr + off_b);

    float sa = quantize_sym_i8(in_fp, qa, (uint32_t)M * (uint32_t)K);
    if (hw_gemm_dispatch(qa, wq, ctx->scratch_c, M, K, N,
                         ctx->tile_tm, ctx->tile_tk, ctx->tile_tn, 0, st) != 0) {
        return -1;
    }

    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            float val = (float)ctx->scratch_c[r * N + c] * sa * ws[c] + bias[c];
            if (accumulate_residual) out_fp[r * N + c] += val;
            else out_fp[r * N + c] = val;
        }
    }
    return 0;
}

static int run_hw_layernorm(vit_runtime_ctx_t *ctx, const float *in_fp,
                            uint32_t off_g, uint32_t off_b,
                            uint16_t rows, uint16_t cols,
                            float *out_fp, vit_infer_stats_t *st)
{
    uint32_t total = (uint32_t)rows * (uint32_t)cols;
    for (uint32_t i = 0; i < total; ++i) ctx->sfu_in[i] = float_to_q78(in_fp[i]);

    const int16_t *g = (const int16_t *)(ctx->weights_ddr + off_g);
    const int16_t *b = (const int16_t *)(ctx->weights_ddr + off_b);
    if (hw_sfu_dispatch(SFU_MODE_LN, ctx->sfu_in, ctx->sfu_out, g, b, cols, rows, st) != 0) {
        return -1;
    }
    for (uint32_t i = 0; i < total; ++i) out_fp[i] = (float)((int16_t)ctx->sfu_out[i]) / 256.0f;
    return 0;
}

int vit_deit_tiny_infer(vit_runtime_ctx_t *ctx, const float *img_patches_196x768,
                        vit_infer_stats_t *stats)
{
    if (!ctx || !img_patches_196x768) return -1;
    if (stats) memset(stats, 0, sizeof(*stats));

    /* Precondition: flush static weight DDR image once before inference */
    Xil_DCacheFlushRange((uintptr_t)ctx->weights_ddr, VIT_WEIGHTS_TOTAL_BYTES);

    /* 1. Patch Embedding: (196 x 768) * (768 x 192) -> x_buf[1..196] */
    if (run_linear_gemm(ctx, img_patches_196x768,
                        VIT_OFF_PATCH_W_Q, VIT_OFF_PATCH_W_SCALE, VIT_OFF_PATCH_B,
                        196, 768, 192, ctx->x_buf + 192, 0, stats) != 0) {
        return -2;
    }
    const float *cls_tok = (const float *)(ctx->weights_ddr + VIT_OFF_CLS_TOKEN);
    const float *pos_emb = (const float *)(ctx->weights_ddr + VIT_OFF_POS_EMBED);
    memcpy(ctx->x_buf, cls_tok, 192U * sizeof(float));
    for (uint32_t i = 0; i < 197U * 192U; ++i) ctx->x_buf[i] += pos_emb[i];

    /* 2. 12 Transformer Blocks */
    for (uint32_t l = 0; l < 12U; ++l) {
        const vit_block_offsets_t *blk = &VIT_BLOCK_OFFSETS[l];

        /* LN1 -> QKV */
        if (run_hw_layernorm(ctx, ctx->x_buf, blk->ln1_g, blk->ln1_b, 197, 192, ctx->mlp_buf, stats) != 0) return -3;
        if (run_linear_gemm(ctx, ctx->mlp_buf, blk->qkv_w_q, blk->qkv_w_scale, blk->qkv_b,
                            197, 192, 576, ctx->qkv_buf, 0, stats) != 0) return -4;

        /* 3-Head Multi-Head Self-Attention */
        for (uint32_t h = 0; h < 3U; ++h) {
            /* Reuse ctx->mlp_buf (>= 197 * 768 floats) as staging workspace to avoid large stack arrays */
            float *head_tmp = ctx->mlp_buf;

            /* Extract Q_h (197x64) -> quantize to scratch_a */
            for (uint32_t r = 0; r < 197U; ++r) {
                const float *row_qkv = ctx->qkv_buf + r * 576U;
                for (uint32_t d = 0; d < 64U; ++d) {
                    head_tmp[r * 64U + d] = row_qkv[h * 64U + d];
                }
            }
            float sq = quantize_sym_i8(head_tmp, (int8_t *)ctx->scratch_a, 197U * 64U);

            /* Extract K_h^T (64x197) -> quantize to scratch_b */
            for (uint32_t r = 0; r < 197U; ++r) {
                const float *row_qkv = ctx->qkv_buf + r * 576U;
                for (uint32_t d = 0; d < 64U; ++d) {
                    head_tmp[d * 197U + r] = row_qkv[192U + h * 64U + d];
                }
            }
            float sk = quantize_sym_i8(head_tmp, (int8_t *)ctx->scratch_b, 64U * 197U);
            if (hw_gemm_dispatch((int8_t *)ctx->scratch_a, (int8_t *)ctx->scratch_b, ctx->scratch_c,
                                 197, 64, 197, ctx->tile_tm, ctx->tile_tk, ctx->tile_tn, 1, stats) != 0) {
                return -5;
            }
            float scale_qk = sq * sk * (1.0f / 8.0f); /* 1 / sqrt(64) */
            for (uint32_t i = 0; i < 197U * 197U; ++i) {
                ctx->sfu_in[i] = float_to_q78((float)ctx->scratch_c[i] * scale_qk);
            }

            /* Hardware Softmax (197 x 197) -> UQ0.15 */
            if (hw_sfu_dispatch(SFU_MODE_SOFTMAX, ctx->sfu_in, ctx->sfu_out, NULL, NULL, 197, 197, stats) != 0) {
                return -6;
            }
            for (uint32_t i = 0; i < 197U * 197U; ++i) {
                ctx->mlp_buf[i] = (float)ctx->sfu_out[i] / 32768.0f;
            }

            /* Quantize Attention probs into scratch_a before reusing ctx->mlp_buf for V_h */
            float sp = quantize_sym_i8(ctx->mlp_buf, (int8_t *)ctx->scratch_a, 197U * 197U);

            /* Extract V_h (197x64) -> quantize to scratch_b */
            for (uint32_t r = 0; r < 197U; ++r) {
                const float *row_qkv = ctx->qkv_buf + r * 576U;
                for (uint32_t d = 0; d < 64U; ++d) {
                    head_tmp[r * 64U + d] = row_qkv[384U + h * 64U + d];
                }
            }
            float sv = quantize_sym_i8(head_tmp, (int8_t *)ctx->scratch_b, 197U * 64U);
            if (hw_gemm_dispatch((int8_t *)ctx->scratch_a, (int8_t *)ctx->scratch_b, ctx->scratch_c,
                                 197, 197, 64, ctx->tile_tm, ctx->tile_tk, ctx->tile_tn, 1, stats) != 0) {
                return -7;
            }
            float scale_av = sp * sv;
            for (uint32_t r = 0; r < 197U; ++r) {
                for (uint32_t d = 0; d < 64U; ++d) {
                    ctx->attn_buf[r * 192U + h * 64U + d] = (float)ctx->scratch_c[r * 64U + d] * scale_av;
                }
            }
        }

        /* Proj + Residual */
        if (run_linear_gemm(ctx, ctx->attn_buf, blk->proj_w_q, blk->proj_w_scale, blk->proj_b,
                            197, 192, 192, ctx->x_buf, 1, stats) != 0) return -8;

        /* LN2 -> FC1 -> Hardware GELU -> FC2 + Residual */
        if (run_hw_layernorm(ctx, ctx->x_buf, blk->ln2_g, blk->ln2_b, 197, 192, ctx->attn_buf, stats) != 0) return -9;
        if (run_linear_gemm(ctx, ctx->attn_buf, blk->fc1_w_q, blk->fc1_w_scale, blk->fc1_b,
                            197, 192, 768, ctx->mlp_buf, 0, stats) != 0) return -10;

        for (uint32_t i = 0; i < 197U * 768U; ++i) ctx->sfu_in[i] = float_to_q78(ctx->mlp_buf[i]);
        if (hw_sfu_dispatch(SFU_MODE_GELU, ctx->sfu_in, ctx->sfu_out, NULL, NULL, 768, 197, stats) != 0) return -11;
        for (uint32_t i = 0; i < 197U * 768U; ++i) ctx->mlp_buf[i] = (float)((int16_t)ctx->sfu_out[i]) / 256.0f;

        if (run_linear_gemm(ctx, ctx->mlp_buf, blk->fc2_w_q, blk->fc2_w_scale, blk->fc2_b,
                            197, 768, 192, ctx->x_buf, 1, stats) != 0) return -12;
    }

    /* 3. Final LayerNorm & Classification Head (1 x 192) * (192 x 1000) */
    if (run_hw_layernorm(ctx, ctx->x_buf, VIT_OFF_NORM_G, VIT_OFF_NORM_B, 197, 192, ctx->attn_buf, stats) != 0) {
        return -13;
    }
    if (run_linear_gemm(ctx, ctx->attn_buf, VIT_OFF_HEAD_W_Q, VIT_OFF_HEAD_W_SCALE, VIT_OFF_HEAD_B,
                        1, 192, 1000, ctx->logits, 0, stats) != 0) {
        return -14;
    }

    if (stats) {
        int32_t best_idx = 0;
        float best_val = ctx->logits[0];
        for (int32_t i = 1; i < 1000; ++i) {
            if (ctx->logits[i] > best_val) { best_val = ctx->logits[i]; best_idx = i; }
        }
        stats->pred_class = best_idx;
        stats->pred_score = best_val;
    }
    return 0;
}
