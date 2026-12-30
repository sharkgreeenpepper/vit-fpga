/*
 * Full 12-Layer DeiT-Tiny (224x224, patch=16, batch=1) Bare-Metal Inference Engine
 * Orchestrating PL GEMM (P=128 @ HP0/HP2) + PL SFU (GELU/Softmax/LayerNorm @ HP1).
 * Note: Define -DVIT_SYNTAX_CHECK when syntax-checking with host gcc without Vitis BSP.
 */
#include "vit_deit_runtime.h"
#include "vit_model_layout.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#ifdef VIT_SYNTAX_CHECK
static volatile uint32_t g_dummy_reg = 0;
static inline void Xil_Out32(uintptr_t addr, uint32_t val) { (void)addr; g_dummy_reg = val; }
static inline uint32_t Xil_In32(uintptr_t addr) { (void)addr; return 0x2U; }
static inline void cache_range(uintptr_t p, uint32_t n, int clean) { (void)p; (void)n; (void)clean; }
static inline uint64_t ticks(void) { return 0; }
#else
#include "arm_hal.h"
#endif

static int wait_done(uintptr_t base, uint64_t start)
{
    for (;;) {
        uint32_t status = Xil_In32(base + 4);
        if (status & 4U) return -1;
        if ((status & 3U) == 2U) return 0;
        if (ticks() - start > 666666666ULL) return -1;
    }
}

static inline int8_t clamp_i8(float v)
{
    int32_t iv = (int32_t)(v + (v < 0 ? -0.5f : 0.5f));
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return (int8_t)iv;
}

static inline int16_t float_to_q78(float v)
{
    int32_t q = (int32_t)(v * 256.0f + (v < 0 ? -0.5f : 0.5f));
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

static int hw_gemm_dispatch(const int8_t *a_ddr, const int8_t *b_ddr, void *c_ddr,
                            uint16_t M, uint16_t K, uint16_t N,
                            uint8_t tm, uint8_t tk, uint8_t tn,
                            int flush_b, unsigned mode, float scale, vit_infer_stats_t *st)
{
    uint32_t a_bytes = (uint32_t)M * (uint32_t)K;
    uint32_t b_bytes = (uint32_t)K * (uint32_t)N;
    uint32_t c_bytes = (uint32_t)M * (uint32_t)N * (mode ? 2U : 4U);
    uint8_t eff_tm = (M < tm) ? (uint8_t)M : tm;

    uint64_t t = ticks();
    cache_range((uintptr_t)a_ddr, a_bytes, 1);
    if (flush_b) cache_range((uintptr_t)b_ddr, b_bytes, 1);
    cache_range((uintptr_t)c_ddr, c_bytes, 0);
    st->t_cache_maint += ticks() - t;
    uint32_t mult = 0, shift = 30;
    if (mode) {
        float factor = scale * 256.0f;
        if (!(factor > 0 && factor < 65536)) return -1;
        while (factor >= 1.0f) { factor *= 0.5f; --shift; }
        mult = (uint32_t)(factor * (1U << 30) + 0.5f);
        if (!mult) return -1;
    }
    t = ticks();
    Xil_Out32(GEMM_BASE_ADDR + REG_FUSE_MODE, mode);
    Xil_Out32(GEMM_BASE_ADDR + REG_RQ_MULT, mult);
    Xil_Out32(GEMM_BASE_ADDR + REG_RQ_SHIFT, shift);

    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_DIM_M, M);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_DIM_K, K);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_DIM_N, N);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_TILE_CFG, ((uint32_t)tn << 16) | ((uint32_t)tk << 8) | eff_tm);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_A_BASE, (uint32_t)(uintptr_t)a_ddr);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_B_BASE, (uint32_t)(uintptr_t)b_ddr);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_C_BASE, (uint32_t)(uintptr_t)c_ddr);
    Xil_Out32(GEMM_BASE_ADDR + REG_GEMM_CTRL, 0x1U);

    if (wait_done(GEMM_BASE_ADDR, t)) return -1;
    st->t_pl_gemm += ticks() - t;
#ifndef VIT_SYNTAX_CHECK
    if (mode && Xil_In32(GEMM_BASE_ADDR + REG_FUSE_ELEMS) != (uint32_t)M*N) return -1;
#endif
    t = ticks();
    cache_range((uintptr_t)c_ddr, c_bytes, 0);
    st->t_cache_maint += ticks() - t;

    {
        uint64_t lo = Xil_In32(GEMM_BASE_ADDR + REG_GEMM_CYCLES_LO);
        uint64_t hi = Xil_In32(GEMM_BASE_ADDR + REG_GEMM_CYCLES_HI);
        st->gemm_cycles_total += (hi << 32) | lo;
        st->gemm_bytes_total  += Xil_In32(GEMM_BASE_ADDR + REG_GEMM_BYTES_A)
                               + Xil_In32(GEMM_BASE_ADDR + REG_GEMM_BYTES_B);
        st->gemm_calls++;
    }
    return 0;
}

static int hw_sfu_dispatch(uint32_t mode, const int16_t *in_ddr, uint16_t *out_ddr,
                           const int16_t *gamma_ddr, const int16_t *beta_ddr,
                           uint16_t vec_len, uint16_t num_rows, vit_infer_stats_t *st)
{
    uint32_t total_bytes = (uint32_t)vec_len * (uint32_t)num_rows * sizeof(uint16_t);
    uint64_t t = ticks();
    cache_range((uintptr_t)in_ddr, total_bytes, 1);
    cache_range((uintptr_t)out_ddr, total_bytes, 0);
    st->t_cache_maint += ticks() - t;
    t = ticks();

    Xil_Out32(SFU_BASE_ADDR + REG_SFU_MODE, mode);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_VEC_LEN, vec_len);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_NUM_ROWS, num_rows);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_IN_BASE, (uint32_t)(uintptr_t)in_ddr);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_OUT_BASE, (uint32_t)(uintptr_t)out_ddr);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_GAMMA, gamma_ddr ? (uint32_t)(uintptr_t)gamma_ddr : 0U);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_BETA, beta_ddr ? (uint32_t)(uintptr_t)beta_ddr : 0U);
    Xil_Out32(SFU_BASE_ADDR + REG_SFU_CTRL, 0x1U);

    if (wait_done(SFU_BASE_ADDR, t)) return -1;
    st->t_pl_sfu += ticks() - t;
    t = ticks();
    cache_range((uintptr_t)out_ddr, total_bytes, 0);
    st->t_cache_maint += ticks() - t;

    {
        uint64_t lo = Xil_In32(SFU_BASE_ADDR + REG_SFU_CYC_LO);
        uint64_t hi = Xil_In32(SFU_BASE_ADDR + REG_SFU_CYC_HI);
        st->sfu_cycles_total += (hi << 32) | lo;
        uint32_t elems = Xil_In32(SFU_BASE_ADDR + REG_SFU_ELEMS);
#ifndef VIT_SYNTAX_CHECK
        if (elems != (uint32_t)vec_len * num_rows) return -1;
#endif
        st->sfu_elems_total += elems;
        st->sfu_calls++;
    }
    return 0;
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
                         ctx->tile_tm, ctx->tile_tk, ctx->tile_tn, 0, 0, 0, st) != 0) {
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

/* Mode 1 无 bias 寄存器。增加一个 K tile，通过 31 个 127 和一个 1
 * 精确编码整数偏置。不能表示或不共享尺度时拒绝运行，避免静默截断。 */
static int fused_fc1(vit_runtime_ctx_t *ctx, const vit_block_offsets_t *blk, vit_infer_stats_t *st)
{
    int8_t *a = (int8_t *)ctx->scratch_a;
    int8_t *b = (int8_t *)ctx->scratch_b;
    const float *ws = (const float *)(ctx->weights_ddr + blk->fc1_w_scale);
    const float *bias = (const float *)(ctx->weights_ddr + blk->fc1_b);
    float scale = quantize_sym_i8(ctx->attn_buf, a, 197 * 192) * ws[0];
    if (!(scale > 0)) return -1;
    for (int r = 196; r >= 0; --r) {
        memmove(a + r*224, a + r*192, 192);
        memset(a + r*224 + 192, 127, 31);
        a[r*224 + 223] = 1;
    }
    memcpy(b, ctx->weights_ddr + blk->fc1_w_q, 192 * 768);
    for (int c = 0; c < 768; ++c) {
        if (ws[c] != ws[0]) return -1;
        float f = bias[c] / scale;
        if (!(fabsf(f) < 500000)) return -1;
        int q = (int)(f + (f < 0 ? -0.5f : 0.5f));
        b[223*768+c] = q % 127;
        q /= 127;
        for (int j = 192; j < 223; ++j) {
            int digit = q > 127 ? 127 : q < -127 ? -127 : q;
            b[j*768+c] = digit;
            q -= digit;
        }
        if (q) return -1;
    }
    return hw_gemm_dispatch(a, b, ctx->sfu_out, 197, 224, 768,
                            ctx->tile_tm, ctx->tile_tk, ctx->tile_tn, 1, 1, scale, st);
}

int vit_deit_tiny_infer(vit_runtime_ctx_t *ctx, const float *img_patches_196x768,
                        vit_infer_stats_t *stats)
{
    if (!ctx || !img_patches_196x768) return -1;
    vit_infer_stats_t local;
    if (!stats) stats = &local;
    memset(stats, 0, sizeof(*stats));
    /* 权重和图像在启动前由 DAP 写入 DDR，推理期间只读。 */
    uint64_t start = ticks();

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
            float scale_qk = sq * sk * (1.0f / 8.0f);
            void *scores = ctx->fused ? (void *)ctx->sfu_out : (void *)ctx->scratch_c;
            if (hw_gemm_dispatch((int8_t *)ctx->scratch_a, (int8_t *)ctx->scratch_b, scores,
                                 197, 64, 197, ctx->tile_tm, ctx->tile_tk, ctx->tile_tn,
                                 1, ctx->fused ? 2 : 0, scale_qk, stats)) return -5;
            if (!ctx->fused) {
                for (uint32_t i = 0; i < 197U * 197U; ++i)
                    ctx->sfu_in[i] = float_to_q78((float)ctx->scratch_c[i] * scale_qk);
                if (hw_sfu_dispatch(SFU_MODE_SOFTMAX, ctx->sfu_in, ctx->sfu_out,
                                    NULL, NULL, 197, 197, stats)) return -6;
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
                                 197, 197, 64, ctx->tile_tm, ctx->tile_tk, ctx->tile_tn, 1, 0, 0, stats) != 0) {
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
        if (ctx->fused) {
            if (fused_fc1(ctx, blk, stats)) return -10;
        } else {
            if (run_linear_gemm(ctx, ctx->attn_buf, blk->fc1_w_q, blk->fc1_w_scale, blk->fc1_b,
                                197, 192, 768, ctx->mlp_buf, 0, stats) != 0) return -10;

            for (uint32_t i = 0; i < 197U * 768U; ++i) ctx->sfu_in[i] = float_to_q78(ctx->mlp_buf[i]);
            if (hw_sfu_dispatch(SFU_MODE_GELU, ctx->sfu_in, ctx->sfu_out, NULL, NULL, 768, 197, stats) != 0) return -11;
        }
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

    {
        int32_t best_idx = 0;
        float best_val = ctx->logits[0];
        for (int32_t i = 1; i < 1000; ++i) {
            if (ctx->logits[i] > best_val) { best_val = ctx->logits[i]; best_idx = i; }
        }
        stats->pred_class = best_idx;
        stats->pred_score = best_val;
    }
    stats->t_e2e = ticks() - start;
    stats->t_arm_post_quant = stats->t_e2e - stats->t_cache_maint
                            - stats->t_pl_gemm - stats->t_pl_sfu;
    return 0;
}
