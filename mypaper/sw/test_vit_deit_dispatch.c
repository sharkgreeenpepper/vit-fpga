/*
 * Host regression test for vit_deit_tiny_infer dispatch counts using mocked
 * AXI registers (-DVIT_SYNTAX_CHECK). Verifies scheduling counts only
 * (122 GEMM / 73 or 25 SFU), NOT hardware numerics or board performance.
 */
#include "vit_deit_runtime.h"
#include "vit_model_layout.h"

#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    uint8_t *weights = (uint8_t *)calloc(VIT_WEIGHTS_TOTAL_BYTES, 1U);
    float *img = (float *)calloc(196U * 768U, sizeof(float));

    vit_runtime_ctx_t ctx = {0};
    ctx.weights_ddr = weights;
    ctx.scratch_a   = (uint8_t *)calloc(197U * 768U, 1U);
    ctx.scratch_b   = (uint8_t *)calloc(224U * 768U, 1U);
    ctx.scratch_c   = (int32_t *)calloc(197U * 768U, sizeof(int32_t));
    ctx.sfu_in      = (int16_t *)calloc(197U * 768U, sizeof(int16_t));
    ctx.sfu_out     = (uint16_t *)calloc(197U * 768U, sizeof(uint16_t));
    ctx.x_buf       = (float *)calloc(197U * 768U, sizeof(float));
    ctx.qkv_buf     = (float *)calloc(197U * 576U, sizeof(float));
    ctx.attn_buf    = (float *)calloc(197U * 192U, sizeof(float));
    ctx.mlp_buf     = (float *)calloc(197U * 768U, sizeof(float));
    ctx.logits      = (float *)calloc(1000U, sizeof(float));
    ctx.tile_tm     = 64U;
    ctx.tile_tk     = 32U;
    ctx.tile_tn     = 128U;

    if (!weights || !img || !ctx.scratch_a || !ctx.scratch_b || !ctx.scratch_c ||
        !ctx.sfu_in || !ctx.sfu_out || !ctx.x_buf || !ctx.qkv_buf ||
        !ctx.attn_buf || !ctx.mlp_buf || !ctx.logits) {
        fprintf(stderr, "Allocation failed\n");
        return 2;
    }

    vit_infer_stats_t stats;
    int rc = vit_deit_tiny_infer(&ctx, img, &stats);
    int exit_code = 0;
    if (rc != 0) {
        fprintf(stderr, "vit_deit_tiny_infer returned %d\n", rc);
        exit_code = 1;
    } else if (stats.gemm_calls != 122U || stats.sfu_calls != 73U) {
        fprintf(stderr, "Unexpected dispatch counts: gemm_calls=%u (exp 122), sfu_calls=%u (exp 73)\n",
                stats.gemm_calls, stats.sfu_calls);
        exit_code = 1;
    } else {
        printf("VIT_DISPATCH_TEST_PASS gemm_calls=%u sfu_calls=%u\n",
               stats.gemm_calls, stats.sfu_calls);
    }

    ctx.fused = 1;
    for (int i = 0; i < 12; ++i) {
        float *scales = (float *)(weights + VIT_BLOCK_OFFSETS[i].fc1_w_scale);
        for (int j = 0; j < 768; ++j) scales[j] = 0.01f;
    }
    rc = vit_deit_tiny_infer(&ctx, img, &stats);
    if (rc || stats.gemm_calls != 122 || stats.sfu_calls != 25)
        exit_code = 1;
    free(weights);
    free(img);
    free(ctx.scratch_a);
    free(ctx.scratch_b);
    free(ctx.scratch_c);
    free(ctx.sfu_in);
    free(ctx.sfu_out);
    free(ctx.x_buf);
    free(ctx.qkv_buf);
    free(ctx.attn_buf);
    free(ctx.mlp_buf);
    free(ctx.logits);
    return exit_code;
}
