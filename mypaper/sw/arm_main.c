#include "arm_hal.h"
#include "vit_deit_runtime.h"

#define MAILBOX 0x08000000U
#define SLOT 4096U
#define DONE 0xB7000001U

static uint32_t table[4096] __attribute__((aligned(16384)));

static void enable_l1(void)
{
    /* DDR 为 Normal WBWA，邮箱和外设为 Strongly Ordered。要求外部 L2 关闭。 */
    for (uint32_t i = 0; i < 4096; ++i)
        table[i] = (i << 20) | ((i < 1024 && i != (MAILBOX >> 20)) ? 0x1C0E : 0xC12);
    uint32_t control;
    __asm__ volatile(
        "dsb sy\n"
        "mcr p15,0,%1,c2,c0,2\n"
        "mcr p15,0,%2,c2,c0,0\n"
        "mcr p15,0,%3,c3,c0,0\n"
        "isb\n"
        "mrc p15,0,%0,c1,c0,0\n"
        "orr %0,%0,#5\n"
        "orr %0,%0,#4096\n"
        "mcr p15,0,%0,c1,c0,0\n"
        "isb" : "=&r"(control) : "r"(0), "r"(table), "r"(1) : "memory");
}

static void uart1(const char *msg)
{
    /* ps7_init 已配置 UART1 的波特率和 MIO。 */
    while (*msg) {
        unsigned wait = 100000;
        while (Xil_In32(0xE000102C) & 16U)
            if (!--wait) return;
        Xil_Out32(0xE0001030, *msg++);
    }
}

void board_main(void)
{
    volatile uint32_t *mail = (volatile uint32_t *)MAILBOX;
    uint32_t repeats = mail[1];
    if (repeats < 1 || repeats > 100 || (Xil_In32(0xF8F02100) & 1U)) {
        mail[0] = 0xBAD00001;
        return;
    }
    enable_l1();
    Xil_Out32(0xF8F00208, 1);
    __asm__ volatile("dsb sy" ::: "memory");
    if (!(Xil_In32(0xF8F00208) & 1U)) {
        mail[0] = 0xBAD00002;
        return;
    }
    uart1("B7 start\r\n");
    vit_runtime_ctx_t ctx = {
        .weights_ddr = (void *)0x02000000,
        .scratch_a = (void *)0x04000000,
        .scratch_b = (void *)0x04100000,
        .scratch_c = (void *)0x04200000,
        .sfu_in = (void *)0x04300000,
        .sfu_out = (void *)0x04400000,
        .x_buf = (void *)0x04500000,
        .qkv_buf = (void *)0x04600000,
        .attn_buf = (void *)0x04700000,
        .mlp_buf = (void *)0x04800000,
        .logits = (void *)0x04900000,
        .tile_tm = 64, .tile_tk = 32, .tile_tn = 128
    };
    _Static_assert(sizeof(vit_infer_stats_t) == 88, "mailbox ABI");
    for (unsigned i = 0; i < 2 * repeats; ++i) {
        ctx.fused = i & 1;
        vit_infer_stats_t stats;
        int rc = vit_deit_tiny_infer(&ctx, (const float *)0x03000000, &stats);
        if (rc) {
            mail[0] = 0xBAD10000U | (unsigned)-rc;
            return;
        }
        /* 强序区只作对齐的整字访问，避免 memcpy 的非对齐/向量存储。 */
        volatile uint32_t *slot = mail + (i + 1) * (SLOT / 4);
        const uint32_t *src = (const uint32_t *)&stats;
        for (unsigned j = 0; j < sizeof(stats)/4; j++) slot[j] = src[j];
        for (unsigned j = 0; j < 1000; j++) slot[22+j] = ((uint32_t *)ctx.logits)[j];
        slot[1022] = i;
        slot[1023] = ctx.fused;
        __asm__ volatile("dsb sy" ::: "memory");
        mail[2] = i + 1;
    }
    uart1("B7 done\r\n");
    mail[0] = DONE;
}
