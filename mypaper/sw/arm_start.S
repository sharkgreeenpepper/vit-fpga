/* XSDB 在 PS7 初始化后从 SVC 模式进入，CPU1 不参与推理。 */
.file "arm_start.S"
.syntax unified
.cpu cortex-a9
.fpu neon
.arm
.section .text.start, "ax"
.global _start
_start:
    cpsid if, #0x13
    ldr sp, =_stack_top
    mov r0, #0
    mcr p15, 0, r0, c1, c0, 0
    isb
    mcr p15, 0, r0, c7, c5, 0
    mcr p15, 0, r0, c7, c5, 6
    mcr p15, 0, r0, c8, c7, 0
    /* L1D 32 KiB，4 路，每行 32 B。 */
    mov r1, #0
1:  mov r2, #0
2:  orr r3, r1, r2
    mcr p15, 0, r3, c7, c6, 2
    add r2, #32
    cmp r2, #8192
    blo 2b
    adds r1, #0x40000000
    bne 1b
    dsb
    mrc p15, 0, r1, c1, c0, 2
    orr r1, #0xf00000
    mcr p15, 0, r1, c1, c0, 2
    isb
    mov r1, #0x40000000
    vmsr fpexc, r1
    vmsr fpscr, r0
    ldr r1, =_bss_start
    ldr r2, =_bss_end
3:  cmp r1, r2
    strlo r0, [r1], #4
    blo 3b
    bl board_main
4:  wfi
    b 4b
