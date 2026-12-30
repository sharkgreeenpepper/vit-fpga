#ifndef ARM_HAL_H
#define ARM_HAL_H

#include <stdint.h>

static inline void Xil_Out32(uintptr_t addr, uint32_t v)
{
    *(volatile uint32_t *)addr = v;
}

static inline uint32_t Xil_In32(uintptr_t addr)
{
    return *(volatile uint32_t *)addr;
}

static inline uint64_t ticks(void)
{
    uint32_t hi, lo;
    do {
        hi = Xil_In32(0xF8F00204);
        lo = Xil_In32(0xF8F00200);
    } while (hi != Xil_In32(0xF8F00204));
    return ((uint64_t)hi << 32) | lo;
}

/* HP 非一致性 DMA。输出独占整行，PL 写前后均丢弃 L1 副本。 */
static inline void cache_range(uintptr_t addr, uint32_t bytes, int clean)
{
    uintptr_t end = addr + bytes;
    for (uintptr_t p = addr & ~31U; p < end; p += 32) {
        if (clean)
            __asm__ volatile("mcr p15,0,%0,c7,c10,1" :: "r"(p) : "memory");
        else
            __asm__ volatile("mcr p15,0,%0,c7,c6,1" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}
#endif
