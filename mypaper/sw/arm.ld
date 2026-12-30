ENTRY(_start)
MEMORY { DDR (rwx) : ORIGIN = 0x00100000, LENGTH = 15M }
SECTIONS {
    .text : { KEEP(*(.text.start)) *(.text*) *(.rodata*) } > DDR
    .ARM.exidx : { *(.ARM.exidx*) } > DDR
    .data : { *(.data*) } > DDR
    .bss (NOLOAD) : {
        _bss_start = .;
        *(.bss*) *(COMMON)
        . = ALIGN(8);
        _bss_end = .;
    } > DDR
    _stack_top = ORIGIN(DDR) + LENGTH(DDR);
    ASSERT(_bss_end + 65536 < _stack_top, "DDR stack overflow")
}
