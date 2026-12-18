/* Minimal S-mode + Sv32 RISC-V architectural constants for official riscv-tests
 * running under Stage-2 OpenSBI-style supervisor environment.
 */
#ifndef _CRUSOE_RV32_ENCODING_H
#define _CRUSOE_RV32_ENCODING_H

#define DRAM_BASE 0x80000000

/* Privilege modes */
#define PRV_U 0
#define PRV_S 1
#define PRV_M 3

/* sstatus / mstatus bits */
#define SSTATUS_SIE   0x00000002
#define SSTATUS_SPIE  0x00000020
#define SSTATUS_SPP   0x00000100
#define SSTATUS_FS    0x00006000
#define SSTATUS_SUM   0x00040000
#define SSTATUS_MXR   0x00080000
#define SSTATUS_SD    0x80000000
#define SSTATUS_UXL   0x00000000

#define MSTATUS_SIE   0x00000002
#define MSTATUS_MIE   0x00000008
#define MSTATUS_SPIE  0x00000020
#define MSTATUS_MPIE  0x00000080
#define MSTATUS_SPP   0x00000100
#define MSTATUS_MPP   0x00001800
#define MSTATUS_FS    0x00006000
#define MSTATUS_MPRV  0x00020000
#define MSTATUS_SUM   0x00040000
#define MSTATUS_MXR   0x00080000
#define MSTATUS_SD    0x80000000

/* sip / sie / mip / mie bits */
#define SIP_SSIP      (1 << 1)
#define SIP_STIP      (1 << 5)
#define SIP_SEIP      (1 << 9)
#define MIP_SSIP      SIP_SSIP
#define MIP_STIP      SIP_STIP
#define MIP_SEIP      SIP_SEIP

/* Sv32 paging */
#define RISCV_PGSHIFT 12
#define RISCV_PGSIZE  (1 << RISCV_PGSHIFT)

#define SATP_MODE       0x80000000
#define SATP_MODE_BARE  0
#define SATP_MODE_SV32  1
#define SATP_MODE_SV39  8

#define PTE_V           0x001
#define PTE_R           0x002
#define PTE_W           0x004
#define PTE_X           0x008
#define PTE_U           0x010
#define PTE_G           0x020
#define PTE_A           0x040
#define PTE_D           0x080
#define PTE_PPN_SHIFT   10

/* Exception causes */
#define CAUSE_MISALIGNED_FETCH    0x0
#define CAUSE_FETCH_ACCESS        0x1
#define CAUSE_ILLEGAL_INSTRUCTION 0x2
#define CAUSE_BREAKPOINT          0x3
#define CAUSE_MISALIGNED_LOAD     0x4
#define CAUSE_LOAD_ACCESS         0x5
#define CAUSE_MISALIGNED_STORE    0x6
#define CAUSE_STORE_ACCESS        0x7
#define CAUSE_USER_ECALL          0x8
#define CAUSE_SUPERVISOR_ECALL    0x9
#define CAUSE_MACHINE_ECALL       0xb
#define CAUSE_FETCH_PAGE_FAULT    0xc
#define CAUSE_LOAD_PAGE_FAULT     0xd
#define CAUSE_STORE_PAGE_FAULT    0xf

#endif /* _CRUSOE_RV32_ENCODING_H */
