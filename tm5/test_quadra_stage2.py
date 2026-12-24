#!/usr/bin/env python3
"""Differential tests: native Stage-2 Quadra 800 platform (SYS half) vs. the Python model.

Every test assembles a small 68040 program, places it in guest RAM (a synthetic ROM holds only
the reset vectors), runs it for exactly N instructions on `qemu-system-tm5 -M vaio-c1msx`
(deterministic clock: retired instructions x 32 ns) and on `quadra.py` (batch=1 lockstep), and
compares D0-D7/A0-A7/PC/SR/retired plus a RAM window into which the program stores every
device-register read (and bus-error frame FA/SSW).

    PYTHONPATH=tm5 python3 -m unittest tm5/test_quadra_stage2.py
    QUADRA_ROM_TEST=1 ...   also runs the slow real-ROM checkpoint comparison.
"""

from __future__ import annotations

import os
import shutil
import unittest
from pathlib import Path

M68K_AS = shutil.which("m68k-elf-as")

ORG = 0x1000
STACK = 0x8000
RESULTS = 0x20000
DUMP = (RESULTS, 0x600)

PROLOGUE = r"""
    .text
    .globl _start
_start:
    bra.w   init
berr:                               | access error: record SSW + FA, resume at (a5) with sp = a6
    move.l  #0xBE000000,%d7
    move.w  0xC(%sp),%d7
    move.l  %d7,(%a4)+
    move.l  0x14(%sp),(%a4)+
    move.l  %a6,%sp
    jmp     (%a5)
aerr:
    move.l  #0xAE000000,(%a4)+
    move.l  %a6,%sp
    jmp     (%a5)
.irp n,1,2,3,4,5,6,7
av\n:
    moveq   #\n,%d7
    bra.w   irq_hook
.endr
spur:
    moveq   #0,%d7
    bra.w   irq_hook
init:
    move.l  #berr,0x8
    move.l  #aerr,0xC
    move.l  #spur,0x60
    move.l  #av1,0x64
    move.l  #av2,0x68
    move.l  #av3,0x6C
    move.l  #av4,0x70
    move.l  #av5,0x74
    move.l  #av6,0x78
    move.l  #av7,0x7C
    lea     0x20000,%a4
    lea     0x50F00000,%a2          | VIA1
    lea     0x50F02000,%a3          | VIA2
    bra.w   main

| PROBE: run one instruction that loads %d6; store %d6 (or the fault record)
.macro PROBE op:vararg
    lea     .Lp\@,%a5
    move.l  %sp,%a6
    moveq   #-1,%d6
    \op
    move.l  %d6,(%a4)+
.Lp\@:
.endm
.macro RD sz, addr
    PROBE   move.\sz \addr,%d6
.endm
.macro WR sz, val, addr
    lea     .Lw\@,%a5
    move.l  %sp,%a6
    move.\sz #\val,\addr
    move.l  #0x57570000,(%a4)+
.Lw\@:
.endm
| store a byte register of VIA at base reg (zero-extended)
.macro VRD base, off
    moveq   #0,%d6
    move.b  \off(\base),%d6
    move.l  %d6,(%a4)+
.endm
.macro MARK v
    move.l  #\v,(%a4)+
.endm
"""

DEFAULT_IRQ_HOOK = r"""
irq_hook:
    move.l  #0x1F000000,%d6
    or.l    %d7,%d6
    move.l  %d6,(%a4)+
    ori.w   #0x0700,(%sp)
    rte
"""

EPILOGUE = r"""
done:
    bra.w   done
"""

# VIA register offsets (reg << 9)
VIA_REGS = dict(ORB=0x0000, ORA=0x0200, DDRB=0x0400, DDRA=0x0600, T1CL=0x0800, T1CH=0x0A00,
                T1LL=0x0C00, T1LH=0x0E00, T2CL=0x1000, T2CH=0x1200, SR=0x1400, ACR=0x1600,
                PCR=0x1800, IFR=0x1A00, IER=0x1C00, ORANH=0x1E00)
VIA_EQU = "".join(f"    .equ {k},{v:#x}\n" for k, v in VIA_REGS.items())


def build_program(main: str) -> bytes:
    from test_m68k040_stage2 import assemble

    src = PROLOGUE + VIA_EQU + main
    if "irq_hook:" not in main:
        src += DEFAULT_IRQ_HOOK
    src += EPILOGUE
    code = assemble(src, org=ORG)
    img = bytearray(RESULTS)
    img[ORG:ORG + len(code)] = code
    return bytes(img)


# ----------------------------------------------------------------------------- programs

PROG_MEMMAP = r"""
main:
    RD l, 0x00001000            | RAM
    RD l, 0x40800000            | ROM
    RD l, 0x40000004            | ROM alias
    RD w, 0x40800006
    RD b, 0x408FFFFF
    RD l, 0x40900000            | above the 1 MiB ROM -> unassigned
    RD l, 0x40100000
    WR l, 0x11223344, 0x40800010    | ROM write ignored
    RD l, 0x40800010
    RD l, 0x02100000            | ramio above installed RAM
    WR l, 0xCAFEBABE, 0x02100000
    RD l, 0x02100000
    RD l, 0x3FFFFFFC
    RD l, 0x5FFFFFFC            | machine ID
    RD w, 0x5FFFFFFC
    RD b, 0x5FFFFFFF
    RD w, 0x5FFFFFFE
    WR l, 0, 0x5FFFFFFC
    RD b, 0x50F08000            | SONIC PROM (MAC address, bit-reversed)
    RD b, 0x50F08001
    RD b, 0x50F08002
    RD b, 0x50F08003
    RD b, 0x50F08004
    RD b, 0x50F08005
    RD b, 0x50F08006
    RD b, 0x50F08007
    RD l, 0x50F08000
    RD w, 0x50F08004
    RD b, 0x50F08FFF
    RD l, 0x50F18000            | IOSB
    RD l, 0x50F18100
    RD l, 0x50F18200
    RD l, 0x50F18600
    RD l, 0x50F18700
    WR l, 0x12345678, 0x50F18100
    RD l, 0x50F18100
    RD w, 0x50F18100
    RD b, 0x50F18103
    WR w, 0xABCD, 0x50F18200
    RD l, 0x50F18200
    RD l, 0x50F0E000            | djMEMC
    RD l, 0x50F0E004
    RD l, 0x50F0E010
    RD l, 0x50F0E034
    RD l, 0x50F0E038
    RD l, 0x50F0FFFC
    WR l, 0x000000A5, 0x50F0E008
    RD l, 0x50F0E008
    RD w, 0x50F0E008
    RD b, 0x50F0E008
    RD b, 0x50F0E00B
    WR w, 0x1234, 0x50F0E00C
    RD l, 0x50F0E00C
    WR b, 0x77, 0x50F0E010
    RD l, 0x50F0E010
    RD b, 0x50F04000            | holes inside the IO slice
    RD b, 0x50F06000
    RD b, 0x50F09000
    RD l, 0x50F0B000
    RD b, 0x50F0C010
    RD b, 0x50F0D000
    RD l, 0x50F11000
    RD l, 0x50F1C000
    WR b, 0, 0x50F07000
    RD l, 0x50F58000            | IO slice aliases
    RD l, 0x50F98000
    RD l, 0x51018000
    RD l, 0x5FF18000
    RD b, 0x50F48000
    RD l, 0xF9000000            | VRAM
    WR l, 0x89ABCDEF, 0xF9000100
    RD l, 0xF9000100
    RD b, 0xF9000101
    WR w, 0x5555, 0xF93FFFFE
    RD l, 0xF93FFFFC
    RD l, 0xF9400000
    RD l, 0xF9801000            | past DAFB registers
    RD l, 0xF9C00000
    RD l, 0xFC000000            | empty NuBus slots
    RD l, 0xFE000000
    RD w, 0xF0000000
    RD l, 0x60000000
    RD l, 0x80000000
    RD l, 0xFFFFFFFC
    WR l, 1, 0xFE000000
    WR b, 1, 0x60000000
    RD l, 0x50F00000            | VIA wider accesses
    RD w, 0x50F01A00
    RD b, 0x50F01A01
    RD l, 0x50F18002            | misaligned device access
    RD l, 0x00001FFF            | misaligned RAM
    WR l, 0x01020304, 0x00020FFE
    RD l, 0x00020FFE
    RD l, 0x01FFFFFC            | last RAM longword
    RD l, 0x01FFFFFE            | straddles RAM end
    bra.w   done
"""

PROG_TIMERS = r"""
| \1 = VIA base register
.macro TIMERS v
    move.b  #0x7F,IER(\v)
    VRD \v, IFR
    VRD \v, IER
    move.b  #0x7F,IFR(\v)
    VRD \v, IFR
    VRD \v, T1CL
    VRD \v, T1CH
    VRD \v, T1LL
    VRD \v, T1LH
    VRD \v, T2CL
    VRD \v, T2CH
    VRD \v, ACR
    VRD \v, PCR
    | T1 one-shot (QEMU never arms it)
    move.b  #0x00,ACR(\v)
    move.b  #0x40,T1LL(\v)
    move.b  #0x01,T1CH(\v)
    VRD \v, T1CL
    VRD \v, T1CH
    nop
    nop
    VRD \v, T1CL
    VRD \v, T1LL
    VRD \v, T1LH
    move.l  #3000,%d1
    moveq   #0,%d5
1:  addq.l  #1,%d5
    btst    #6,IFR(\v)
    dbne    %d1,1b
    move.l  %d5,(%a4)+
    VRD \v, IFR
    VRD \v, T1CL
    VRD \v, T1CH
    | T1 free-running
    move.b  #0x40,ACR(\v)
    move.b  #0x00,T1LL(\v)
    move.b  #0x02,T1LH(\v)
    VRD \v, IFR
    move.b  #0x02,T1CH(\v)
    VRD \v, IFR
    moveq   #2,%d2
2:  move.l  #20000,%d1
    moveq   #0,%d5
3:  addq.l  #1,%d5
    btst    #6,IFR(\v)
    dbne    %d1,3b
    move.l  %d5,(%a4)+
    VRD \v, T1CL
    VRD \v, T1CL
    VRD \v, T1CH
    moveq   #0,%d6
    move.b  T1CL(\v),%d6        | reading T1CL clears the T1 flag
    VRD \v, IFR
    dbra    %d2,2b
    move.b  #0x40,IFR(\v)
    move.b  #0x00,ACR(\v)
    | T2
    move.b  #0x80,T2CL(\v)
    move.b  #0x01,T2CH(\v)
    VRD \v, T2CL
    VRD \v, T2CH
    move.l  #20000,%d1
    moveq   #0,%d5
4:  addq.l  #1,%d5
    btst    #5,IFR(\v)
    dbne    %d1,4b
    move.l  %d5,(%a4)+
    VRD \v, IFR
    VRD \v, T2CL
    VRD \v, T2CH
    VRD \v, T2CL
    VRD \v, IFR
    move.b  #0x20,IFR(\v)
    VRD \v, IFR
    | IER set/clear semantics
    move.b  #0xE0,IER(\v)
    VRD \v, IER
    move.b  #0x20,IER(\v)
    VRD \v, IER
    move.b  #0x7F,IER(\v)
    VRD \v, IER
    | shift register, PCR, ACR, ports
    move.b  #0x5A,SR(\v)
    VRD \v, SR
    VRD \v, IFR
    move.b  #0x04,IFR(\v)
    move.b  #0x33,PCR(\v)
    VRD \v, PCR
    move.b  #0x00,PCR(\v)
    move.b  #0x0F,DDRA(\v)
    VRD \v, DDRA
    VRD \v, ORA
    VRD \v, ORANH
    VRD \v, DDRB
    VRD \v, ORB
.endm

main:
    TIMERS %a2
    MARK 0x22222222
    TIMERS %a3
    bra.w   done
"""

PROG_IRQ = r"""
irq_hook:
    move.l  %d7,(%a4)+
    move.l  %d5,(%a4)+
    moveq   #0,%d6
    move.b  IFR(%a2),%d6
    move.l  %d6,(%a4)+
    move.b  #0x7F,IFR(%a2)
    moveq   #0,%d6
    move.b  IFR(%a3),%d6
    move.l  %d6,(%a4)+
    move.b  #0x7F,IFR(%a3)
    moveq   #0,%d6
    move.b  T1CL(%a2),%d6           | clear VIA1 T1
    move.b  T1CL(%a3),%d6           | clear VIA2 T1
    addq.l  #1,%d4
    rte

.macro WAITN n
    moveq   #0,%d4
    moveq   #0,%d5
    move.w  #0x2000,%sr
1:  addq.l  #1,%d5
    cmp.l   #\n,%d4
    blt.s   1b
    move.w  #0x2700,%sr
    move.l  %d5,(%a4)+
.endm

main:
    move.b  #0x7F,IER(%a2)
    move.b  #0x7F,IER(%a3)
    move.b  #0x7F,IFR(%a2)
    move.b  #0x7F,IFR(%a3)
    | VIA1 CA1 = 60.15 Hz VBL
    move.b  #0x82,IER(%a2)
    WAITN 2
    move.b  #0x02,IER(%a2)
    | VIA1 T1 free-running
    move.b  #0x40,ACR(%a2)
    move.b  #0x00,T1LL(%a2)
    move.b  #0x08,T1LH(%a2)
    move.b  #0x08,T1CH(%a2)
    move.b  #0xC0,IER(%a2)
    WAITN 4
    move.b  #0x40,IER(%a2)
    move.b  #0x00,ACR(%a2)
    MARK 0x33333333
    | VIA2 T1 free-running -> GLUE level 2
    move.b  #0x40,ACR(%a3)
    move.b  #0x00,T1LL(%a3)
    move.b  #0x06,T1LH(%a3)
    move.b  #0x06,T1CH(%a3)
    move.b  #0xC0,IER(%a3)
    WAITN 3
    | IPL masking: level 2 pending under IPL 2 is not taken, under IPL 1 it is
    moveq   #0,%d4
    move.w  #0x2200,%sr
    move.l  #40000,%d1
2:  subq.l  #1,%d1
    bne.s   2b
    move.l  %d4,(%a4)+
    move.w  #0x2100,%sr
    nop
    move.w  #0x2700,%sr
    move.l  %d4,(%a4)+
    move.b  #0x40,IER(%a3)
    move.b  #0x00,ACR(%a3)
    MARK 0x44444444
    | A/UX GLUE mode: VIA1 port B bit 6 (vMystery) -> VIA1 = level 5? (glue auxmode)
    VRD %a2, ORB
    VRD %a2, DDRB
    move.b  DDRB(%a2),%d0
    ori.b   #0x40,%d0
    move.b  %d0,DDRB(%a2)
    move.b  ORB(%a2),%d0
    eori.b  #0x40,%d0
    move.b  %d0,ORB(%a2)
    VRD %a2, ORB
    move.b  #0x82,IER(%a2)
    WAITN 1
    move.b  #0x02,IER(%a2)
    move.b  #0x40,ACR(%a3)
    move.b  #0x00,T1LL(%a3)
    move.b  #0x06,T1LH(%a3)
    move.b  #0x06,T1CH(%a3)
    move.b  #0xC0,IER(%a3)
    WAITN 2
    move.b  #0x40,IER(%a3)
    move.b  #0x00,ACR(%a3)
    move.b  ORB(%a2),%d0
    eori.b  #0x40,%d0
    move.b  %d0,ORB(%a2)
    VRD %a2, ORB
    MARK 0x55555555
    | STOP: sleep until the VBL (clock warps in both models)
    move.b  #0x7F,IFR(%a2)
    move.b  #0x82,IER(%a2)
    moveq   #0,%d4
    moveq   #0,%d5
    stop    #0x2000
    move.w  #0x2700,%sr
    move.l  %d4,(%a4)+
    | STOP with the level masked: a pending (masked) level still wakes the CPU
    stop    #0x2700
    VRD %a2, IFR
    move.b  #0x7F,IFR(%a2)
    move.b  #0x02,IER(%a2)
    | VIA2 IFR bit 0 quirk + VIA2 port B power-off last
    VRD %a3, IFR
    VRD %a3, ORA
    VRD %a3, ORB
    VRD %a3, DDRB
    MARK 0x66666666
    move.b  #0xFF,DDRB(%a3)
    move.b  ORB(%a3),%d0
    andi.b  #0xFB,%d0
    move.b  %d0,ORB(%a3)            | vPower low -> machine power off
    MARK 0x77777777
    bra.w   done
"""

PROG_RTC = r"""
| RTC on VIA1 port B: bit0 data, bit1 clock, bit2 /enable
rtc_begin:
    move.b  DDRB(%a2),%d0
    ori.b   #0x07,%d0
    move.b  %d0,DDRB(%a2)
    move.b  ORB(%a2),%d0
    andi.b  #0xF8,%d0
    ori.b   #0x06,%d0               | clk high, enable still high
    move.b  %d0,ORB(%a2)
    andi.b  #0xFB,%d0               | enable low
    move.b  %d0,ORB(%a2)
    rts
rtc_end:
    move.b  ORB(%a2),%d0
    ori.b   #0x04,%d0
    move.b  %d0,ORB(%a2)
    rts
| send d1.b (MSB first, sampled on the rising clock edge)
rtc_send:
    move.b  DDRB(%a2),%d0
    ori.b   #0x01,%d0
    move.b  %d0,DDRB(%a2)
    moveq   #7,%d2
1:  move.b  ORB(%a2),%d0
    andi.b  #0xFC,%d0
    btst    %d2,%d1
    beq.s   2f
    ori.b   #0x01,%d0
2:  move.b  %d0,ORB(%a2)            | clock low + data
    ori.b   #0x02,%d0
    move.b  %d0,ORB(%a2)            | clock high
    dbra    %d2,1b
    rts
| receive into d1.b (bit appears after the falling clock edge)
rtc_recv:
    move.b  DDRB(%a2),%d0
    andi.b  #0xFE,%d0
    move.b  %d0,DDRB(%a2)
    moveq   #0,%d1
    moveq   #7,%d2
1:  move.b  ORB(%a2),%d0
    andi.b  #0xFD,%d0
    move.b  %d0,ORB(%a2)
    ori.b   #0x02,%d0
    move.b  %d0,ORB(%a2)
    move.b  ORB(%a2),%d0
    lsl.b   #1,%d1
    andi.b  #1,%d0
    or.b    %d0,%d1
    dbra    %d2,1b
    move.l  %d1,(%a4)+
    rts
.macro RTCR cmd
    bsr     rtc_begin
    move.b  #\cmd,%d1
    bsr     rtc_send
    bsr     rtc_recv
    bsr     rtc_end
.endm
.macro RTCW cmd, val
    bsr     rtc_begin
    move.b  #\cmd,%d1
    bsr     rtc_send
    move.b  #\val,%d1
    bsr     rtc_send
    bsr     rtc_end
.endm
.macro XPR addr
    bsr     rtc_begin
    move.b  #(0xB8 + (\addr >> 5)),%d1
    bsr     rtc_send
    move.b  #((\addr & 0x1F) << 2),%d1
    bsr     rtc_send
    bsr     rtc_recv
    bsr     rtc_end
.endm
.macro XPW addr, val
    bsr     rtc_begin
    move.b  #(0x38 + (\addr >> 5)),%d1
    bsr     rtc_send
    move.b  #((\addr & 0x1F) << 2),%d1
    bsr     rtc_send
    move.b  #\val,%d1
    bsr     rtc_send
    bsr     rtc_end
.endm

main:
    RTCR 0x81                       | seconds bytes 0..3
    RTCR 0x85
    RTCR 0x89
    RTCR 0x8D
    RTCR 0xB5                       | read WP (invalid read -> nothing)
    RTCW 0x35, 0x00                 | write-protect off
    RTCW 0x31, 0x00                 | test register
    RTCW 0x41, 0x5A                 | PRAM 0x10
    RTCW 0x45, 0xA5                 | PRAM 0x11
    RTCW 0x21, 0x3C                 | PRAM 0x08
    RTCR 0xC1
    RTCR 0xC5
    RTCR 0xA1
    XPW 0x00, 0x11
    XPW 0x47, 0x22
    XPW 0xFF, 0x33
    XPR 0x00
    XPR 0x47
    XPR 0xFF
    XPR 0x10
    XPR 0x08
    RTCW 0x35, 0x80                 | write-protect on
    RTCW 0x41, 0x99
    XPW 0x47, 0x44
    RTCR 0xC1
    XPR 0x47
    RTCW 0x01, 0x12                 | seconds write (ignored)
    RTCR 0x81
    | wait ~1.1 s of platform time and read the seconds again
    move.l  #16000000,%d3
3:  subq.l  #1,%d3
    bne.s   3b
    RTCR 0x81
    RTCR 0x85
    VRD %a2, ORB
    VRD %a2, DDRB
    bra.w   done
"""

PROG_PRAM = PROG_RTC[:PROG_RTC.index("main:")] + r"""
main:                               | all 256 PRAM bytes through the extended read command
    moveq   #0,%d4
4:  bsr     rtc_begin
    move.l  %d4,%d1
    lsr.l   #5,%d1
    addi.b  #0xB8,%d1
    bsr     rtc_send
    move.l  %d4,%d1
    andi.b  #0x1F,%d1
    lsl.b   #2,%d1
    bsr     rtc_send
    bsr     rtc_recv
    bsr     rtc_end
    addq.l  #1,%d4
    cmpi.l  #256,%d4
    bne.s   4b
    bra.w   done
"""

PROG_ADB = r"""
| VIA1 port B bits 4/5 = ADB state, bit 3 = vADBInt (active low)
.macro ST s
    move.b  ORB(%a2),%d0
    andi.b  #0xCF,%d0
    ori.b   #(\s << 4),%d0
    move.b  %d0,ORB(%a2)
    VRD %a2, ORB
    VRD %a2, IFR
    VRD %a2, SR
    move.b  #0x04,IFR(%a2)
.endm
| command byte out
.macro CMD c
    move.b  #0x1C,ACR(%a2)
    move.b  #\c,SR(%a2)
    ST 0
.endm
.macro OUT b, s
    move.b  #\b,SR(%a2)
    ST \s
.endm
.macro IN s
    move.b  #0x0C,ACR(%a2)
    ST \s
.endm
.macro WAITSR
    move.l  #400000,%d1
    moveq   #0,%d5
1:  addq.l  #1,%d5
    btst    #2,IFR(%a2)
    dbne    %d1,1b
    move.l  %d5,(%a4)+
    VRD %a2, ORB
    VRD %a2, SR
.endm

main:
    move.b  #0x7F,IER(%a2)
    move.b  DDRB(%a2),%d0
    ori.b   #0x30,%d0
    andi.b  #0xF7,%d0
    move.b  %d0,DDRB(%a2)
    VRD %a2, ORB
    VRD %a2, DDRB
    ST 3
    | Talk keyboard (addr 2) register 3
    CMD 0x2F
    IN 1
    IN 2
    IN 1
    IN 2
    IN 3
    MARK 0xADB00001
    | Talk mouse (addr 3) register 3
    CMD 0x3F
    IN 1
    IN 2
    IN 1
    IN 3
    MARK 0xADB00002
    | Talk keyboard register 2 (modifiers)
    CMD 0x2E
    IN 1
    IN 2
    IN 1
    IN 3
    MARK 0xADB00003
    | Talk to an absent device (addr 5)
    CMD 0x5F
    IN 1
    IN 2
    IN 1
    IN 3
    MARK 0xADB00004
    | Listen keyboard register 3: move it to address 9, then talk to it there
    CMD 0x2B
    OUT 0x69, 1
    OUT 0x02, 2
    move.b  #0x0C,ACR(%a2)
    ST 3
    CMD 0x9F
    IN 1
    IN 2
    IN 1
    IN 3
    MARK 0xADB00005
    | SendReset, Flush
    CMD 0x00
    IN 3
    CMD 0x91
    IN 3
    MARK 0xADB00006
    | Talk mouse register 0 (sets the autopoll command), then idle: autopoll fires
    CMD 0x3C
    IN 1
    IN 2
    IN 1
    IN 3
    MARK 0xADB00007
    WAITSR
    IN 1
    IN 2
    IN 1
    IN 3
    WAITSR
    MARK 0xADB00008
    bra.w   done
"""

PROG_THACK = r"""
| Mac OS timer-calibration sequence (mac_via.c timer_calibration_hack)
main:
    move.b  #0x22,PCR(%a2)
    move.b  #0x0C,T2CL(%a2)
    move.b  #0x03,T2CH(%a2)
    move.b  #0x20,IER(%a2)
    RD l, 0x00000D00
    move.b  #0xF0,T2CL(%a2)
    move.b  #0x3C,T2CH(%a2)
    moveq   #15,%d3
1:  VRD %a2, T2CH
    VRD %a2, T2CL
    dbra    %d3,1b
    move.b  #0x20,IER(%a2)
    VRD %a2, T2CH
    move.b  #0x22,PCR(%a2)
    move.b  #0x0C,T2CL(%a2)
    move.b  #0x03,T2CH(%a2)
    VRD %a2, T2CH
    VRD %a2, PCR
    bra.w   done
"""

PROG_PS2 = r"""
| Poll ADB keyboard (addr 2) and mouse (addr 3) register 0 until 6 events arrived from the
| host PS/2 devices (i8042 -> SYS PS/2-to-ADB translation), then power off through VIA2.
.macro ST s
    move.b  ORB(%a2),%d0
    andi.b  #0xCF,%d0
    ori.b   #(\s << 4),%d0
    move.b  %d0,ORB(%a2)
.endm
| talk register 0 of device in d4 (command byte) -> d1 = byte0 << 8 | byte1
talk:
    move.b  #0x1C,ACR(%a2)
    move.b  %d4,SR(%a2)
    ST 0
    move.b  #0x0C,ACR(%a2)
    ST 1
    moveq   #0,%d1
    move.b  SR(%a2),%d1
    lsl.w   #8,%d1
    ST 2
    move.b  SR(%a2),%d1
    ST 1
    ST 3
    rts
main:
    move.b  #0x7F,IER(%a2)
    move.b  DDRB(%a2),%d0
    ori.b   #0x30,%d0
    andi.b  #0xF7,%d0
    move.b  %d0,DDRB(%a2)
    ST 3
    moveq   #6,%d5
    move.l  #2000000,%d3
1:  move.b  #0x2C,%d4
    bsr     talk
    cmp.w   #0xFFFF,%d1
    beq.s   2f
    move.l  %d1,(%a4)+
    subq.l  #1,%d5
    beq.s   9f
2:  move.b  #0x3C,%d4
    bsr     talk
    cmp.w   #0xFFFF,%d1
    beq.s   3f
    ori.l   #0x30000,%d1
    move.l  %d1,(%a4)+
    subq.l  #1,%d5
    beq.s   9f
3:  subq.l  #1,%d3
    bne.s   1b
9:  MARK 0x99999999
    move.b  #0xFF,DDRB(%a3)
    move.b  ORB(%a3),%d0
    andi.b  #0xFB,%d0
    move.b  %d0,ORB(%a3)
    bra.w   done
"""

PROG_SWITCH = r"""
| The programmer's switch: a level 7 interrupt in a loop with all interrupts masked, then one out of STOP.
irq_hook:
    move.l  #0x1F000000,%d6
    or.l    %d7,%d6
    move.l  %d6,(%a4)+
    addq.l  #1,%d4
    rte
main:
    move.b  #0x7F,IER(%a2)
    move.b  #0x7F,IER(%a3)
    moveq   #0,%d4
    move.w  #0x2700,%sr
1:  tst.l   %d4
    beq.s   1b
    MARK    0x11111111
    stop    #0x2700
    MARK    0x22222222
    move.l  %d4,(%a4)+
    MARK    0x99999999
    move.b  #0xFF,DDRB(%a3)
    move.b  ORB(%a3),%d0
    andi.b  #0xFB,%d0
    move.b  %d0,ORB(%a3)
    bra.w   done
"""


def _have_tools() -> bool:
    try:
        from test_m68k_stage2_cms import DEFAULT_QEMU
    except Exception:
        return False
    return bool(M68K_AS) and Path(DEFAULT_QEMU).exists()


@unittest.skipUnless(_have_tools(), "m68k-elf binutils / qemu-system-tm5 missing")
class TestQuadraStage2Sys(unittest.TestCase):
    with_io = bool(os.environ.get("QUADRA_TEST_WITH_IO"))

    def diff(self, main: str, max_insns: int, *, dump: tuple[int, int] = DUMP,
             addr32: bool = False) -> dict[str, object]:
        from quadra_stage2_harness import differential

        img = build_program(main)
        nat, py, diffs = differential(img, entry=ORG, sp=STACK, max_insns=max_insns, dump=dump,
                                      with_io=self.with_io, timeout_s=300.0, addr32=addr32)
        if diffs:
            self.fail(f"{len(diffs)} differences (python reason {py['reason']}):\n" + "\n".join(diffs[:40]))
        return {"native": nat, "python": py}

    def test_memory_map_and_bus_errors(self) -> None:
        r = self.diff(PROG_MEMMAP, 3000)
        mem = r["python"]["mem"]
        self.assertIn(bytes.fromhex("A55A2BAD"), mem)          # machine ID read
        self.assertIn(b"\xBE\x00", mem)                        # at least one access fault frame

    def test_via_timers_ifr_ier(self) -> None:
        self.diff(PROG_TIMERS, 400_000, dump=(RESULTS, 0x800))

    def test_glue_irq_levels_stop_poweroff(self) -> None:
        r = self.diff(PROG_IRQ, 6_000_000, dump=(RESULTS, 0x400))
        self.assertEqual(r["python"]["reason"], "shutdown")

    def test_rtc_pram(self) -> None:
        self.diff(PROG_RTC, 40_000_000)

    def test_pram_preset_32bit_addressing(self) -> None:
        from quadra_stage2_common import pram_addr32

        for addr32, want in ((False, bytes(256)), (True, pram_addr32())):
            with self.subTest(addr32=addr32):
                r = self.diff(PROG_PRAM, 400_000, dump=(RESULTS, 0x400), addr32=addr32)
                self.assertEqual(r["native"]["report"]["mem"][3::4], want)

    def test_adb_talk_listen_autopoll(self) -> None:
        self.diff(PROG_ADB, 3_000_000, dump=(RESULTS, 0x800))

    def test_timer_calibration_hack(self) -> None:
        self.diff(PROG_THACK, 5000)

    def test_ps2_to_adb(self) -> None:
        """Host keys/mouse through QMP -> i8042 -> SYS PS/2 translation -> ADB talk R0 (native only)."""
        import struct

        from quadra_stage2_common import QCFG_F_PS2, QCFG_F_QEMU_EXIT
        from quadra_stage2_harness import make_test_rom, qmp_send, run_quadra_native

        def key(q: str, down: bool) -> dict[str, object]:
            return {"execute": "input-send-event", "arguments": {"events": [
                {"type": "key", "data": {"down": down, "key": {"type": "qcode", "data": q}}}]}}

        def cb(sock) -> None:
            qmp_send(sock, [key("a", True), key("a", False), key("up", True), key("up", False),
                            {"execute": "input-send-event", "arguments": {"events": [
                                {"type": "rel", "data": {"axis": "x", "value": 5}},
                                {"type": "rel", "data": {"axis": "y", "value": -3}}]}},
                            {"execute": "input-send-event", "arguments": {"events": [
                                {"type": "btn", "data": {"down": True, "button": "left"}}]}}],
                     delay_s=0.4)

        img = build_program(PROG_PS2)
        nat = run_quadra_native(ram_init=img, rom=make_test_rom(ORG, STACK), max_insns=200_000_000,
                                dump=(RESULTS, 0x40), qflags=QCFG_F_PS2 | QCFG_F_QEMU_EXIT,
                                with_io=self.with_io, timeout_s=300.0, qmp_callback=cb)
        rep = nat["report"]
        self.assertIsNotNone(rep, nat["serial"])
        words = [struct.unpack_from(">I", rep["mem"], i)[0] for i in range(0, len(rep["mem"]), 4)]
        events = words[:words.index(0x99999999)] if 0x99999999 in words else words
        kbd = [w for w in events if w >> 16 == 0]
        mouse = [w for w in events if w >> 16 == 3]
        self.assertEqual([w >> 8 for w in kbd], [0x00, 0x80, 0x3E, 0xBE], [hex(w) for w in events])
        # motion (dx=+5, PS/2 dy=+3 -> ADB dy=-3, no buttons), then left button down
        self.assertEqual(mouse, [0x3FD85, 0x30080], [hex(w) for w in events])

    def test_programmers_switch(self) -> None:
        """Ctrl+Alt+F11 is one level 7 interrupt each time, also with interrupts masked and in STOP; F11 alone is not."""
        import struct

        from quadra_stage2_common import QCFG_F_PS2, QCFG_F_QEMU_EXIT, QCFG_F_TSC_CLOCK
        from quadra_stage2_harness import make_test_rom, qmp_send, run_quadra_native

        def key(q: str, down: bool) -> dict[str, object]:
            return {"execute": "input-send-event", "arguments": {"events": [
                {"type": "key", "data": {"down": down, "key": {"type": "qcode", "data": q}}}]}}

        def cb(sock) -> None:
            tap = [key("f11", True), key("f11", False)]
            qmp_send(sock, [*tap, key("ctrl", True), *tap, key("alt", True), *tap, key("alt", False), *tap, key("alt", True),
                            tap[0]], delay_s=0.2)

        img = build_program(PROG_SWITCH)
        nat = run_quadra_native(ram_init=img, rom=make_test_rom(ORG, STACK), max_insns=2_000_000_000, dump=(RESULTS, 0x20),
                                qflags=QCFG_F_PS2 | QCFG_F_QEMU_EXIT | QCFG_F_TSC_CLOCK, with_io=self.with_io,
                                timeout_s=60.0, qmp_callback=cb)
        self.assertIsNotNone(nat["report"], nat["serial"])
        words = list(struct.unpack_from(">6I", nat["report"]["mem"]))
        self.assertEqual(words, [0x1F000007, 0x11111111, 0x1F000007, 0x22222222, 2, 0x99999999], [hex(w) for w in words])


def usb_memory(reports: list[bytes], *, mouse: list[bytes] = [], spic: int = 0) -> bytes:
    """The memory of vaio_usb_hid.h after the controller finished these reports (at most 7 each) and found no more."""
    import struct

    from quadra_stage2_usb import (USB_HID_BUF, USB_HID_HEADER, USB_HID_KBD, USB_HID_MAGIC, USB_HID_MOUSE, USB_HID_PA,
                                   USB_HID_SIZE, USB_HID_TDS)

    m = bytearray(USB_HID_SIZE)
    struct.pack_into("<3I", m, USB_HID_HEADER, USB_HID_MAGIC, 2, spic)
    for k, (kind, size, done) in enumerate(((USB_HID_KBD, 8, reports), (USB_HID_MOUSE, 4, mouse))):
        assert len(done) < USB_HID_TDS
        ed, td, buf = 0x340 + 0x20 * k, 0x800 + 16 * USB_HID_TDS * k, 0x1000 + USB_HID_BUF * USB_HID_TDS * k
        struct.pack_into("<4I", m, USB_HID_HEADER + 0x10 + 16 * k, kind, *(USB_HID_PA + x for x in (ed, td, buf)))
        struct.pack_into("<4I", m, ed, size << 16 | 0x1080, USB_HID_PA + td + 16 * (USB_HID_TDS - 1),
                         USB_HID_PA + td + 16 * len(done) | 2, 0)
        for i, r in enumerate(done):
            m[buf + USB_HID_BUF * i:buf + USB_HID_BUF * i + len(r)] = r
            at = USB_HID_PA + buf + USB_HID_BUF * i
            struct.pack_into("<I", m, td + 16 * i + 4, 0 if len(r) == size else at + len(r))
    return bytes(m)


class TestQuadraStage2Usb(unittest.TestCase):
    def test_tables(self) -> None:
        """A key gives the same Mac key over USB as on the built-in keyboard."""
        from m68k_stage2_bus import PS2_SET1_TO_MAC_RAW
        from quadra_stage2_sys import PS2_E0_TO_ADB
        from quadra_stage2_usb import E0, HID_MODIFIERS, HID_TO_SET1

        self.assertEqual({sc for sc in PS2_SET1_TO_MAC_RAW if sc < 0x80} - {*HID_TO_SET1.values(), *HID_MODIFIERS}, set())
        self.assertEqual({E0 | sc for sc in PS2_E0_TO_ADB} - {*HID_TO_SET1.values(), *HID_MODIFIERS}, set())
        for usage, sc in ((0x04, 0x1E), (0x1D, 0x2C), (0x1E, 0x02), (0x27, 0x0B), (0x28, 0x1C), (0x44, 0x57), (0x45, 0x58)):
            self.assertEqual(HID_TO_SET1[usage], sc)
        self.assertEqual(len(HID_TO_SET1), len({k for k in HID_TO_SET1 if k < 0x80}))

    def test_keyboard_and_capture_button(self) -> None:
        """Ctrl+Alt+F11 from a USB keyboard, then the capture button (two serial ports' scratch registers stand in for
        the SPIC's): half pressed is nothing, pressed and released is one level 7 interrupt."""
        import struct

        from quadra_stage2_common import QCFG_F_PS2, QCFG_F_QEMU_EXIT, QCFG_F_TSC_CLOCK
        from quadra_stage2_harness import make_test_rom, qmp_send, run_quadra_native
        from quadra_stage2_usb import USB_HID_PA

        def out(port: int, v: int) -> dict[str, object]:
            return {"execute": "human-monitor-command", "arguments": {"command-line": f"o /b {port:#x} {v:#x}"}}

        half = [out(0x2EF, 0x05), out(0x301, 0x60), out(0x2EF, 0x01), out(0x2EF, 0x00)]

        def cb(sock) -> None:
            qmp_send(sock, half if want == 0 else [*half, out(0x2EF, 0x07), out(0x2EF, 0x01)], delay_s=0.2)

        # a Linux gadget sends an empty packet after each report: not "everything released"
        rep = [b"\1\0" + bytes(6), b"", b"\5\0" + bytes(6), b"", b"\5\0\x44" + bytes(5), b"", bytes(8)]
        for reports, want in ((rep, 2), ([bytes(8), b"\1\0\x44" + bytes(5), bytes(8)], 0)):
            with self.subTest(want=want):
                img = build_program(PROG_SWITCH)
                nat = run_quadra_native(
                    ram_init=img, rom=make_test_rom(ORG, STACK), max_insns=2_000_000_000 if want == 2 else 120_000_000,
                    dump=(RESULTS, 0x20), qflags=QCFG_F_PS2 | QCFG_F_QEMU_EXIT | QCFG_F_TSC_CLOCK, timeout_s=60.0,
                    qmp_callback=cb, extra=((USB_HID_PA, usb_memory(reports, spic=0x2EF)),),
                    qemu_args=("-device", "isa-serial,iobase=0x2e8,irq=5", "-device", "isa-serial,iobase=0x2fa,irq=7"))
                self.assertIsNotNone(nat["report"], nat["serial"])
                words = list(struct.unpack_from(">6I", nat["report"]["mem"]))
                full = [0x1F000007, 0x11111111, 0x1F000007, 0x22222222, 2, 0x99999999]
                self.assertEqual(words, full if want == 2 else [0] * 6, [hex(w) for w in words])


class TestQuadraStage2Crash(unittest.TestCase):
    def test_every_way_out_reaches_the_power_cycle(self) -> None:
        """`crash_s4` jumps over the subroutines of the S4 sequence (falling into them returned with a broken stack)."""
        import struct

        from m68k040_stage2 import M040_CODE_BASE
        from quadra_stage2_platform import build_quadra_stage2_binary

        for deadline in (0, 40):
            with self.subTest(deadline=deadline):
                code, labels = build_quadra_stage2_binary(panel8=True, s4_deadline_s=deadline)

                def branches(name: str, molecules: int) -> list[int]:
                    off = labels[name] - M040_CODE_BASE
                    words = struct.unpack_from(f"<{2 * molecules}I", code, off)
                    return [(w & 0x7FFFFF) << 3 for w in words[::2] if w & 0x7F800000 == 0 and w >> 31]

                self.assertEqual(branches("crash_s4", 6)[:1], [labels["vaio_s4_cycle"]])
                self.assertLess(labels["crash_shutdown"], labels["crash_s4"])


@unittest.skipUnless(_have_tools() and os.environ.get("QUADRA_ROM_TEST"), "set QUADRA_ROM_TEST=1 (slow)")
class TestQuadraStage2Rom(unittest.TestCase):
    def test_rom_checkpoints_match_python(self) -> None:
        from quadra_stage2_harness import DEFAULT_ROM, compare_checkpoints, run_quadra_native, run_quadra_python

        if not DEFAULT_ROM.exists():
            self.skipTest(f"{DEFAULT_ROM} missing")
        rom = DEFAULT_ROM.read_bytes()
        insns = int(os.environ.get("QUADRA_ROM_INSNS", "2000000"))
        every = int(os.environ.get("QUADRA_ROM_EVERY", "100000"))
        nat = run_quadra_native(rom=rom, max_insns=insns, trace_every=every, timeout_s=1800.0,
                                with_io=not os.environ.get("QUADRA_TEST_SYS_ONLY"))
        py = run_quadra_python(rom=rom, max_insns=insns, trace_every=every)
        good, bad = compare_checkpoints(nat["checkpoints"], py["checkpoints"], insns)
        self.assertIsNone(bad, f"{good} checkpoints match, then python != native: {bad}")

    def test_pram_after_rom_init(self) -> None:
        """The preset is what the ROM writes into empty PRAM except the addressing mode, the ROM
        accepts it as valid (leaves it alone), and the native machine then comes up in 32-bit mode."""
        from quadra_stage2_common import PRAM_32BIT_ADDR, pram_addr32
        from quadra_stage2_harness import DEFAULT_ROM, run_quadra_native, run_quadra_python

        if not DEFAULT_ROM.exists():
            self.skipTest(f"{DEFAULT_ROM} missing")
        rom = DEFAULT_ROM.read_bytes()
        preset = pram_addr32()
        defaults = bytearray(preset)
        defaults[PRAM_32BIT_ADDR] = 0
        # 88.7 M: the ROM has just checked PRAM; neither it nor the System has written settings of its own
        for addr32, want in ((False, bytes(defaults)), (True, preset)):
            with self.subTest(addr32=addr32):
                py = run_quadra_python(rom=rom, max_insns=88_710_000, addr32=addr32)
                # 0xF0..0xFF: the ROM's boot log, wiped only together with invalid PRAM
                self.assertEqual(bytes(py["bus"].pram)[:0xF0].hex(), want[:0xF0].hex())
        for addr32 in (False, True):                             # MMU32Bit
            with self.subTest(addr32=addr32, native=True):
                nat = run_quadra_native(rom=rom, max_insns=100_000_000, addr32=addr32, dump=(0xCB0, 4),
                                        timeout_s=1800.0)
                self.assertEqual(nat["report"]["mem"][2], int(addr32))


if __name__ == "__main__":
    unittest.main()
