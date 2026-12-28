/*
 * USB boot keyboards and mice for Stage-2 systems without a USB driver of their own (the 68040 Quadra).
 *
 * The x86 loader does the slow part: it starts each OHCI controller, walks the hubs, sets every boot-protocol keyboard and
 * mouse up, and queues their interrupt IN transfers.  The controllers keep running through the hand-over to Stage-2,
 * which only reads finished reports from DRAM and queues the transfers again (quadra_stage2_usb.py).  A device plugged
 * in later is not seen until the next start.
 *
 * Include after pci_read32/pci_read16/pci_write16 and io_delay_ms; call usb_hid_setup() after ohci_bios_handoff().
 * Register rules for the ALi M5237 as in dross/user/usbd/src/ohci/engine.rs: HcFmInterval only after the software reset.
 *
 * Memory at `pa` (USB_HID_SIZE = 0x2000 bytes, one DRAM region owned by this driver and reserved in the layout):
 *   0x0000 HCCA of controller 0    0x0100 HCCA of controller 1
 *   0x0200 header: magic, number of endpoints, running controllers, region size (USB_HID_SIZE);
 *          from 0x210 per endpoint: type, ED, first TD, first buffer
 *   0x0300 endpoint descriptors    0x0400 control TDs    0x0500 setup packet    0x0600 control data
 *   0x0800 interrupt TDs: 8 of 16 bytes per endpoint
 *   0x1000 report buffers: 8 of 64 bytes per endpoint
 *
 * Every descriptor, transfer and buffer is bounded inside `pa..pa+USB_HID_SIZE`; a controller that ends with no
 * HID endpoint (or on a failed setup) is stopped cleanly (interrupts off, HCFS reset, list registers cleared), so
 * no DMA is left running there.  The header is published last, so Stage-2 never sees a half-built queue.
 */
#ifndef VAIO_USB_HID_H
#define VAIO_USB_HID_H

#define USB_HID_MAGIC 0x44494855U /* "UHID" */
#define USB_HID_SIZE 0x2000U
#define USB_HID_EPS 4U
#define USB_HID_TDS 8U
#define USB_HID_BUF 64U
#define USB_HID_KBD 1U
#define USB_HID_MOUSE 2U
#define USB_HID_HDR_MAGIC 0x00U
#define USB_HID_HDR_EPS 0x04U
#define USB_HID_HDR_HCS 0x08U
#define USB_HID_HDR_SIZE 0x0CU
#define USB_HID_HDR_FIRST 0x10U
#define USB_HID_ED0 0x340U /* endpoint k ED at ED0 + 0x20*k (ED 0/1 are the control EDs at 0x300/0x320) */
#define USB_HID_TD0 0x800U
#define USB_HID_BUF0 0x1000U

/* All bounds above must fit in the region Stage-2 validates. */
typedef char usb_hid_region_check[(USB_HID_BUF0 + USB_HID_BUF * USB_HID_TDS * USB_HID_EPS <= USB_HID_SIZE) ? 1 : -1];

typedef volatile uint32_t vu32;
typedef struct {
    vu32 *op;          /* controller registers */
    uint32_t pa;       /* the memory above */
    uint32_t hcca;
    vu32 *ctl;         /* control ED: info, tail, head, next */
    uint32_t next_addr;
} usb_hc_t;

static uint32_t usb_hid_count, usb_hid_devices, usb_hid_hcs_running, usb_hid_init_resets;
static uint32_t usb_lost; /* a device that is there did not answer: worth another start of the controller */
static uint32_t usb_notes, usb_note[8][3]; /* the first failed control transfers: device and request, value, end state */

static void usb_zero(uint32_t pa, uint32_t len) {
    for (uint32_t i = 0; i < len; i += 4U) *(vu32 *)(uintptr_t)(pa + i) = 0U;
}

/* One control transfer on endpoint 0; returns the bytes moved in the data stage, or -1. */
static int usb_control(usb_hc_t *h, uint32_t addr, uint32_t low, uint32_t mps, uint8_t type, uint8_t req, uint16_t value,
                       uint16_t index, uint16_t len) {
    vu32 *ed = h->ctl;
    uint32_t td = h->pa + 0x400U, setup = h->pa + 0x500U, data = h->pa + 0x600U, n = 0;
    vu32 *t = (vu32 *)(uintptr_t)td;
    *(vu32 *)(uintptr_t)setup = (uint32_t)type | ((uint32_t)req << 8) | ((uint32_t)value << 16);
    *(vu32 *)(uintptr_t)(setup + 4U) = (uint32_t)index | ((uint32_t)len << 16);
    uint32_t info = addr | (low << 13) | (mps << 16);
    ed[0] = info | 0x4000U; /* skipped while it changes */
    io_delay_ms(2);
#define USB_TD(flags, buf, size)                                                        \
    do {                                                                                \
        t[4U * n] = 0xF0E00000U | (flags); /* not accessed, no interrupt */             \
        t[4U * n + 1U] = (size) ? (buf) : 0U;                                           \
        t[4U * n + 2U] = td + 16U * (n + 1U);                                           \
        t[4U * n + 3U] = (size) ? (buf) + (size) - 1U : 0U;                             \
        n++;                                                                            \
    } while (0)
    USB_TD(0x02000000U, setup, 8U);                                                     /* SETUP, DATA0 */
    if (len) USB_TD(0x03040000U | ((type & 0x80U) ? 0x00100000U : 0x00080000U), data, (uint32_t)len);
    USB_TD(0x03000000U | ((len && (type & 0x80U)) ? 0x00080000U : 0x00100000U), 0U, 0U); /* status, DATA1 */
#undef USB_TD
    ed[2] = td;
    ed[1] = td + 16U * n;
    ed[0] = info;
    h->op[0x08 >> 2] = 2U; /* control list filled */
    for (uint32_t ms = 0; ms < 500U; ms++) {
        uint32_t head = ed[2];
        if (head & 1U) break; /* halted */
        if ((head & ~0xFU) == td + 16U * n) {
            uint32_t at = len ? t[5] : 0U;
            return (int)(len == 0U ? 0U : at ? at - data : len);
        }
        io_delay_ms(1);
    }
    ed[0] = info | 0x4000U;
    io_delay_ms(2);
    if (usb_notes < 8U) {
        uint32_t at = (ed[2] & ~0xFU) - td, *e = usb_note[usb_notes++];
        e[0] = (addr << 24) | ((uint32_t)type << 16) | ((uint32_t)req << 8) | len;
        e[1] = ((uint32_t)value << 16) | index;
        /* halted: the condition code of the transfer before HeadP; else still waiting for the device */
        e[2] = (at << 16) | ((ed[2] & 1U) << 8) | (at >= 16U && at <= 48U ? t[(at - 16U) / 4U] >> 28 : 0xFFU);
    }
    ed[2] = ed[1];
    return -1;
}

/* Queue the reports of one boot-protocol interface. */
static void usb_hid_endpoint(usb_hc_t *h, uint32_t type, uint32_t addr, uint32_t low, uint32_t ep, uint32_t mps) {
    uint32_t k = usb_hid_count;
    if (k >= USB_HID_EPS || mps == 0U || mps > USB_HID_BUF || ep == 0U || ep > 15U) return;
    if (type != USB_HID_KBD && type != USB_HID_MOUSE) return;
    if (mps < 8U) mps = 8U; /* OHCI full-speed ED MPS minimum, as dross/user/usbd open()/retarget() clamp it */
    uint32_t ed_pa = h->pa + USB_HID_ED0 + 0x20U * k;
    uint32_t td = h->pa + USB_HID_TD0 + 16U * USB_HID_TDS * k;
    uint32_t buf = h->pa + USB_HID_BUF0 + USB_HID_BUF * USB_HID_TDS * k;
    vu32 *t = (vu32 *)(uintptr_t)td, *ed = (vu32 *)(uintptr_t)ed_pa;
    for (uint32_t i = 0; i < USB_HID_TDS; i++) {
        t[4U * i] = 0xF0F40000U; /* IN, short reports are fine, toggle from the ED, no interrupt */
        t[4U * i + 1U] = buf + USB_HID_BUF * i;
        t[4U * i + 2U] = td + 16U * ((i + 1U) % USB_HID_TDS);
        t[4U * i + 3U] = buf + USB_HID_BUF * i + mps - 1U;
    }
    ed[0] = addr | (ep << 7) | (2U << 11) | (low << 13) | (mps << 16);
    ed[1] = td + 16U * (USB_HID_TDS - 1U);
    ed[2] = td;
    ed[3] = 0U;
    /* Every 8 ms, each endpoint in frames of its own, as Linux spreads them: the M5237 did not get to the second one of a
     * list whose first has nothing to say. */
    for (uint32_t f = 2U * k; f < 32U; f += 8U) ((vu32 *)(uintptr_t)h->hcca)[f] = ed_pa;
    vu32 *e = (vu32 *)(uintptr_t)(h->pa + 0x200U + USB_HID_HDR_FIRST + 16U * k);
    e[0] = type;
    e[1] = ed_pa;
    e[2] = td;
    e[3] = buf;
    usb_hid_count = k + 1U;
}

static void usb_hub(usb_hc_t *h, uint32_t addr, uint32_t mps, uint32_t depth);

typedef struct {
    uint8_t type, iface, ep, mps;
} usb_hid_iface_t;

/* Walk every interface descriptor in a configuration (the Pi gadget puts CDC-ECM first, then HID keyboard/mouse),
 * collecting boot-protocol HID interrupt-IN endpoints.  `*cls_io` starts as the device class and becomes 9 if an
 * interface is a hub.  Bounded by `max` entries; descriptor lengths and the `got` end are checked. */
static uint32_t usb_parse_config(const volatile uint8_t *d, uint32_t got, uint32_t *cls_io,
                                 usb_hid_iface_t *hid, uint32_t max) {
    uint32_t n = 0, cur = 0, iface = 0;
    for (uint32_t at = 0; at + 2U <= got && d[at] >= 2U && at + d[at] <= got; at += d[at]) {
        const volatile uint8_t *p = d + at;
        if (p[1] == 4U && p[0] >= 9U) {
            iface = p[2];
            cur = (p[3] == 0U && p[5] == 3U && p[6] == 1U && (p[7] == 1U || p[7] == 2U)) ? p[7] : 0U;
            if (p[5] == 9U) *cls_io = 9U;
        } else if (p[1] == 5U && p[0] >= 7U && cur && (p[2] & 0x80U) && (p[3] & 3U) == 3U && n < max) {
            hid[n].type = (uint8_t)cur;
            hid[n].iface = (uint8_t)iface;
            hid[n].ep = p[2] & 15U;
            hid[n].mps = (p[5] & 7U) ? 0U : p[4];
            n++;
            cur = 0;
        }
    }
    return n;
}

/* A device in the default state after a port reset.  Returns 0 if it did not answer. */
static int usb_device(usb_hc_t *h, uint32_t low, uint32_t depth) {
    const volatile uint8_t *d = (const volatile uint8_t *)(uintptr_t)(h->pa + 0x600U);
    if (usb_control(h, 0, low, 8, 0x80, 6, 0x0100, 0, 8) < 8) return 0;
    uint32_t mps = d[7], cls = d[4], addr = h->next_addr;
    if (mps != 8U && mps != 16U && mps != 32U && mps != 64U) return 0;
    if (usb_control(h, 0, low, mps, 0x00, 5, (uint16_t)addr, 0, 0) < 0) return 0;
    h->next_addr++;
    usb_hid_devices++;
    io_delay_ms(5);
    int got = usb_control(h, addr, low, mps, 0x80, 6, 0x0200, 0, 9);
    if (got < 9) {
        usb_lost = 1U;
        return 1;
    }
    uint32_t total = (uint32_t)d[2] | ((uint32_t)d[3] << 8), conf = d[5];
    if (total > 0x200U) total = 0x200U;
    got = usb_control(h, addr, low, mps, 0x80, 6, 0x0200, 0, (uint16_t)total);
    if (got < 9) {
        usb_lost = 1U;
        return 1;
    }
    /* the descriptors go before the next transfer overwrites them */
    usb_hid_iface_t hid[USB_HID_EPS];
    uint32_t n = usb_parse_config(d, (uint32_t)got, &cls, hid, USB_HID_EPS);
    if (n == 0U && cls != 9U) return 1; /* nothing for us: left unconfigured */
    if (usb_control(h, addr, low, mps, 0x00, 9, (uint16_t)conf, 0, 0) < 0) {
        usb_lost = 1U;
        return 1;
    }
    if (cls == 9U) {
        usb_hub(h, addr, mps, depth);
        return 1;
    }
    io_delay_ms(50); /* a Linux gadget starts its functions after it has answered SET_CONFIGURATION */
    for (uint32_t i = 0; i < n; i++) {
        /* SET_IDLE 0: reports on changes only; optional.  SET_PROTOCOL: boot reports; if refused, most devices send them
         * anyway, so the endpoint is used in any case. */
        usb_control(h, addr, low, mps, 0x21, 0x0A, 0, hid[i].iface, 0);
        for (uint32_t tries = 0; tries < 3U; tries++) {
            if (usb_control(h, addr, low, mps, 0x21, 0x0B, 0, hid[i].iface, 0) >= 0) break;
            io_delay_ms(20);
        }
        usb_hid_endpoint(h, hid[i].type, addr, low, hid[i].ep, hid[i].mps);
    }
    return 1;
}

static uint32_t usb_hub_status(usb_hc_t *h, uint32_t addr, uint32_t mps, uint32_t port) {
    if (usb_control(h, addr, 0, mps, 0xA3, 0, 0, (uint16_t)port, 4) < 4) return 0U;
    return *(vu32 *)(uintptr_t)(h->pa + 0x600U);
}

static void usb_hub(usb_hc_t *h, uint32_t addr, uint32_t mps, uint32_t depth) {
    const volatile uint8_t *d = (const volatile uint8_t *)(uintptr_t)(h->pa + 0x600U);
    if (depth >= 5U) return;
    if (usb_control(h, addr, 0, mps, 0xA0, 6, 0x2900, 0, 9) < 7) {
        usb_lost = 1U;
        return;
    }
    uint32_t ports = d[2], good = 2U * d[5];
    if (ports > 15U) ports = 15U;
    for (uint32_t p = 1; p <= ports; p++) usb_control(h, addr, 0, mps, 0x23, 3, 8, (uint16_t)p, 0); /* power */
    io_delay_ms(good < 100U ? 100U : good);
    for (uint32_t p = 1; p <= ports; p++) {
        for (uint32_t tries = 0; tries < 2U; tries++) {
            uint32_t s = usb_hub_status(h, addr, mps, p);
            if (!(s & 1U)) break;
            usb_control(h, addr, 0, mps, 0x23, 3, 4, (uint16_t)p, 0); /* reset */
            for (uint32_t ms = 0; ms < 200U; ms += 10U) {
                io_delay_ms(10);
                s = usb_hub_status(h, addr, mps, p);
                if (s & 0x00100000U) break;
            }
            usb_control(h, addr, 0, mps, 0x23, 1, 20, (uint16_t)p, 0); /* reset change */
            usb_control(h, addr, 0, mps, 0x23, 1, 16, (uint16_t)p, 0); /* connect change */
            io_delay_ms(12);
            if ((s & 3U) == 3U && usb_device(h, (s >> 9) & 1U, depth + 1U)) break;
            if (tries == 1U) usb_lost = 1U;
            usb_control(h, addr, 0, mps, 0x23, 1, 1, (uint16_t)p, 0); /* off, or it would answer at address 0 */
        }
    }
}

static uint32_t usb_root_reset(vu32 *port) {
    for (uint32_t pulse = 0; pulse < 5U; pulse++) { /* the root hub ends a reset after 10 ms; a device wants 50 */
        *port = 0x00100000U;
        *port = 0x10U;
        for (uint32_t ms = 0; ms < 30U && !(*port & 0x00100000U); ms++) io_delay_ms(1);
    }
    uint32_t s = *port;
    *port = 0x001F0000U;
    io_delay_ms(12);
    return s;
}

/* Stop one controller cleanly: interrupts off, HCFS reset, no list processing or DMA (Linux ohci_stop's
 * ohci_usb_reset sequence, as in dross/user/usbd/src/ohci/engine.rs stop()).  The ports are reset with it. */
static int usb_controller_stop(vu32 *op) {
    op[0x14 >> 2] = 0xFFFFFFFFU; /* HcInterruptDisable = all */
    op[0x0C >> 2] = 0xFFFFFFFFU; /* HcInterruptStatus = all (W1C) */
    op[0x10 >> 2] = 0U;          /* HcInterruptEnable = 0 */
    op[0x04 >> 2] = op[0x04 >> 2] & 0x200U; /* HCFS=reset, keep only RWC; clears PLE/IE/CLE/BLE */
    (void)op[0x04 >> 2];
    io_delay_ms(3); /* an in-flight transfer ends within the frame */
    op[0x18 >> 2] = 0U; /* HcHCCA = 0: no periodic/service DMA */
    op[0x20 >> 2] = 0U; /* HcControlHeadED = 0 */
    op[0x28 >> 2] = 0U; /* HcBulkHeadED = 0 */
    op[0x40 >> 2] = 0U; /* HcPeriodicStart = 0 */
    op[0x0C >> 2] = 0xFFFFFFFFU;
    uint32_t state = op[0x04 >> 2];
    return (state & 0xC0U) == 0U && (op[0x10 >> 2] & 0x80000000U) == 0U;
}

/* PCI 10b9:5237 (ALi M5237) is the controller Linux's drivers/usb/host/ohci-pci.c assigns
 * OHCI_QUIRK_INITRESET to; the VAIO's two OHCI functions are both 10b9:5237 (docs/HARDWARE.md).  In
 * drivers/usb/host/ohci-hcd.c ohci_run(), the quirk writes hc_control's reset state after HCR, before
 * programming the head EDs/HCCA/HcFmInterval/HcPeriodicStart, and a bogus frame-register readback retries
 * the whole sequence once (even without a static quirk). */
static uint32_t usb_is_m5237(uint32_t id) {
    return ((id & 0xFFFFU) == 0x10B9U && (id >> 16) == 0x5237U) ? 1U : 0U;
}

/* One start of a controller and a look at all its ports.  `initreset` is Linux's OHCI_QUIRK_INITRESET. */
static void usb_controller(vu32 *op, uint32_t pa, uint32_t hc, uint32_t initreset) {
    usb_hc_t h = {op, pa, pa + 0x100U * hc, (vu32 *)(uintptr_t)(pa + 0x300U + 0x20U * hc), 1U};
    h.ctl[0] = 0x4000U;
    h.ctl[1] = h.ctl[2] = pa + 0x400U;
    h.ctl[3] = 0U;
    op[0x14 >> 2] = 0xFFFFFFFFU;
    op[0x04 >> 2] = op[0x04 >> 2] & 0x200U; /* USBRESET */
    (void)op[0x04 >> 2];
    io_delay_ms(50);
    /* Linux OHCI_QUIRK_INITRESET: write HcControl's reset state after HCR, before the frame registers.  The
     * M5237 needs this on its first attempt, not only after a failed readback (as dross usbd engine run() does
     * with its dynamic check). */
    uint32_t quirk = initreset ? 1U : 0U;
    uint32_t counted = 0U;
    for (;;) {
        op[0x08 >> 2] = 1U; /* software reset: 10 us, and then operational within 2 ms */
        for (uint32_t i = 0; i < 1000U; i++) {
            if ((op[0x08 >> 2] & 1U) == 0U) break;
            io_delay_ms(1);
        }
        if (quirk) {
            op[0x04 >> 2] = op[0x04 >> 2] & 0x200U; /* reset state, keep RWC */
            (void)op[0x04 >> 2];
            if (!counted) {
                usb_hid_init_resets++;
                counted = 1U;
            }
        }
        op[0x20 >> 2] = (uint32_t)(uintptr_t)h.ctl;
        op[0x28 >> 2] = 0U;
        op[0x18 >> 2] = h.hcca;
        op[0x34 >> 2] = ((op[0x34 >> 2] ^ 0x80000000U) & 0x80000000U)
                      | (((6U * (0x2EDFU - 210U)) / 7U) << 16) | 0x2EDFU;
        op[0x40 >> 2] = (9U * 0x2EDFU) / 10U;
        if ((op[0x34 >> 2] & 0x3FFF0000U) != 0U && op[0x40 >> 2] != 0U) break;
        if (quirk) break; /* still not taking after the quirk reset: do not loop forever */
        quirk = 1U;       /* bogus readback: enable the quirk and retry once, as ohci-hcd.c does */
    }
    op[0x04 >> 2] = (op[0x04 >> 2] & 0x200U) | 0x97U; /* operational, periodic and control lists */
    op[0x0C >> 2] = 0xFFFFFFFFU;                       /* clear stale interrupt status */
    uint32_t a = (op[0x48 >> 2] & ~0x1000U) | 0x800U, ports = a & 15U, good = 2U * (a >> 24);
    op[0x48 >> 2] = a;
    op[0x50 >> 2] = 0x00010000U; /* global power on */
    op[0x4C >> 2] = (a & 0x200U) ? 0U : 0xFFFF0000U;
    for (uint32_t p = 0; p < ports; p++) op[(0x54 >> 2) + p] = 0x100U;
    io_delay_ms(good < 100U ? 100U : good);
    for (uint32_t p = 0; p < ports; p++) {
        vu32 *port = &op[(0x54 >> 2) + p];
        for (uint32_t tries = 0; tries < 2U && (*port & 1U); tries++) {
            uint32_t s = usb_root_reset(port);
            if ((s & 3U) == 3U && usb_device(&h, (s >> 9) & 1U, 0U)) break;
            if (tries == 1U) usb_lost = 1U;
            *port = 1U; /* off */
        }
    }
    h.ctl[0] = 0x4000U;
}

/* All controllers; returns the number of keyboards and mice found (at most USB_HID_EPS). */
static uint32_t usb_hid_setup(uint32_t pa) {
    uint32_t hc = 0;
    usb_hid_count = usb_hid_devices = usb_hid_hcs_running = usb_hid_init_resets = usb_notes = 0;
    /* The loader owns one bounded, 256-byte-aligned region below the VAIO's ACPI-safe DRAM limit. */
    if ((pa & 0xFFU) != 0U || pa < 0x00010000U || pa > 0x06E00000U - USB_HID_SIZE) return 0U;
    usb_zero(pa, USB_HID_SIZE);
    for (uint8_t dev = 0; dev < 32U && hc < 2U; dev++) {
        uint32_t id = pci_read32(0, dev, 0, 0x00);
        if ((id & 0xFFFFU) == 0xFFFFU || (pci_read32(0, dev, 0, 0x08) >> 8) != 0x0C0310U) continue;
        uint32_t m5237 = usb_is_m5237(id);
        uint32_t bar = pci_read32(0, dev, 0, 0x10) & ~0xFU;
        if (bar == 0U) continue;
        pci_write16(0, dev, 0, 0x04, (uint16_t)(pci_read16(0, dev, 0, 0x04) | 6U)); /* memory, bus master */
        uint32_t before = usb_hid_count;
        vu32 *op = (vu32 *)(uintptr_t)bar;
        for (uint32_t tries = 0; tries < 3U; tries++) {
            usb_lost = 0U;
            usb_controller(op, pa, hc, m5237);
            if (usb_hid_count != before) break; /* reports are queued: this controller stays running */
            (void)usb_controller_stop(op);       /* nothing to serve here: leave it quiet */
            if (usb_lost == 0U) break;
        }
        if (usb_hid_count != before) usb_hid_hcs_running++;
        hc++;
    }
    vu32 *head = (vu32 *)(uintptr_t)(pa + 0x200U);
    head[USB_HID_HDR_EPS >> 2] = usb_hid_count;
    head[USB_HID_HDR_HCS >> 2] = usb_hid_hcs_running;
    head[USB_HID_HDR_SIZE >> 2] = USB_HID_SIZE;
    head[USB_HID_HDR_MAGIC >> 2] = USB_HID_MAGIC; /* published last: Stage-2 never sees a half-built queue */
    return usb_hid_count;
}

#endif
