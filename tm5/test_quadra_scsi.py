"""Unit tests for quadra_scsi (QEMU scsi-bus.c + scsi-disk.c "scsi-hd" port).

Expected bytes are derived by hand from the QEMU 11.1 C sources
(hw/scsi/scsi-bus.c, hw/scsi/scsi-disk.c, scsi/utils.c) with the q800
compat props applied.
"""

import unittest

import quadra_scsi as qs
from quadra_scsi import (CHECK_CONDITION, GOOD, SCSI_DMA_BUF_SIZE, SCSI_XFER_FROM_DEV,
                         SCSI_XFER_NONE, SCSI_XFER_TO_DEV, SCSIBus, SCSIHardDisk,
                         scsi_cdb_length, scsi_req_new)


class FakeHBA:
    """Records the SCSIBusInfo callbacks; behaves like a polled ESP."""

    def __init__(self):
        self.events = []
        self.pending = None      # (req, length) awaiting the HBA DMA
        self.data_in = bytearray()
        self.data_out = b""
        self.out_pos = 0
        self.completed = None

    def transfer_data(self, req, length):
        self.events.append(("data", length))
        self.pending = (req, length)

    def complete(self, req, resid):
        self.events.append(("complete", req.status, resid))
        self.completed = (req.status, resid)

    def request_cancelled(self, req):
        self.events.append(("cancelled",))


def make(nsectors=2048, fill=None, **kw):
    if fill is None:
        img = bytearray((i * 7 + (i >> 9)) & 0xFF for i in range(nsectors * 512))
    else:
        img = bytearray([fill]) * (nsectors * 512)
    hba = FakeHBA()
    bus = SCSIBus(hba)
    dev = SCSIHardDisk(img, **kw)
    bus.attach(dev, 0)
    bus.reset()   # machine reset at power-on (qemu_system_reset)
    return hba, bus, dev, img


def run(hba, bus, cdb, lun=0, data_out=b"", target=0):
    """Drive a command the way esp.c does; return (status, data_in, req)."""
    hba.events.clear()
    hba.pending = None
    hba.completed = None
    hba.data_in = bytearray()
    hba.data_out = bytes(data_out)
    hba.out_pos = 0
    dev = bus.device_find(0, target, lun)
    req = scsi_req_new(dev, 0, lun, bytes(cdb), hba)
    datalen = req.enqueue()
    if datalen != 0:
        req.continue_()
    while hba.pending is not None:
        r, length = hba.pending
        hba.pending = None
        buf = r.get_buf()
        if r.cmd.mode == SCSI_XFER_FROM_DEV:
            hba.data_in += buf[:length]
        else:
            chunk = hba.data_out[hba.out_pos:hba.out_pos + length]
            buf[:len(chunk)] = chunk
            hba.out_pos += length
        r.continue_()
    assert hba.completed is not None, hba.events
    return hba.completed[0], bytes(hba.data_in), req


def clear_ua(hba, bus):
    st, _, _ = run(hba, bus, [0, 0, 0, 0, 0, 0])
    assert st == CHECK_CONDITION
    run(hba, bus, [3, 0, 0, 0, 18, 0])


def sense_of(hba, bus, lun=0):
    st, data, _ = run(hba, bus, [3, 0, 0, 0, 18, 0], lun=lun)
    assert st == GOOD
    return data


class TestCdbHelpers(unittest.TestCase):
    def test_cdb_length(self):
        self.assertEqual(scsi_cdb_length(b"\x00"), 6)
        self.assertEqual(scsi_cdb_length(b"\x28"), 10)
        self.assertEqual(scsi_cdb_length(b"\x5a"), 10)
        self.assertEqual(scsi_cdb_length(b"\x88"), 16)
        self.assertEqual(scsi_cdb_length(b"\xa8"), 12)
        self.assertEqual(scsi_cdb_length(b"\x60"), -1)
        self.assertEqual(scsi_cdb_length(b"\xc0"), -1)

    def test_parse_read6_zero_means_256(self):
        hba, bus, dev, _ = make()
        req = scsi_req_new(dev, 0, 0, bytes([0x08, 0x01, 0x02, 0x03, 0, 0]), hba)
        self.assertEqual(req.cmd.xfer, 256 * 512)
        self.assertEqual(req.cmd.lba, 0x010203)
        self.assertEqual(req.cmd.mode, SCSI_XFER_FROM_DEV)
        self.assertEqual(req.residual, 256 * 512)


class TestUnitAttention(unittest.TestCase):
    def test_power_on_ua_then_request_sense(self):
        hba, bus, dev, _ = make()
        self.assertEqual(dev.unit_attention, qs.SENSE_CODE["RESET"])
        st, data, req = run(hba, bus, [0, 0, 0, 0, 0, 0])
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(data, b"")
        self.assertIsInstance(req, qs.UnitAttentionReq)
        self.assertTrue(dev.sense_is_ua)
        st, data, req = run(hba, bus, [3, 0, 0, 0, 18, 0])
        self.assertEqual(st, GOOD)
        self.assertIsInstance(req, qs.TargetReq)
        self.assertEqual(data, bytes([0x70, 0, 0x06, 0, 0, 0, 0, 0x0A, 0, 0, 0, 0,
                                      0x29, 0x00, 0, 0, 0, 0]))
        self.assertEqual(hba.events, [("data", 18), ("complete", GOOD, 0)])
        st, _, _ = run(hba, bus, [0, 0, 0, 0, 0, 0])
        self.assertEqual(st, GOOD)
        # REQUEST SENSE with nothing pending -> emulated NO SENSE
        data = sense_of(hba, bus)
        self.assertEqual(data, bytes([0x70, 0, 0, 0, 0, 0, 0, 0x0A] + [0] * 10))

    def test_inquiry_does_not_consume_ua(self):
        hba, bus, dev, _ = make()
        st, data, _ = run(hba, bus, [0x12, 0, 0, 0, 36, 0])
        self.assertEqual(st, GOOD)
        self.assertEqual(dev.unit_attention.key, 6)
        st, _, _ = run(hba, bus, [0x25] + [0] * 9)
        self.assertEqual(st, CHECK_CONDITION)

    def test_first_request_sense_gets_ua_check_condition(self):
        # REQUEST SENSE is *not* exempt until the UA has been reported once.
        hba, bus, dev, _ = make()
        st, data, _ = run(hba, bus, [3, 0, 0, 0, 18, 0])
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(data, b"")
        self.assertEqual(sense_of(hba, bus)[12:14], b"\x29\x00")

    def test_descriptor_sense(self):
        hba, bus, dev, _ = make()
        run(hba, bus, [0, 0, 0, 0, 0, 0])
        st, data, _ = run(hba, bus, [3, 1, 0, 0, 252, 0])
        self.assertEqual(data, bytes([0x72, 0x06, 0x29, 0x00, 0, 0, 0, 0]))

    def test_bus_reset_cancels_and_posts_ua(self):
        hba, bus, dev, _ = make()
        clear_ua(hba, bus)
        req = scsi_req_new(dev, 0, 0, bytes([0x28, 0, 0, 0, 0, 0, 0, 0, 4, 0]), hba)
        self.assertEqual(req.enqueue(), 4 * 512)
        self.assertEqual(dev.requests, [req])
        hba.events.clear()
        bus.reset()
        self.assertEqual(hba.events, [("cancelled",)])
        self.assertTrue(req.io_canceled)
        self.assertEqual(dev.requests, [])
        req.continue_()  # ignored after cancel
        self.assertEqual(hba.events, [("cancelled",)])
        self.assertEqual(dev.unit_attention, qs.SENSE_CODE["RESET"])


class TestInquiry(unittest.TestCase):
    def test_standard_inquiry(self):
        hba, bus, dev, _ = make()
        st, data, req = run(hba, bus, [0x12, 0, 0, 0, 36, 0])
        self.assertEqual(st, GOOD)
        self.assertEqual(len(data), 36)
        self.assertEqual(data[0:8], bytes([0x00, 0x00, 0x05, 0x12, 31, 0, 0, 0x10]))
        self.assertEqual(data[8:16], b" SEAGATE")
        self.assertEqual(data[16:32], b"          ST225N")
        self.assertEqual(data[32:36], b"1.0 ")
        self.assertEqual(req.residual, 0)

    def test_inquiry_transfers_full_allocation_length(self):
        hba, bus, dev, _ = make()
        st, data, _ = run(hba, bus, [0x12, 0, 0, 0, 255, 0])
        self.assertEqual(len(data), 255)
        self.assertEqual(data[4], 250)
        self.assertEqual(data[36:], bytes(219))
        st, data, _ = run(hba, bus, [0x12, 0, 0, 0, 5, 0])
        self.assertEqual(data, bytes([0, 0, 5, 0x12, 31]))

    def test_vpd_pages(self):
        hba, bus, dev, _ = make()
        clear_ua(hba, bus)
        _, data, _ = run(hba, bus, [0x12, 1, 0x00, 0, 255, 0])
        self.assertEqual(data[:9], bytes([0, 0, 0, 5, 0x00, 0x83, 0xB0, 0xB1, 0xB2]))
        _, data, _ = run(hba, bus, [0x12, 1, 0x83, 0, 255, 0])
        self.assertEqual(data[:11], bytes([0, 0x83, 0, 7, 2, 0, 0, 3]) + b"hd0")
        _, data, _ = run(hba, bus, [0x12, 1, 0xB2, 0, 8, 0])
        self.assertEqual(data, bytes([0, 0xB2, 0, 4, 0, 0xE0, 2, 0]))
        _, data, _ = run(hba, bus, [0x12, 1, 0xB0, 0, 64, 0])
        self.assertEqual(data[3], 0x3C)
        self.assertEqual(data[4], 1)
        self.assertEqual(int.from_bytes(data[8:12], "big"), 0x7FFFFFFF // 512)
        self.assertEqual(int.from_bytes(data[20:24], "big"), (1 << 30) // 512)
        self.assertEqual(int.from_bytes(data[28:32], "big"), 8)
        st, _, _ = run(hba, bus, [0x12, 1, 0x80, 0, 255, 0])  # no serial
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(sense_of(hba, bus)[12], 0x24)
        st, _, _ = run(hba, bus, [0x12, 0, 0x80, 0, 255, 0])  # page w/o EVPD
        self.assertEqual(st, CHECK_CONDITION)

    def test_other_lun_uses_target_ops(self):
        hba, bus, dev, _ = make()
        clear_ua(hba, bus)
        self.assertIs(bus.device_find(0, 0, 3), dev)  # LUN fallback
        self.assertIsNone(bus.device_find(0, 1, 0))
        st, data, req = run(hba, bus, [0x12, 0, 0, 0, 36, 0], lun=3)
        self.assertIsInstance(req, qs.TargetReq)
        self.assertEqual(st, GOOD)
        self.assertEqual(data, bytes([0x7F]) + bytes(35))
        st, _, _ = run(hba, bus, [0, 0, 0, 0, 0, 0], lun=3)
        self.assertEqual(st, CHECK_CONDITION)
        data = sense_of(hba, bus, lun=0)
        self.assertEqual((data[2], data[12], data[13]), (5, 0x25, 0))
        _, data, _ = run(hba, bus, [3, 0, 0, 0, 18, 0], lun=3)
        self.assertEqual((data[2], data[12]), (5, 0x25))

    def test_report_luns(self):
        hba, bus, dev, _ = make()
        st, data, _ = run(hba, bus, [0xA0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0])
        self.assertEqual(st, GOOD)  # REPORT LUNS is UA-exempt
        self.assertEqual(data, bytes([0, 0, 0, 8]) + bytes(12))
        st, _, _ = run(hba, bus, [0xA0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0])
        self.assertEqual(st, CHECK_CONDITION)


class TestReadCapacityAndIO(unittest.TestCase):
    def test_read_capacity(self):
        hba, bus, dev, _ = make(nsectors=2048)
        clear_ua(hba, bus)
        st, data, _ = run(hba, bus, [0x25] + [0] * 9)
        self.assertEqual(st, GOOD)
        self.assertEqual(data, bytes([0, 0, 0x07, 0xFF, 0, 0, 0x02, 0]))
        st, data, _ = run(hba, bus, [0x9E, 0x10] + [0] * 8 + [0, 0, 0, 32, 0, 0])
        self.assertEqual(data[:16], bytes([0] * 6 + [0x07, 0xFF, 0, 0, 2, 0, 0, 0, 0x80, 0]))
        self.assertEqual(len(data), 32)

    def test_read10_chunks_and_data(self):
        hba, bus, dev, img = make(nsectors=2048)
        clear_ua(hba, bus)
        st, data, req = run(hba, bus, [0x28, 0, 0, 0, 0, 10, 0, 0x01, 0x2C, 0])  # 300 blk @10
        self.assertEqual(st, GOOD)
        self.assertEqual(data, bytes(img[10 * 512:310 * 512]))
        self.assertEqual(hba.events, [("data", SCSI_DMA_BUF_SIZE), ("data", 22528),
                                      ("complete", GOOD, 0)])
        self.assertEqual(req.residual, 0)

    def test_read6_zero_length_is_256_blocks(self):
        hba, bus, dev, img = make(nsectors=2048)
        clear_ua(hba, bus)
        st, data, _ = run(hba, bus, [0x08, 0, 0, 5, 0, 0])
        self.assertEqual(st, GOOD)
        self.assertEqual(data, bytes(img[5 * 512:261 * 512]))
        st, data, _ = run(hba, bus, [0x08, 0, 0, 7, 1, 0])
        self.assertEqual(data, bytes(img[7 * 512:8 * 512]))

    def test_read_lba_out_of_range_and_zero_length(self):
        hba, bus, dev, _ = make(nsectors=64)
        clear_ua(hba, bus)
        st, _, _ = run(hba, bus, [0x28, 0, 0, 0, 0, 63, 0, 0, 2, 0])
        self.assertEqual(st, CHECK_CONDITION)
        d = sense_of(hba, bus)
        self.assertEqual((d[2], d[12], d[13]), (5, 0x21, 0))
        st, data, req = run(hba, bus, [0x28, 0, 0, 0, 0, 64, 0, 0, 0, 0])
        self.assertEqual((st, data, req.cmd.mode), (GOOD, b"", SCSI_XFER_NONE))
        # READ(6) with LUN bits set in byte 1 -> INVALID FIELD (scsi_version 5)
        st, _, _ = run(hba, bus, [0x08, 0x20, 0, 0, 1, 0])
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(sense_of(hba, bus)[12], 0x24)

    def test_write10_round_trip(self):
        hba, bus, dev, img = make(nsectors=2048)
        clear_ua(hba, bus)
        payload = bytes((i * 13 + 5) & 0xFF for i in range(300 * 512))
        st, _, req = run(hba, bus, [0x2A, 0, 0, 0, 0, 20, 0, 0x01, 0x2C, 0], data_out=payload)
        self.assertEqual(st, GOOD)
        self.assertEqual(req.cmd.mode, SCSI_XFER_TO_DEV)
        self.assertEqual(hba.events, [("data", SCSI_DMA_BUF_SIZE), ("data", 22528),
                                      ("complete", GOOD, 0)])
        self.assertEqual(bytes(img[20 * 512:320 * 512]), payload)
        st, data, _ = run(hba, bus, [0x28, 0, 0, 0, 0, 20, 0, 0x01, 0x2C, 0])
        self.assertEqual(data, payload)

    def test_enqueue_return_values(self):
        hba, bus, dev, _ = make()
        clear_ua(hba, bus)
        r = scsi_req_new(dev, 0, 0, bytes([0x2A, 0, 0, 0, 0, 0, 0, 0, 2, 0]), hba)
        self.assertEqual(r.enqueue(), -1024)
        r.cancel()
        r = scsi_req_new(dev, 0, 0, bytes([0x28, 0, 0, 0, 0, 0, 0, 0, 2, 0]), hba)
        self.assertEqual(r.enqueue(), 1024)
        r.cancel()
        r = scsi_req_new(dev, 0, 0, bytes([0x00] * 6), hba)
        self.assertEqual(r.enqueue(), 0)
        self.assertEqual(r.status, GOOD)

    def test_write_protected(self):
        hba, bus, dev, img = make(read_only=True)
        clear_ua(hba, bus)
        st, _, _ = run(hba, bus, [0x0A, 0, 0, 0, 1, 0], data_out=bytes(512))
        self.assertEqual(st, CHECK_CONDITION)
        d = sense_of(hba, bus)
        self.assertEqual((d[2], d[12]), (7, 0x27))
        _, data, _ = run(hba, bus, [0x1A, 0, 0, 0, 4, 0])
        self.assertEqual(data[2], 0x90)


class TestModeSense(unittest.TestCase):
    MODE_3F = bytes(
        [103, 0x00, 0x10, 0x08,                         # header (dpofua)
         0, 0, 0x08, 0x00, 0, 0, 0x02, 0x00,            # block descriptor
         0x00, 0x02, 0x00, 0x00,                        # page 0 (Apple quirk)
         0x01, 0x0A, 0x80] + [0] * 9 +                  # R/W error recovery
        [0x04, 0x16, 0, 0, 2, 16, 0, 0, 2, 0, 0, 2, 0, 200, 0xFF, 0xFF, 0xFF,
         0, 0, 0, 0x15, 0x18, 0, 0] +                   # rigid disk geometry
        [0x05, 0x1E, 0x13, 0x88, 16, 63, 0x02, 0, 0, 2, 0, 2, 0, 2, 0, 1, 1,
         0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0x15, 0x18, 0, 0] +  # flexible disk
        [0x08, 0x12, 0x04] + [0] * 17)                  # caching (WCE)

    def test_mode_sense6_all_pages(self):
        hba, bus, dev, _ = make(nsectors=2048)
        clear_ua(hba, bus)
        self.assertEqual(len(self.MODE_3F), 104)
        st, data, _ = run(hba, bus, [0x1A, 0, 0x3F, 0, 0xFF, 0])
        self.assertEqual(st, GOOD)
        self.assertEqual(len(data), 255)  # full allocation length is sent
        self.assertEqual(data[:104], self.MODE_3F)
        self.assertEqual(data[104:], bytes(151))

    def test_mode_sense6_page0_and_page30(self):
        hba, bus, dev, _ = make(nsectors=2048)
        clear_ua(hba, bus)
        _, data, _ = run(hba, bus, [0x1A, 0x08, 0x00, 0, 0xFF, 0])  # DBD
        self.assertEqual(data[:8], bytes([7, 0, 0x10, 0, 0x00, 0x02, 0, 0]))
        _, data, _ = run(hba, bus, [0x1A, 0, 0x40, 0, 0xFF, 0])  # changeable
        self.assertEqual(data[:16], bytes([15, 0, 0x10, 8, 0, 0, 8, 0, 0, 0, 2, 0,
                                           0, 2, 0xFF, 0xFF]))
        # Page 0x30 ("APPLE COMPUTER, INC") is scsi-cd only -> INVALID FIELD
        st, data, _ = run(hba, bus, [0x1A, 0, 0x30, 0, 0xFF, 0])
        self.assertEqual((st, data), (CHECK_CONDITION, b""))
        d = sense_of(hba, bus)
        self.assertEqual((d[2], d[12]), (5, 0x24))
        st, _, _ = run(hba, bus, [0x1A, 0, 0xC0, 0, 0xFF, 0])  # saved values
        d = sense_of(hba, bus)
        self.assertEqual((st, d[12]), (CHECK_CONDITION, 0x39))

    def test_mode_sense10(self):
        hba, bus, dev, _ = make(nsectors=2048)
        clear_ua(hba, bus)
        _, data, _ = run(hba, bus, [0x5A, 0, 0x08, 0, 0, 0, 0, 0, 40, 0])
        self.assertEqual(len(data), 40)
        self.assertEqual(data[:8], bytes([0, 34, 0, 0x10, 0, 0, 0, 8]))
        self.assertEqual(data[16:20], bytes([0x08, 0x12, 0x04, 0]))

    def test_mode_select(self):
        hba, bus, dev, _ = make(nsectors=2048)
        clear_ua(hba, bus)
        # MODE SELECT(6), PF=0 (allowed by the Apple quirk), bd + page 0
        param = bytes([0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 2, 0, 0x00, 0x02, 0xAB, 0xCD])
        st, _, _ = run(hba, bus, [0x15, 0, 0, 0, len(param), 0], data_out=param)
        self.assertEqual(st, GOOD)
        # caching page with WCE cleared is accepted and applied
        param = bytes([0, 0, 0, 0, 0x08, 0x12] + [0] * 18)
        st, _, _ = run(hba, bus, [0x15, 0x10, 0, 0, len(param), 0], data_out=param)
        self.assertEqual(st, GOOD)
        self.assertFalse(dev.write_cache)
        # changing a non-changeable bit -> INVALID PARAM
        param = bytes([0, 0, 0, 0, 0x01, 0x0A, 0x00] + [0] * 9)
        st, _, _ = run(hba, bus, [0x15, 0x10, 0, 0, len(param), 0], data_out=param)
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(sense_of(hba, bus)[12], 0x26)


class TestMiscCommands(unittest.TestCase):
    def setUp(self):
        self.hba, self.bus, self.dev, self.img = make(nsectors=2048)
        clear_ua(self.hba, self.bus)

    def status(self, cdb, data_out=b""):
        return run(self.hba, self.bus, cdb, data_out=data_out)[0]

    def asc(self):
        return sense_of(self.hba, self.bus)[12]

    def test_good_no_data_commands(self):
        for cdb in ([0x1B, 0, 0, 0, 1, 0],               # START STOP UNIT
                    [0x1E, 0, 0, 0, 1, 0],               # PREVENT REMOVAL
                    [0x35] + [0] * 9,                    # SYNCHRONIZE CACHE
                    [0x2B, 0, 0, 0, 0x07, 0xFF, 0, 0, 0, 0],  # SEEK(10)
                    [0x16, 0, 0, 0, 0, 0],               # RESERVE(6)
                    [0x17, 0, 0, 0, 0, 0],               # RELEASE(6)
                    [0x2F, 0, 0, 0, 0, 0, 0, 0, 8, 0],   # VERIFY(10), BYTCHK=0
                    [0x04, 0, 0, 0, 0, 0]):              # FORMAT UNIT
            self.assertEqual(self.status(cdb), GOOD, cdb)

    def test_qemu_unsupported_opcodes(self):
        for cdb in ([0x01, 0, 0, 0, 0, 0],               # REZERO UNIT
                    [0x0B, 0, 0, 0, 0, 0],               # SEEK(6)
                    [0x1D, 0x04, 0, 0, 0, 0],            # SEND DIAGNOSTIC
                    [0x37, 0, 0, 0, 0, 0, 0, 0, 4, 0]):  # READ DEFECT DATA
            self.assertEqual(self.status(cdb), CHECK_CONDITION, cdb)
            self.assertEqual(self.asc(), 0x20, cdb)
        self.assertEqual(self.status([0x60] + [0] * 9), CHECK_CONDITION)
        self.assertEqual(self.asc(), 0x20)

    def test_invalid_field_paths(self):
        self.assertEqual(self.status([0x2B, 0, 0, 0, 0x08, 0, 0, 0, 0, 0]), CHECK_CONDITION)
        self.assertEqual(self.asc(), 0x21)
        self.assertEqual(self.status([0x2F, 0x02, 0, 0, 0, 0, 0, 0, 1, 0]), CHECK_CONDITION)
        self.assertEqual(self.asc(), 0x24)
        self.assertEqual(self.status([0x25, 0, 0, 0, 0, 1, 0, 0, 0, 0]), CHECK_CONDITION)
        self.assertEqual(self.asc(), 0x24)

    def test_format_unit_with_parameter_list(self):
        self.assertEqual(self.status([0x04, 0x10, 0, 0, 0, 0], data_out=bytes(4)), GOOD)

    def test_write_same(self):
        pat = bytes(range(256)) * 2
        st = self.status([0x41, 0, 0, 0, 0, 100, 0, 0, 3, 0], data_out=pat)
        self.assertEqual(st, GOOD)
        self.assertEqual(bytes(self.img[100 * 512:103 * 512]), pat * 3)
        st = self.status([0x41, 0, 0, 0, 0, 100, 0, 0, 2, 0], data_out=bytes(512))
        self.assertEqual(st, GOOD)
        self.assertEqual(bytes(self.img[100 * 512:102 * 512]), bytes(1024))

    def test_cancel_mid_read(self):
        dev, hba = self.dev, self.hba
        hba.events.clear()
        req = scsi_req_new(dev, 0, 0, bytes([0x28, 0, 0, 0, 0, 0, 0, 0x02, 0, 0]), hba)
        req.enqueue()
        req.continue_()
        self.assertEqual(hba.events, [("data", SCSI_DMA_BUF_SIZE)])
        req.cancel()
        self.assertEqual(hba.events[-1], ("cancelled",))
        req.cancel()  # not enqueued any more: no-op
        self.assertEqual(len(hba.events), 2)


if __name__ == "__main__":
    unittest.main()
