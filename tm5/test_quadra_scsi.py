"""Unit tests for quadra_scsi (QEMU scsi-bus.c + scsi-disk.c "scsi-hd"/"scsi-cd" port).

Expected bytes are derived by hand from the QEMU 11.1 C sources
(hw/scsi/scsi-bus.c, hw/scsi/scsi-disk.c, scsi/utils.c) with the q800
compat props applied.
"""

import unittest

import quadra_scsi as qs
from quadra_scsi import (CHECK_CONDITION, GOOD, SCSI_DMA_BUF_SIZE, SCSI_XFER_FROM_DEV,
                         SCSI_XFER_NONE, SCSI_XFER_TO_DEV, SCSIBus, SCSICDROM,
                         SCSIHardDisk, scsi_cdb_length, scsi_req_new)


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



# ---------------------------------------------------------------------------
# scsi-cd (SCSICDROM)
# ---------------------------------------------------------------------------
# The QEMU_*_CD_TRACE tables were captured from real qemu-system-m68k 11.1.0
# (-M q800 -accel qtest, Quadra 800 ROM, ESP registers driven directly over
# the qtest protocol: SELATN non-DMA, PIO TI, ICCS, MSGACC).  Each command
# that ended in CHECK CONDITION was followed by REQUEST SENSE(18), whose
# key/asc/ascq is the last column.  Data is (transfer length, hex with
# trailing zero bytes stripped) or the SHA-1 of the transfer.
#   EMPTY: no -drive / -device at all -> default empty "scsi0-cd2" at ID 2.
#   ISO:   -drive file=t.iso,format=raw,if=scsi,index=2,media=cdrom,
#          readonly=on with t.iso = cd_image() (150 sectors of 2048).
# The commands run back to back from power-on (first one sees the reset UA).
QEMU_EMPTY_CD_TRACE = [
    ('000000000000', 2, 0, '', '062900'),
    ('1a003f00ff00', 0, 255,
     '69000000010a802000000000000000000812040000000000000000000000000000000000'
     '0e0e00000000000000000000000000002a143b007fff2d002260000208000b0000000b00'
     '0b00301e00000000000000004150504c4520434f4d50555445522c20494e43202020'
     , None),
    ('1a083f00ff00', 0, 255,
     '69000000010a802000000000000000000812040000000000000000000000000000000000'
     '0e0e00000000000000000000000000002a143b007fff2d002260000208000b0000000b00'
     '0b00301e00000000000000004150504c4520434f4d50555445522c20494e43202020'
     , None),
    ('1a007f00ff00', 0, 255,
     '69000000010a800000000000000000000812040000000000000000000000000000000000'
     '0e0e00000000000000000000000000002a14000000000000000000000000000000000000'
     '0000301e'
     , None),
    ('1a00ff00ff00', 2, 0, '', '053900'),
    ('1a000100ff00', 0, 255, '0f000000010a8020', None),
    ('1a000800ff00', 0, 255, '17000000081204', None),
    ('1a000e00ff00', 0, 255, '130000000e0e', None),
    ('1a002a00ff00', 0, 255, '190000002a143b007fff2d002260000208000b0000000b000b', None),
    ('1a003000ff00', 0, 255,
     '23000000301e00000000000000004150504c4520434f4d50555445522c20494e43202020'
     , None),
    ('1a083000ff00', 0, 255,
     '23000000301e00000000000000004150504c4520434f4d50555445522c20494e43202020'
     , None),
    ('1a000000ff00', 2, 0, '', '052400'),
    ('1a000400ff00', 2, 0, '', '052400'),
    ('5a003f00000000010000', 0, 256,
     '006c000000000000010a8020000000000000000008120400000000000000000000000000'
     '000000000e0e00000000000000000000000000002a143b007fff2d002260000208000b00'
     '00000b000b00301e00000000000000004150504c4520434f4d50555445522c20494e4320'
     '2020'
     , None),
    ('5a083f00000000010000', 0, 256,
     '006c000000000000010a8020000000000000000008120400000000000000000000000000'
     '000000000e0e00000000000000000000000000002a143b007fff2d002260000208000b00'
     '00000b000b00301e00000000000000004150504c4520434f4d50555445522c20494e4320'
     '2020'
     , None),
    ('5a003000000000010000', 0, 256,
     '0026000000000000301e00000000000000004150504c4520434f4d50555445522c20494e'
     '43202020'
     , None),
    ('120100002400', 0, 36, '050000020083', None),
    ('120180002400', 2, 0, '', '052400'),
    ('120183002400', 0, 36, '0583000d0200000973637369302d636432', None),
    ('1201b0002400', 2, 0, '', '052400'),
    ('120001002400', 2, 0, '', '052400'),
    ('120000006000', 0, 96,
     '058005125b0000104d4154534849544143442d524f4d2043522d383030352020312e306b'
     , None),
    ('12000000ff00', 0, 255,
     '05800512fa0000104d4154534849544143442d524f4d2043522d383030352020312e306b'
     , None),
    ('43000000000000000c00', 2, 0, '', '023a00'),
    ('43020000000000000c00', 2, 0, '', '023a00'),
    ('43000100000000000c00', 2, 0, '', '023a00'),
    ('43000200000000003000', 2, 0, '', '023a00'),
    ('46000000000000002800', 0, 40,
     '000000240000000000000308001000000008000000010b08000000010100000000030b04'
     '39'
     , None),
    ('4a010000100000000800', 0, 8, '00040410', None),
    ('4a000000100000000800', 2, 0, '', '052400'),
    ('4a010000000000000800', 0, 8, '00008010', None),
    ('bd0000000000000000080000', 0, 8, '000000000001', None),
    ('51000000000000002200', 2, 0, '', '023a00'),
    ('ad000000000000000000080400', 2, 0, '', '023a00'),
    ('ad0000000000000000ff000400', 2, 0, '', '023a00'),
    ('2b000000000000000000', 2, 0, '', '023a00'),
    ('35000000000000000000', 2, 0, '', '023a00'),
    ('a00000000000000010000000', 0, 16, '00000008', None),
    ('28000000000000000100', 2, 0, '', '023a00'),
    ('080000000100', 2, 0, '', '023a00'),
    ('ff0000000000', 2, 0, '', '052000'),
    ('1b0000000200', 0, 0, '', None),
    ('1b0000000300', 0, 0, '', None),
    ('1e0000000100', 0, 0, '', None),
    ('1b0000000200', 2, 0, '', '025302'),
    ('1e0000000000', 0, 0, '', None),
    ('1b0000000200', 0, 0, '', None),
    ('1b0000000300', 0, 0, '', None),
    ('000000000000', 2, 0, '', '023a00'),
    ('1a002a00ff00', 0, 255, '190000002a143b007fff2d002260000208000b0000000b000b', None),
    ('ac000000000000000100000000', 2, 0, '', '023a00'),
    ('bb0000000000000000000000', 2, 0, '', '023a00'),
    ('be000000000000000100000000', 2, 0, '', '023a00'),
    ('1a003f00ff00', 0, 255,
     '69000000010a802000000000000000000812040000000000000000000000000000000000'
     '0e0e00000000000000000000000000002a143b007fff2d002260000208000b0000000b00'
     '0b00301e00000000000000004150504c4520434f4d50555445522c20494e43202020'
     , None),
    ('1e0000000100', 0, 0, '', None),
    ('1a002a00ff00', 0, 255, '190000002a143b007fff2f002260000208000b0000000b000b', None),
    ('5a002a00000000010000', 0, 256,
     '001c0000000000002a143b007fff2f002260000208000b0000000b000b'
     , None),
    ('1a00ea00ff00', 2, 0, '', '053900'),
]

QEMU_ISO_CD_TRACE = [
    ('000000000000', 2, 0, '', '062900'),
    ('000000000000', 0, 0, '', None),
    ('25000000000000000000', 0, 8, '00000095000008', None),
    ('1a003f00ff00', 0, 255,
     '710000080000009600000800010a80200000000000000000081204000000000000000000'
     '00000000000000000e0e00000000000000000000000000002a143b007fff2d0022600002'
     '08000b0000000b000b00301e00000000000000004150504c4520434f4d50555445522c20'
     '494e43202020'
     , None),
    ('1a083f00ff00', 0, 255,
     '69000000010a802000000000000000000812040000000000000000000000000000000000'
     '0e0e00000000000000000000000000002a143b007fff2d002260000208000b0000000b00'
     '0b00301e00000000000000004150504c4520434f4d50555445522c20494e43202020'
     , None),
    ('1a003000ff00', 0, 255,
     '23000000301e00000000000000004150504c4520434f4d50555445522c20494e43202020'
     , None),
    ('1a000100ff00', 0, 255, '170000080000009600000800010a8020', None),
    ('5a003f00000000010000', 0, 256,
     '00740000000000080000009600000800010a802000000000000000000812040000000000'
     '0000000000000000000000000e0e00000000000000000000000000002a143b007fff2d00'
     '2260000208000b0000000b000b00301e00000000000000004150504c4520434f4d505554'
     '45522c20494e43202020'
     , None),
    ('5a083f00000000010000', 0, 256,
     '006c000000000000010a8020000000000000000008120400000000000000000000000000'
     '000000000e0e00000000000000000000000000002a143b007fff2d002260000208000b00'
     '00000b000b00301e00000000000000004150504c4520434f4d50555445522c20494e4320'
     '2020'
     , None),
    ('43000000000000000c00', 0, 12, '00120101001401', None),
    ('43020000000000001400', 0, 20, '0012010100140100000002000016aa00000004', None),
    ('430000000000aa001400', 0, 20, '000a01010016aa0000000096', None),
    ('43000000000002001400', 2, 0, '', '052400'),
    ('43000100000000000c00', 0, 12, '000a0101', None),
    ('43000200000000003000', 0, 48,
     '002e0101011400a000000000010000011400a100000000010000011400a2000000000000'
     '9601140001'
     , None),
    ('43020200000000003000', 0, 48,
     '002e0101011400a000000000010000011400a100000000010000011400a2000000000004'
     '0001140001000000000002'
     , None),
    ('46000000000000002800', 0, 40,
     '000000240000000800000308001000000008010000010b08000000010100000000030b04'
     '39'
     , None),
    ('4a010000100000000800', 0, 8, '000404100002', None),
    ('51000000000000002200', 0, 34, '00200e0101010120', None),
    ('ad000000000000000000080400', 2, 0, '', '053000'),
    ('ad0000000000000000ff000400', 2, 0, '', '053000'),
    ('bd0000000000000000080000', 0, 8, '000000000001', None),
    ('28000000000000000100', 0, 2048, 'sha1=c6c8c13ef715c488f5ba1cfd2fd75e9d9ea187de', None),
    ('28000000009500000100', 0, 2048, 'sha1=dc3fda1a331003c7c4a058b07bb98acbce8a547a', None),
    ('28000000009600000100', 2, 0, '', '052100'),
    ('28000000009500000200', 2, 0, '', '052100'),
    ('080000000100', 0, 2048, 'sha1=c6c8c13ef715c488f5ba1cfd2fd75e9d9ea187de', None),
    ('a80000000001000000010000', 0, 2048, 'sha1=cc93e054230065173da4afb4da23ff53cfa1c040', None),
    ('2b000000009500000000', 0, 0, '', None),
    ('2b000000009600000000', 2, 0, '', '052100'),
    ('35000000000000000000', 0, 0, '', None),
    ('2f000000000000000100', 0, 0, '', None),
    ('1b0000000200', 0, 0, '', None),
    ('000000000000', 2, 0, '', '023a00'),
    ('4a010000100000000800', 0, 8, '000404100001', None),
    ('1b0000000300', 0, 0, '', None),
    ('000000000000', 0, 0, '', None),
    ('4a010000100000000800', 0, 8, '000404100002', None),
    ('1e0000000100', 0, 0, '', None),
    ('1b0000000200', 2, 0, '', '055302'),
    ('1e0000000000', 0, 0, '', None),
    ('1a002a00ff00', 0, 255,
     '2100000800000096000008002a143b007fff2d002260000208000b0000000b000b'
     , None),
]


TUR = [0, 0, 0, 0, 0, 0]
REQ_SENSE = [3, 0, 0, 0, 18, 0]


def cd_image():
    return bytes(((o * 7 + o // 2048) & 0xFF) for o in range(150 * 2048))


def make_cd(image=None, **kw):
    hba = FakeHBA()
    bus = SCSIBus(hba)
    dev = SCSICDROM(image, **kw)
    bus.attach(dev, 2)
    bus.reset()
    return hba, bus, dev


def fixed_sense(key, asc, ascq):
    return bytes([0x70, 0, key, 0, 0, 0, 0, 0x0A, 0, 0, 0, 0, asc, ascq, 0, 0, 0, 0])


class TestCDROMAgainstQEMUTrace(unittest.TestCase):
    """Replays the captured real-QEMU command streams through the model."""

    def replay(self, trace, image):
        import hashlib
        hba, bus, dev = make_cd(image)
        for cdb_hex, status, length, data, sense in trace:
            with self.subTest(cdb=cdb_hex):
                st, got, _ = run(hba, bus, bytes.fromhex(cdb_hex), target=2)
                self.assertEqual(st, status)
                self.assertEqual(len(got), length)
                if data.startswith("sha1="):
                    self.assertEqual("sha1=" + hashlib.sha1(got).hexdigest(), data)
                else:
                    self.assertEqual(got.rstrip(b"\0").hex(), data)
                if sense is not None:
                    st2, sd, _ = run(hba, bus, REQ_SENSE, target=2)
                    self.assertEqual(st2, GOOD)
                    self.assertEqual(bytes([sd[2], sd[12], sd[13]]).hex(), sense)

    def test_empty_drive_trace(self):
        self.replay(QEMU_EMPTY_CD_TRACE, None)

    def test_iso_trace(self):
        self.replay(QEMU_ISO_CD_TRACE, cd_image())


class TestEmptyCDROM(unittest.TestCase):
    """Default q800 "scsi0-cd2": scsi-cd at ID 2 with no medium."""

    def setUp(self):
        self.hba, self.bus, self.dev = make_cd()

    def cmd(self, cdb):
        return run(self.hba, self.bus, cdb, target=2)

    def sense(self):
        st, data, _ = self.cmd(REQ_SENSE)
        self.assertEqual(st, GOOD)
        return data

    def test_realize_and_reset_state(self):
        dev = self.dev
        self.assertEqual(dev.type, qs.TYPE_ROM)
        self.assertTrue(dev.removable)
        self.assertEqual(dev.blocksize, 2048)
        self.assertEqual((dev.logical_block_size, dev.physical_block_size), (512, 512))
        self.assertEqual(dev._nb_sectors(), 0)
        self.assertFalse(dev._blk_is_inserted())
        self.assertFalse(dev._blk_is_available())
        self.assertEqual(dev.max_lba, 0)
        self.assertEqual(dev.scsi_version, 5)
        self.assertFalse(dev.media_changed)   # no change_media_cb at realize
        self.assertFalse(dev.media_event)
        self.assertEqual(dev.quirks, 0b1111)
        self.assertEqual(dev.device_id, "scsi0-cd2")
        self.assertEqual(dev.unit_attention, qs.SENSE_CODE["RESET"])
        fresh = SCSICDROM()
        self.assertEqual(fresh.unit_attention, qs.SENSE_CODE["NO_SENSE"])  # realize: no UA

    def test_inquiry(self):
        st, data, _ = self.cmd([0x12, 0, 0, 0, 36, 0])
        self.assertEqual(st, GOOD)
        self.assertEqual(data, bytes([0x05, 0x80, 0x05, 0x12, 0x1F, 0x00, 0x00, 0x10])
                         + b"MATSHITA" + b"CD-ROM CR-8005  " + b"1.0k")
        # INQUIRY is UA-exempt: the reset UA is still pending.
        self.assertEqual(self.dev.unit_attention, qs.SENSE_CODE["RESET"])
        st, data, _ = self.cmd([0x12, 0, 0, 0, 96, 0])
        self.assertEqual(len(data), 96)
        self.assertEqual(data[4], 96 - 5)
        st, data, _ = self.cmd([0x12, 1, 0, 0, 36, 0])        # VPD 00
        self.assertEqual(data[:6], bytes([0x05, 0x00, 0x00, 0x02, 0x00, 0x83]))
        st, data, _ = self.cmd([0x12, 1, 0x83, 0, 36, 0])     # VPD 83
        self.assertEqual(data[:17], bytes([0x05, 0x83, 0x00, 0x0D, 0x02, 0, 0, 9]) + b"scsi0-cd2")
        for page in (0x80, 0xB0):                             # no serial; B0 not for ROM
            st, _, _ = self.cmd([0x12, 1, page, 0, 36, 0])
            self.assertEqual(st, CHECK_CONDITION)

    def test_tur_sequence_after_reset(self):
        # 1st TUR: UNIT ATTENTION, POWER ON/RESET (no data, CHECK CONDITION)
        st, data, req = self.cmd(TUR)
        self.assertEqual((st, data), (CHECK_CONDITION, b""))
        self.assertIsInstance(req, qs.UnitAttentionReq)
        self.assertEqual(self.sense(), fixed_sense(0x06, 0x29, 0x00))
        # media_changed is false, so no MEDIUM CHANGED UA follows.
        self.assertEqual(self.dev.unit_attention, qs.SENSE_CODE["NO_SENSE"])
        # 2nd TUR and later: NOT READY, MEDIUM NOT PRESENT
        for _ in range(2):
            st, _, req = self.cmd(TUR)
            self.assertEqual(st, CHECK_CONDITION)
            self.assertIsInstance(req, qs.DiskEmulateReq)
            self.assertEqual(self.sense(), fixed_sense(0x02, 0x3A, 0x00))
        # Sense is consumed: emulated REQUEST SENSE -> NO SENSE
        self.assertEqual(self.sense(), fixed_sense(0, 0, 0))
        st, data, _ = self.cmd([3, 1, 0, 0, 18, 0])           # descriptor format
        self.assertEqual(data, bytes([0x72]) + bytes(17))
        st, data, _ = self.cmd([3, 0, 0, 0, 0, 0])            # allocation length 0
        self.assertEqual((st, data), (GOOD, b""))

    def test_request_sense_first(self):
        st, data, req = self.cmd(REQ_SENSE)
        self.assertEqual((st, data), (CHECK_CONDITION, b""))
        self.assertIsInstance(req, qs.UnitAttentionReq)
        self.assertEqual(self.sense(), fixed_sense(0x06, 0x29, 0x00))
        self.assertEqual(self.sense(), fixed_sense(0, 0, 0))

    def test_rom_boot_probe_read6(self):
        # The Quadra ROM (in QEMU, empirically) polls ID 2 with READ(6) 1 block.
        st, _, req = self.cmd([0x08, 0, 0, 0, 1, 0])
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(req.cmd.xfer, 2048)
        self.assertEqual(self.dev.sense[:14], fixed_sense(0x06, 0x29, 0x00)[:14])
        for _ in range(3):
            st, _, req = self.cmd([0x08, 0, 0, 0, 1, 0])
            self.assertEqual(st, CHECK_CONDITION)
            self.assertIsInstance(req, qs.DiskDMAReq)
            self.assertEqual(self.dev.sense[:14], fixed_sense(0x02, 0x3A, 0x00)[:14])

    def test_read_capacity_no_medium(self):
        st, _, _ = self.cmd([0x25] + [0] * 9)                 # eats the reset UA
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(self.sense(), fixed_sense(0x06, 0x29, 0x00))
        st, data, _ = self.cmd([0x25] + [0] * 9)
        self.assertEqual((st, data), (CHECK_CONDITION, b""))
        # blk_is_available fails before blk_get_geometry: NO MEDIUM, not LUN_NOT_READY
        self.assertEqual(self.sense(), fixed_sense(0x02, 0x3A, 0x00))

    def test_no_medium_commands(self):
        self.cmd(TUR)
        for cdb in ([0x43, 0, 0, 0, 0, 0, 0, 0, 12, 0],      # READ TOC
                    [0x28, 0, 0, 0, 0, 0, 0, 0, 1, 0],       # READ(10)
                    [0x51, 0, 0, 0, 0, 0, 0, 0, 34, 0],      # READ DISC INFORMATION
                    [0xAD, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0, 0],  # READ DVD STRUCTURE
                    [0x2A, 0, 0, 0, 0, 0, 0, 0, 1, 0],       # WRITE(10)
                    [0x2B] + [0] * 9, [0x35] + [0] * 9,      # SEEK, SYNC CACHE
                    [0xBE, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # READ CD (unsupported)
                    [0xAC, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # GET PERFORMANCE
                    [0x02, 0, 0, 0, 0, 0]):                  # unknown opcode
            with self.subTest(op=hex(cdb[0])):
                st, _, _ = self.cmd(cdb)
                self.assertEqual(st, CHECK_CONDITION)
                self.assertEqual(self.sense(), fixed_sense(0x02, 0x3A, 0x00))
        # Unparseable CDB (group 7) never reaches the device: INVALID OPCODE.
        self.assertEqual(self.cmd([0xFF, 0, 0, 0, 0, 0])[0], CHECK_CONDITION)
        self.assertEqual(self.sense(), fixed_sense(0x05, 0x20, 0x00))

    def test_mode_sense(self):
        self.cmd(TUR)
        expect_all = bytes.fromhex(
            "69000000"                                        # no block descriptor
            "010a" "80200000000000000000"                     # R/W error recovery
            "0812" "04" + "00" * 17 +                         # caching, WCE
            "0e0e" + "00" * 14 +                              # audio control
            "2a14" "3b007fff2d00226000020800" "0b0000000b000b00"  # capabilities
            "301e" + "00" * 8 + "4150504c4520434f4d50555445522c20494e43202020")
        self.assertEqual(len(expect_all), 0x69 + 1)
        for dbd in (0, 8):  # no medium: never a block descriptor
            st, data, _ = self.cmd([0x1A, dbd, 0x3F, 0, 0xFF, 0])
            self.assertEqual(st, GOOD)
            self.assertEqual(data, expect_all + bytes(255 - len(expect_all)))
        st, data, _ = self.cmd([0x5A, 0, 0x3F, 0, 0, 0, 0, 1, 0, 0])
        self.assertEqual(data[:8], bytes([0, 0x6C, 0, 0, 0, 0, 0, 0]))
        self.assertEqual(data[8:8 + 0x69 - 3], expect_all[4:])
        # Apple vendor page alone; changeable values; saved values; bad pages
        st, data, _ = self.cmd([0x1A, 0, 0x30, 0, 0xFF, 0])
        self.assertEqual(data[:6], bytes([0x23, 0, 0, 0, 0x30, 0x1E]))
        self.assertEqual(data[14:36], b"APPLE COMPUTER, INC   ")
        st, data, _ = self.cmd([0x1A, 0, 0x7F, 0, 0xFF, 0])
        self.assertEqual(data[4:8], bytes([0x01, 0x0A, 0x80, 0x00]))
        st, _, _ = self.cmd([0x1A, 0, 0xFF, 0, 0xFF, 0])
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(self.sense(), fixed_sense(0x05, 0x39, 0x00))
        for page in (0x00, 0x04, 0x05):  # vendor-specific page is TYPE_DISK only
            st, _, _ = self.cmd([0x1A, 0, page, 0, 0xFF, 0])
            self.assertEqual(st, CHECK_CONDITION)
            self.assertEqual(self.sense(), fixed_sense(0x05, 0x24, 0x00))

    def test_mmc_commands(self):
        self.cmd(TUR)
        st, data, _ = self.cmd([0x46, 0, 0, 0, 0, 0, 0, 0, 40, 0])
        self.assertEqual(data, bytes.fromhex(
            "00000024" "0000" "0000" "0000" "0308" "0010" "0000" "0008" "0000"
            "0001" "0b08" "00000001" "01000000" "0003" "0b04" "39000000"))
        st, data, _ = self.cmd([0x4A, 1, 0, 0, 0x10, 0, 0, 0, 8, 0])
        self.assertEqual(data, bytes([0, 4, 4, 0x10, 0, 0, 0, 0]))   # no change, no media
        st, data, _ = self.cmd([0x4A, 1, 0, 0, 0x00, 0, 0, 0, 8, 0])
        self.assertEqual(data, bytes([0, 0, 0x80, 0x10, 0, 0, 0, 0]))
        st, _, _ = self.cmd([0x4A, 0, 0, 0, 0x10, 0, 0, 0, 8, 0])   # asynchronous
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(self.sense(), fixed_sense(0x05, 0x24, 0x00))
        st, data, _ = self.cmd([0xBD, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0])
        self.assertEqual(data, bytes([0, 0, 0, 0, 0, 1, 0, 0]))

    def test_tray(self):
        self.cmd(TUR)
        def status(cdb):
            return self.cmd(cdb)[0]
        self.assertEqual(status([0x1B, 0, 0, 0, 2, 0]), GOOD)     # eject
        self.assertTrue(self.dev.tray_open)
        st, data, _ = self.cmd([0x4A, 1, 0, 0, 0x10, 0, 0, 0, 8, 0])
        self.assertEqual(data[4:6], bytes([0, qs.MS_TRAY_OPEN]))
        self.assertEqual(status([0x1B, 0, 0, 0, 3, 0]), GOOD)     # load
        self.assertFalse(self.dev.tray_open)
        self.assertEqual(status([0x1E, 0, 0, 0, 1, 0]), GOOD)     # prevent removal
        st, data, _ = self.cmd([0x1A, 0, 0x2A, 0, 0xFF, 0])
        self.assertEqual(data[10], 0x2F)                          # p[4]: locked bit
        self.assertEqual(status([0x1B, 0, 0, 0, 2, 0]), CHECK_CONDITION)
        self.assertEqual(self.sense(), fixed_sense(0x02, 0x53, 0x02))  # not inserted
        self.assertEqual(status([0x1E, 0, 0, 0, 0, 0]), GOOD)
        self.assertEqual(status([0x1B, 0, 0, 0, 2, 0]), GOOD)
        self.bus.reset()                                          # closes/unlocks tray
        self.assertFalse(self.dev.tray_open)
        self.assertFalse(self.dev.tray_locked)

    def test_host_media_change_callbacks(self):
        # Source-derived (scsi_cd_change_media_cb / unit_attention_reported):
        # host inserts a medium while the reset UA is still pending.
        dev = self.dev
        dev.image = cd_image()       # blk_insert_bs, then change_media_cb(true)
        dev.change_media_cb(True)
        self.assertTrue(dev.media_changed)
        self.assertEqual(dev.unit_attention, qs.SENSE_CODE["RESET"])  # higher precedence
        self.assertEqual(self.cmd(TUR)[0], CHECK_CONDITION)
        self.assertEqual(self.sense(), fixed_sense(0x06, 0x29, 0x00))
        self.assertEqual(self.cmd(TUR)[0], CHECK_CONDITION)
        self.assertEqual(self.sense(), fixed_sense(0x06, 0x28, 0x00))  # MEDIUM CHANGED
        self.assertEqual(self.cmd(TUR)[0], GOOD)
        st, data, _ = self.cmd([0x4A, 1, 0, 0, 0x10, 0, 0, 0, 8, 0])
        self.assertEqual(data[4:6], bytes([qs.MEC_NEW_MEDIA, qs.MS_MEDIA_PRESENT]))
        # host ejects: UA 06/3A/00, tray open
        dev.change_media_cb(False)
        dev.image = None
        self.assertEqual(self.cmd(TUR)[0], CHECK_CONDITION)
        self.assertEqual(self.sense(), fixed_sense(0x06, 0x3A, 0x00))
        self.assertEqual(self.cmd(TUR)[0], CHECK_CONDITION)
        self.assertEqual(self.sense(), fixed_sense(0x02, 0x3A, 0x00))


class TestISOCDROM(unittest.TestCase):
    def setUp(self):
        self.img = cd_image()
        self.hba, self.bus, self.dev = make_cd(self.img)
        run(self.hba, self.bus, TUR, target=2)
        run(self.hba, self.bus, REQ_SENSE, target=2)

    def cmd(self, cdb):
        return run(self.hba, self.bus, cdb, target=2)

    def test_capacity_and_reads(self):
        self.assertEqual(self.dev.max_lba, 149)
        self.assertEqual(self.cmd(TUR)[0], GOOD)
        self.assertEqual(self.cmd([0x25] + [0] * 9)[1], bytes([0, 0, 0, 0x95, 0, 0, 8, 0]))
        st, data, _ = self.cmd([0x28, 0, 0, 0, 0, 5, 0, 0, 3, 0])
        self.assertEqual((st, data), (GOOD, self.img[5 * 2048:8 * 2048]))
        st, data, _ = self.cmd([0xA8, 0, 0, 0, 0, 149, 0, 0, 0, 1, 0, 0])
        self.assertEqual(data, self.img[149 * 2048:])
        st, _, _ = self.cmd([0x28, 0, 0, 0, 0, 149, 0, 0, 2, 0])
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(self.dev.sense[12:14], bytes([0x21, 0x00]))
        img_before = bytes(self.img)
        st, _, _ = self.cmd([0x2A, 0, 0, 0, 0, 0, 0, 0, 1, 0])
        self.assertEqual(st, CHECK_CONDITION)
        self.assertEqual(self.dev.sense[2], 0x07)                 # WRITE PROTECTED
        self.assertEqual(bytes(self.img), img_before)

    def test_mode_sense_block_descriptor(self):
        desc = bytes([0, 0, 0, 0x96, 0, 0, 0x08, 0])
        st, data, _ = self.cmd([0x1A, 0, 0x01, 0, 0xFF, 0])
        self.assertEqual(data[:4 + 8 + 4], bytes([0x17, 0, 0, 8]) + desc + bytes([1, 10, 0x80, 0x20]))
        st, data, _ = self.cmd([0x1A, 8, 0x01, 0, 0xFF, 0])      # DBD honoured
        self.assertEqual(data[:8], bytes([0x0F, 0, 0, 0, 1, 10, 0x80, 0x20]))
        st, data, _ = self.cmd([0x1A, 0, 0x30, 0, 0xFF, 0])      # Apple page: forced DBD
        self.assertEqual(data[:6], bytes([0x23, 0, 0, 0, 0x30, 0x1E]))

    def test_toc_config_and_eject(self):
        st, data, _ = self.cmd([0x43, 0, 0, 0, 0, 0, 0, 0, 20, 0])
        self.assertEqual(data, bytes.fromhex("00120101" "00140100" "00000000"
                                             "0016aa00" "00000096"))
        st, data, _ = self.cmd([0x43, 2, 0, 0, 0, 0, 0, 0, 20, 0])
        self.assertEqual(data, bytes.fromhex("00120101" "00140100" "00000200"
                                             "0016aa00" "00000400"))
        st, data, _ = self.cmd([0x46, 0, 0, 0, 0, 0, 0, 0, 40, 0])
        self.assertEqual(data[6:8], bytes([0, qs.MMC_PROFILE_CD_ROM]))
        self.assertEqual(data[18], 1)
        st, _, _ = self.cmd([0xAD, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0, 0])
        self.assertEqual(self.dev.sense[12], 0x30)               # INCOMPATIBLE FORMAT
        self.assertEqual(self.cmd([0x1E, 0, 0, 0, 1, 0])[0], GOOD)
        self.assertEqual(self.cmd([0x1B, 0, 0, 0, 2, 0])[0], CHECK_CONDITION)
        self.assertEqual(self.dev.sense[2:3] + self.dev.sense[12:14], bytes([5, 0x53, 2]))
        self.assertEqual(self.cmd([0x1E, 0, 0, 0, 0, 0])[0], GOOD)
        self.assertEqual(self.cmd([0x1B, 0, 0, 0, 2, 0])[0], GOOD)
        self.assertEqual(self.cmd(TUR)[0], CHECK_CONDITION)
        self.assertEqual(self.dev.sense[12], 0x3A)


class TestHardDiskUnchangedByROMSupport(unittest.TestCase):
    def test_mmc_commands_invalid_on_scsi_hd(self):
        hba, bus, dev, _ = make()
        clear_ua(hba, bus)
        for cdb in ([0x46, 0, 0, 0, 0, 0, 0, 0, 40, 0], [0x4A, 1, 0, 0, 0x10, 0, 0, 0, 8, 0],
                    [0xBD, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0], [0x51, 0, 0, 0, 0, 0, 0, 0, 34, 0],
                    [0xAD, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0, 0], [0x1A, 0, 0x2A, 0, 0xFF, 0],
                    [0x1A, 0, 0x30, 0, 0xFF, 0], [0x1A, 0, 0x0E, 0, 0xFF, 0]):
            with self.subTest(op=hex(cdb[0])):
                st, _, _ = run(hba, bus, cdb)
                self.assertEqual(st, CHECK_CONDITION)
                self.assertEqual(sense_of(hba, bus)[12], 0x24)

    def test_hd_requires_medium(self):
        with self.assertRaises(ValueError):
            SCSIHardDisk(None)


if __name__ == "__main__":
    unittest.main()
