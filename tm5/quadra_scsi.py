"""SCSI target layer + "scsi-hd" disk + "scsi-cd" CD-ROM for the Quadra 800 model.

A faithful Python port of QEMU 11.1's

* ``hw/scsi/scsi-bus.c``   -- SCSIBus, SCSIRequest life cycle, CDB parsing
  (scsi_req_parse_cdb / scsi_req_xfer / scsi_cmd_xfer_mode), unit attention
  handling (reqops_unit_attention), reqops_target_command (REPORT LUNS,
  commands to absent LUNs, REQUEST SENSE with pending sense), cancel/purge.
* ``hw/scsi/scsi-disk.c``  -- the "scsi-hd" device: scsi_disk_emulate_reqops
  (INQUIRY/VPD, MODE SENSE/SELECT, READ CAPACITY, ...) and
  scsi_disk_dma_reqops (READ/WRITE 6/10/12/16 in SCSI_DMA_BUF_SIZE chunks).
* ``hw/scsi/scsi-disk.c``  -- the "scsi-cd" device (:class:`SCSICDROM`):
  scsi_cd_realize, TYPE_ROM / removable / no-medium paths (READ TOC,
  GET CONFIGURATION, GET EVENT STATUS NOTIFICATION, MECHANISM STATUS,
  READ DISC INFORMATION, READ DVD STRUCTURE, ROM mode pages, tray handling).
* ``hw/block/cdrom.c``     -- cdrom_read_toc / cdrom_read_toc_raw.
* ``scsi/utils.c``         -- sense codes, scsi_build_sense_buf,
  scsi_convert_sense, scsi_cdb_length / scsi_cdb_xfer / scsi_cmd_lba.

The q800 machine's compat props (hw/m68k/q800.c hw_compat_q800) are the
constructor defaults of :class:`SCSIHardDisk`:
``quirk_mode_page_vendor_specific_apple=on, vendor=" SEAGATE",
product="          ST225N", ver="1.0 "``.  Everything else is scsi-hd's
default (removable=off, dpofua=on, scsi_version=5, no serial, no wwn,
device_id = the -drive id, write cache on, logical/physical block 512).
:class:`SCSICDROM` likewise defaults to q800's scsi-cd compat props (all four
mode-page quirks on, "MATSHITA" / "CD-ROM CR-8005" / "1.0k").

Asynchrony: QEMU performs block I/O through AIO and completes it later from
the event loop.  Here every AIO completes *in-line*, immediately, keeping the
QEMU call order (e.g. ``scsi_req_continue -> scsi_read_data -> scsi_do_read
-> [blk_aio_preadv completes] -> scsi_read_complete -> scsi_req_data ->
hba.transfer_data``).  Hence ``req.aiocb`` is never pending and cancellation
always takes the ``scsi_req_cancel_complete`` fast path.

HBA interface (QEMU SCSIBusInfo):
    hba.transfer_data(req, length)       -- bus->info->transfer_data
    hba.complete(req, residual)          -- bus->info->complete
    hba.request_cancelled(req)  optional -- bus->info->cancel

Power-on: QEMU resets every device at machine reset (scsi_disk_reset), which
posts UNIT ATTENTION "POWER ON, RESET, OR BUS DEVICE RESET OCCURRED"
(06/29/00).  The machine must call ``bus.reset()`` (or ``dev.reset()``) once
at power-on, exactly as qemu_system_reset does; the constructor alone leaves
the device in its post-realize state (no UA, max_lba 0, scsi_version 0).
"""

from __future__ import annotations

from typing import NamedTuple, Optional

# ---------------------------------------------------------------------------
# include/scsi/constants.h -- opcodes
# ---------------------------------------------------------------------------
TEST_UNIT_READY = 0x00
REWIND = 0x01
REQUEST_SENSE = 0x03
FORMAT_UNIT = 0x04
READ_BLOCK_LIMITS = 0x05
REASSIGN_BLOCKS = 0x07
READ_6 = 0x08
WRITE_6 = 0x0A
SET_CAPACITY = 0x0B
READ_REVERSE = 0x0F
WRITE_FILEMARKS = 0x10
SPACE = 0x11
INQUIRY = 0x12
MODE_SELECT = 0x15
RESERVE = 0x16
RELEASE = 0x17
COPY = 0x18
ERASE = 0x19
MODE_SENSE = 0x1A
START_STOP = 0x1B
SCAN = 0x1B
RECEIVE_DIAGNOSTIC = 0x1C
SEND_DIAGNOSTIC = 0x1D
ALLOW_MEDIUM_REMOVAL = 0x1E
SET_WINDOW = 0x24
READ_CAPACITY_10 = 0x25
READ_10 = 0x28
WRITE_10 = 0x2A
SEEK_10 = 0x2B
WRITE_VERIFY_10 = 0x2E
VERIFY_10 = 0x2F
SEARCH_HIGH = 0x30
SEARCH_EQUAL = 0x31
SEARCH_LOW = 0x32
SET_LIMITS = 0x33
PRE_FETCH = 0x34
SYNCHRONIZE_CACHE = 0x35
LOCK_UNLOCK_CACHE = 0x36
MEDIUM_SCAN = 0x38
COMPARE = 0x39
COPY_VERIFY = 0x3A
WRITE_BUFFER = 0x3B
READ_BUFFER = 0x3C
UPDATE_BLOCK = 0x3D
WRITE_LONG_10 = 0x3F
CHANGE_DEFINITION = 0x40
WRITE_SAME_10 = 0x41
UNMAP = 0x42
READ_TOC = 0x43
GET_CONFIGURATION = 0x46
GET_EVENT_STATUS_NOTIFICATION = 0x4A
LOG_SELECT = 0x4C
READ_DISC_INFORMATION = 0x51
RESERVE_TRACK = 0x53
MODE_SELECT_10 = 0x55
RESERVE_10 = 0x56
RELEASE_10 = 0x57
MODE_SENSE_10 = 0x5A
SEND_CUE_SHEET = 0x5D
PERSISTENT_RESERVE_OUT = 0x5F
WRITE_FILEMARKS_16 = 0x80
ALLOW_OVERWRITE = 0x82
ATA_PASSTHROUGH_16 = 0x85
READ_16 = 0x88
WRITE_16 = 0x8A
WRITE_VERIFY_16 = 0x8E
VERIFY_16 = 0x8F
PRE_FETCH_16 = 0x90
SYNCHRONIZE_CACHE_16 = 0x91
LOCATE_16 = 0x92
WRITE_SAME_16 = 0x93
SERVICE_ACTION_IN_16 = 0x9E
REPORT_LUNS = 0xA0
ATA_PASSTHROUGH_12 = 0xA1
MAINTENANCE_IN = 0xA3
MAINTENANCE_OUT = 0xA4
SET_READ_AHEAD = 0xA7
READ_12 = 0xA8
WRITE_12 = 0xAA
ERASE_12 = 0xAC
READ_DVD_STRUCTURE = 0xAD
WRITE_VERIFY_12 = 0xAE
VERIFY_12 = 0xAF
SEARCH_HIGH_12 = 0xB0
SEARCH_EQUAL_12 = 0xB1
SEARCH_LOW_12 = 0xB2
SEND_VOLUME_TAG = 0xB6
SET_CD_SPEED = 0xBB
MECHANISM_STATUS = 0xBD
READ_CD = 0xBE
SEND_DVD_STRUCTURE = 0xBF

SAI_READ_CAPACITY_16 = 0x10

# Status codes
GOOD = 0x00
CHECK_CONDITION = 0x02

# Sense keys
NO_SENSE = 0x00
RECOVERED_ERROR = 0x01
NOT_READY = 0x02
MEDIUM_ERROR = 0x03
HARDWARE_ERROR = 0x04
ILLEGAL_REQUEST = 0x05
UNIT_ATTENTION = 0x06
DATA_PROTECT = 0x07
ABORTED_COMMAND = 0x0B

# Peripheral device types
TYPE_DISK = 0x00
TYPE_ROM = 0x05
TYPE_SCANNER = 0x06
TYPE_NOT_PRESENT = 0x1F
TYPE_INACTIVE = 0x20
TYPE_NO_LUN = 0x7F

# Mode pages
MODE_PAGE_VENDOR_SPECIFIC = 0x00
MODE_PAGE_R_W_ERROR = 0x01
MODE_PAGE_HD_GEOMETRY = 0x04
MODE_PAGE_FLEXIBLE_DISK_GEOMETRY = 0x05
MODE_PAGE_CACHING = 0x08
MODE_PAGE_AUDIO_CTL = 0x0E
MODE_PAGE_CAPABILITIES = 0x2A
MODE_PAGE_APPLE_VENDOR = 0x30
MODE_PAGE_ALLS = 0x3F

# include/scsi/utils.h enum SCSIXferMode
SCSI_XFER_NONE = 0
SCSI_XFER_FROM_DEV = 1
SCSI_XFER_TO_DEV = 2

SCSI_HOST_OK = 0

SCSI_CMD_BUF_SIZE = 16
SCSI_SENSE_LEN = 18
SCSI_SENSE_LEN_SCANNER = 32
SCSI_INQUIRY_LEN = 36
SCSI_SENSE_BUF_SIZE = 252  # include/hw/scsi/scsi.h

# include/hw/scsi/scsi.h quirk bit numbers
SCSI_DISK_QUIRK_MODE_PAGE_APPLE_VENDOR = 0
SCSI_DISK_QUIRK_MODE_SENSE_ROM_USE_DBD = 1
SCSI_DISK_QUIRK_MODE_PAGE_VENDOR_SPECIFIC_APPLE = 2
SCSI_DISK_QUIRK_MODE_PAGE_TRUNCATED = 3

# hw/scsi/scsi-disk.c
KiB = 1024
GiB = 1024 * 1024 * 1024
SCSI_WRITE_SAME_MAX = 512 * KiB
SCSI_DMA_BUF_SIZE = 128 * KiB
SCSI_MAX_INQUIRY_LEN = 256
SCSI_MAX_MODE_LEN = 256
DEFAULT_DISCARD_GRANULARITY = 4 * KiB
DEFAULT_MAX_UNMAP_SIZE = 1 * GiB
INT_MAX = 0x7FFFFFFF
INT32_MAX = 0x7FFFFFFF
UINT32_MAX = 0xFFFFFFFF
UINT64_MASK = (1 << 64) - 1
DEFAULT_MAX_IO_SIZE = INT_MAX
MAX_SERIAL_LEN = 36
MAX_SERIAL_LEN_FOR_DEVID = 20
BDRV_SECTOR_SIZE = 512
BDRV_SECTOR_BITS = 9
QEMU_HW_VERSION = "2.5+"  # include/qemu/hw-version.h

ESP_MAX_DEVS = 7  # include/hw/scsi/esp.h (default bus max_target)

# include/scsi/constants.h -- MMC / GESN
GESN_MEDIA = 4
MEC_NO_CHANGE = 0
MEC_EJECT_REQUESTED = 1
MEC_NEW_MEDIA = 2
MS_TRAY_OPEN = 1
MS_MEDIA_PRESENT = 2
CD_MAX_BYTES = 80 * 60 * 75 * 2048
CD_MAX_SECTORS = CD_MAX_BYTES // 512
MMC_PROFILE_NONE = 0x0000
MMC_PROFILE_CD_ROM = 0x0008
MMC_PROFILE_DVD_ROM = 0x0010

# errno values used by the scsi-disk error paths (only the mapping matters)
EINVAL = 22
ENOMEDIUM = 123


# ---------------------------------------------------------------------------
# scsi/utils.c -- sense
# ---------------------------------------------------------------------------
class SCSISense(NamedTuple):
    key: int
    asc: int
    ascq: int


# scsi/utils.c predefined sense codes (SENSE_CODE(x))
SENSE_CODE = {
    "NO_SENSE": SCSISense(NO_SENSE, 0x00, 0x00),
    "LUN_NOT_READY": SCSISense(NOT_READY, 0x04, 0x03),
    "NO_MEDIUM": SCSISense(NOT_READY, 0x3A, 0x00),
    "NOT_READY_REMOVAL_PREVENTED": SCSISense(NOT_READY, 0x53, 0x02),
    "TARGET_FAILURE": SCSISense(HARDWARE_ERROR, 0x44, 0x00),
    "INVALID_OPCODE": SCSISense(ILLEGAL_REQUEST, 0x20, 0x00),
    "LBA_OUT_OF_RANGE": SCSISense(ILLEGAL_REQUEST, 0x21, 0x00),
    "INVALID_FIELD": SCSISense(ILLEGAL_REQUEST, 0x24, 0x00),
    "INVALID_PARAM": SCSISense(ILLEGAL_REQUEST, 0x26, 0x00),
    "INVALID_PARAM_VALUE": SCSISense(ILLEGAL_REQUEST, 0x26, 0x01),
    "INVALID_PARAM_LEN": SCSISense(ILLEGAL_REQUEST, 0x1A, 0x00),
    "LUN_NOT_SUPPORTED": SCSISense(ILLEGAL_REQUEST, 0x25, 0x00),
    "SAVING_PARAMS_NOT_SUPPORTED": SCSISense(ILLEGAL_REQUEST, 0x39, 0x00),
    "INCOMPATIBLE_FORMAT": SCSISense(ILLEGAL_REQUEST, 0x30, 0x00),
    "ILLEGAL_REQ_REMOVAL_PREVENTED": SCSISense(ILLEGAL_REQUEST, 0x53, 0x02),
    "INVALID_TAG": SCSISense(ILLEGAL_REQUEST, 0x4B, 0x01),
    "IO_ERROR": SCSISense(ABORTED_COMMAND, 0x00, 0x06),
    "I_T_NEXUS_LOSS": SCSISense(ABORTED_COMMAND, 0x29, 0x07),
    "LUN_FAILURE": SCSISense(ABORTED_COMMAND, 0x3E, 0x01),
    "OVERLAPPED_COMMANDS": SCSISense(ABORTED_COMMAND, 0x4E, 0x00),
    "LUN_COMM_FAILURE": SCSISense(ABORTED_COMMAND, 0x08, 0x00),
    "LUN_NOT_RESPONDING": SCSISense(ABORTED_COMMAND, 0x05, 0x00),
    "COMMAND_TIMEOUT": SCSISense(ABORTED_COMMAND, 0x2E, 0x02),
    "COMMAND_ABORTED": SCSISense(ABORTED_COMMAND, 0x2F, 0x02),
    "READ_ERROR": SCSISense(MEDIUM_ERROR, 0x11, 0x00),
    "NOT_READY": SCSISense(NOT_READY, 0x04, 0x00),
    "CAPACITY_CHANGED": SCSISense(UNIT_ATTENTION, 0x2A, 0x09),
    "RESET": SCSISense(UNIT_ATTENTION, 0x29, 0x00),
    "SCSI_BUS_RESET": SCSISense(UNIT_ATTENTION, 0x29, 0x02),
    "UNIT_ATTENTION_NO_MEDIUM": SCSISense(UNIT_ATTENTION, 0x3A, 0x00),
    "MEDIUM_CHANGED": SCSISense(UNIT_ATTENTION, 0x28, 0x00),
    "REPORTED_LUNS_CHANGED": SCSISense(UNIT_ATTENTION, 0x3F, 0x0E),
    "DEVICE_INTERNAL_RESET": SCSISense(UNIT_ATTENTION, 0x29, 0x04),
    "WRITE_PROTECTED": SCSISense(DATA_PROTECT, 0x27, 0x00),
    "SPACE_ALLOC_FAILED": SCSISense(DATA_PROTECT, 0x27, 0x07),
}


def scsi_parse_sense_buf(in_buf, in_len: int) -> SCSISense:
    """scsi/utils.c scsi_parse_sense_buf."""
    assert in_len > 0
    fixed_in = (in_buf[0] & 2) == 0
    if fixed_in:
        if in_len < 14:
            return SENSE_CODE["IO_ERROR"]
        return SCSISense(in_buf[2], in_buf[12], in_buf[13])
    if in_len < 4:
        return SENSE_CODE["IO_ERROR"]
    return SCSISense(in_buf[1], in_buf[2], in_buf[3])


def scsi_build_sense_buf(size: int, sense: SCSISense, fixed_sense: bool) -> bytes:
    """scsi/utils.c scsi_build_sense_buf: returns the (MIN(len, size)) bytes."""
    buf = bytearray(SCSI_SENSE_LEN)
    if fixed_sense:
        buf[0] = 0x70
        buf[2] = sense.key
        buf[7] = 10
        buf[12] = sense.asc
        buf[13] = sense.ascq
        n = 18
    else:
        buf[0] = 0x72
        buf[1] = sense.key
        buf[2] = sense.asc
        buf[3] = sense.ascq
        n = 8
    return bytes(buf[:min(n, size)])


def scsi_build_sense(sense: SCSISense) -> bytes:
    """scsi/utils.c scsi_build_sense (always fixed format, SCSI_SENSE_LEN)."""
    return scsi_build_sense_buf(SCSI_SENSE_LEN, sense, True)


def scsi_convert_sense(in_buf, in_len: int, length: int, fixed: bool) -> bytes:
    """scsi/utils.c scsi_convert_sense: returns the output bytes."""
    if in_len == 0:
        return scsi_build_sense_buf(length, SENSE_CODE["NO_SENSE"], fixed)
    fixed_in = (in_buf[0] & 2) == 0
    if fixed == fixed_in:
        n = min(length, in_len)
        return bytes(in_buf[:n])
    sense = scsi_parse_sense_buf(in_buf, in_len)
    return scsi_build_sense_buf(length, sense, fixed)


# ---------------------------------------------------------------------------
# scsi/utils.c -- CDB helpers
# ---------------------------------------------------------------------------
def _be16(b, o: int) -> int:
    return (b[o] << 8) | b[o + 1]


def _be32(b, o: int) -> int:
    return (b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]


def _be64(b, o: int) -> int:
    return (_be32(b, o) << 32) | _be32(b, o + 4)


def _st16(b, o: int, v: int) -> None:
    b[o] = (v >> 8) & 0xFF
    b[o + 1] = v & 0xFF


def _st32(b, o: int, v: int) -> None:
    b[o:o + 4] = (v & 0xFFFFFFFF).to_bytes(4, "big")


def _st64(b, o: int, v: int) -> None:
    b[o:o + 8] = (v & UINT64_MASK).to_bytes(8, "big")


def scsi_cdb_length(buf) -> int:
    """scsi/utils.c scsi_cdb_length: CDB length from the group code (byte 0)."""
    group = buf[0] >> 5
    if group == 0:
        return 6
    if group in (1, 2):
        return 10
    if group == 4:
        return 16
    if group == 5:
        return 12
    return -1


def scsi_cdb_xfer(buf) -> int:
    """scsi/utils.c scsi_cdb_xfer (uint32_t; -1 -> 0xffffffff)."""
    group = buf[0] >> 5
    if group == 0:
        return buf[4]
    if group in (1, 2):
        return _be16(buf, 7)
    if group == 4:
        return _be32(buf, 10)
    if group == 5:
        return _be32(buf, 6)
    return UINT32_MAX


def scsi_data_cdb_xfer(buf) -> int:
    """scsi/utils.c scsi_data_cdb_xfer: 6-byte CDB length 0 means 256."""
    if (buf[0] >> 5) == 0 and buf[4] == 0:
        return 256
    return scsi_cdb_xfer(buf)


def scsi_cmd_lba(buf) -> int:
    """scsi/utils.c scsi_cmd_lba (uint64_t; -1 -> 2**64-1)."""
    group = buf[0] >> 5
    if group == 0:
        return _be32(buf, 0) & 0x1FFFFF
    if group in (1, 2, 5):
        return _be32(buf, 2)
    if group == 4:
        return _be64(buf, 2)
    return UINT64_MASK


# ---------------------------------------------------------------------------
# hw/scsi/scsi-bus.c -- CDB parsing (scsi_req_parse_cdb and helpers)
# ---------------------------------------------------------------------------
class SCSICommand:
    """include/scsi/utils.h SCSICommand."""

    __slots__ = ("buf", "len", "xfer", "lba", "mode")

    def __init__(self) -> None:
        self.buf = bytearray(SCSI_CMD_BUF_SIZE)
        self.len = 0
        self.xfer = 0
        self.lba = 0
        self.mode = SCSI_XFER_NONE

    def __repr__(self) -> str:
        return (f"SCSICommand(buf={bytes(self.buf[:self.len]).hex()}, len={self.len}, "
                f"xfer={self.xfer}, lba={self.lba:#x}, mode={self.mode})")


# scsi_req_xfer: opcodes whose transfer length is forced to 0.
_XFER_ZERO_OPCODES = frozenset({
    TEST_UNIT_READY, REWIND, START_STOP, SET_CAPACITY, WRITE_FILEMARKS,
    WRITE_FILEMARKS_16, SPACE, RESERVE, RELEASE, ERASE, ALLOW_MEDIUM_REMOVAL,
    SEEK_10, SYNCHRONIZE_CACHE, SYNCHRONIZE_CACHE_16, LOCATE_16,
    LOCK_UNLOCK_CACHE, SET_CD_SPEED, SET_LIMITS, WRITE_LONG_10, UPDATE_BLOCK,
    RESERVE_TRACK, SET_READ_AHEAD, PRE_FETCH, PRE_FETCH_16, ALLOW_OVERWRITE,
})

# scsi_req_xfer: transfer length counted in blocks.
_XFER_BLOCK_OPCODES = frozenset({
    WRITE_10, WRITE_VERIFY_10, WRITE_12, WRITE_VERIFY_12, WRITE_16,
    WRITE_VERIFY_16, READ_10, READ_12, READ_16,
})

# scsi_cmd_xfer_mode: data-out (SCSI_XFER_TO_DEV) opcodes.
_XFER_TO_DEV_OPCODES = frozenset({
    WRITE_6, WRITE_10, WRITE_VERIFY_10, WRITE_12, WRITE_VERIFY_12, WRITE_16,
    WRITE_VERIFY_16, VERIFY_10, VERIFY_12, VERIFY_16, COPY, COPY_VERIFY,
    COMPARE, CHANGE_DEFINITION, LOG_SELECT, MODE_SELECT, MODE_SELECT_10,
    SEND_DIAGNOSTIC, WRITE_BUFFER, FORMAT_UNIT, REASSIGN_BLOCKS, SEARCH_EQUAL,
    SEARCH_HIGH, SEARCH_LOW, UPDATE_BLOCK, WRITE_LONG_10, WRITE_SAME_10,
    WRITE_SAME_16, UNMAP, SEARCH_HIGH_12, SEARCH_EQUAL_12, SEARCH_LOW_12,
    MEDIUM_SCAN, SEND_VOLUME_TAG, SEND_CUE_SHEET, SEND_DVD_STRUCTURE,
    PERSISTENT_RESERVE_OUT, MAINTENANCE_OUT, SET_WINDOW, SCAN,
})


def _ata_passthrough_xfer_unit(dev, buf) -> int:
    """scsi-bus.c ata_passthrough_xfer_unit."""
    byte_block = (buf[2] >> 2) & 1
    typ = (buf[2] >> 4) & 1
    if byte_block:
        return dev.blocksize if typ else 512
    return 1


def _ata_passthrough_12_xfer(dev, buf) -> int:
    length = buf[2] & 3
    xfer = {1: buf[3], 2: buf[4]}.get(length, 0)
    return xfer * _ata_passthrough_xfer_unit(dev, buf)


def _ata_passthrough_16_xfer(dev, buf) -> int:
    extend = buf[1] & 1
    length = buf[2] & 3
    if length == 1:
        xfer = buf[4] | ((buf[3] << 8) if extend else 0)
    elif length == 2:
        xfer = buf[6] | ((buf[5] << 8) if extend else 0)
    else:
        xfer = 0
    return xfer * _ata_passthrough_xfer_unit(dev, buf)


def scsi_get_performance_length(num_desc: int, typ: int, data_type: int) -> int:
    """scsi-bus.c scsi_get_performance_length (MMC-6 6.7)."""
    if typ == 0:
        return 16 * num_desc + 8 if (data_type & 3) == 0 else 6 * num_desc + 8
    if typ in (1, 4, 5):
        return 8 * num_desc + 8
    if typ == 2:
        return 2048 * num_desc + 8
    if typ == 3:
        return 16 * num_desc + 8
    return 8


def scsi_req_xfer(cmd: SCSICommand, dev, buf) -> int:
    """scsi-bus.c scsi_req_xfer (generic path: TYPE_DISK and TYPE_ROM)."""
    op = buf[0]
    xfer = scsi_cdb_xfer(buf)
    is_rom = dev.type == TYPE_ROM
    if op in _XFER_ZERO_OPCODES:
        xfer = 0
    elif op in (VERIFY_10, VERIFY_12, VERIFY_16):
        if (buf[1] & 2) == 0:
            xfer = 0
        elif (buf[1] & 4) != 0:
            xfer = 1
        xfer *= dev.blocksize
    elif op == MODE_SENSE:
        pass
    elif op in (WRITE_SAME_10, WRITE_SAME_16):
        xfer = 0 if buf[1] & 1 else dev.blocksize
    elif op == READ_CAPACITY_10:
        xfer = 8
    elif op == READ_BLOCK_LIMITS:
        xfer = 6
    elif op == SEND_VOLUME_TAG:
        xfer = (buf[10] | (buf[9] << 8)) if is_rom else (buf[9] | (buf[8] << 8))
    elif op in (WRITE_6, READ_6, READ_REVERSE):
        if xfer == 0:  # length 0 means 256 blocks
            xfer = 256
        xfer *= dev.blocksize
    elif op in _XFER_BLOCK_OPCODES:
        xfer *= dev.blocksize
    elif op == FORMAT_UNIT:
        if is_rom and (buf[1] & 16):
            xfer = 12
        else:
            xfer = 0 if (buf[1] & 16) == 0 else (8 if buf[1] & 32 else 4)
    elif op in (INQUIRY, RECEIVE_DIAGNOSTIC, SEND_DIAGNOSTIC):
        xfer = buf[4] | (buf[3] << 8)
    elif op in (READ_CD, READ_BUFFER, WRITE_BUFFER, SEND_CUE_SHEET):
        xfer = buf[8] | (buf[7] << 8) | (buf[6] << 16)
    elif op == PERSISTENT_RESERVE_OUT:
        xfer = _be32(buf, 5)
    elif op == ERASE_12:
        if is_rom:  # MMC command GET PERFORMANCE
            xfer = scsi_get_performance_length(buf[9] | (buf[8] << 8), buf[10],
                                               buf[1] & 0x1F)
    elif op in (MECHANISM_STATUS, READ_DVD_STRUCTURE, SEND_DVD_STRUCTURE,
                MAINTENANCE_OUT, MAINTENANCE_IN):
        if is_rom:
            xfer = buf[9] | (buf[8] << 8)
    elif op == ATA_PASSTHROUGH_12:
        xfer = 0 if is_rom else _ata_passthrough_12_xfer(dev, buf)
    elif op == ATA_PASSTHROUGH_16:
        xfer = _ata_passthrough_16_xfer(dev, buf)
    cmd.xfer = xfer
    return 0


def scsi_cmd_xfer_mode(cmd: SCSICommand) -> None:
    """scsi-bus.c scsi_cmd_xfer_mode."""
    if not cmd.xfer:
        cmd.mode = SCSI_XFER_NONE
        return
    op = cmd.buf[0]
    if op in _XFER_TO_DEV_OPCODES:
        cmd.mode = SCSI_XFER_TO_DEV
    elif op in (ATA_PASSTHROUGH_12, ATA_PASSTHROUGH_16):
        cmd.mode = SCSI_XFER_FROM_DEV if (cmd.buf[2] & 8) else SCSI_XFER_TO_DEV
    else:
        cmd.mode = SCSI_XFER_FROM_DEV


def scsi_req_parse_cdb(dev, cmd: SCSICommand, buf, buf_len: int) -> int:
    """scsi-bus.c scsi_req_parse_cdb (TYPE_DISK -> scsi_req_xfer)."""
    cmd.lba = UINT64_MASK  # -1
    length = scsi_cdb_length(buf)
    if length < 0 or length > buf_len:
        return -1
    cmd.len = length
    rc = scsi_req_xfer(cmd, dev, buf)
    if rc != 0:
        return rc
    cmd.buf[:length] = bytes(buf[:length])
    scsi_cmd_xfer_mode(cmd)
    cmd.lba = scsi_cmd_lba(cmd.buf)
    return 0


# ---------------------------------------------------------------------------
# hw/scsi/scsi-bus.c -- unit attention precedence
# ---------------------------------------------------------------------------
def scsi_ua_precedence(sense: SCSISense) -> int:
    """scsi-bus.c scsi_ua_precedence."""
    if sense.key != UNIT_ATTENTION:
        return INT_MAX
    asc, ascq = sense.asc, sense.ascq
    if asc == 0x29 and ascq == 0x04:
        return 1  # DEVICE INTERNAL RESET goes with POWER ON OCCURRED
    if asc == 0x3F and ascq == 0x01:
        return 2  # MICROCODE HAS BEEN CHANGED goes with SCSI BUS RESET
    if asc == 0x29 and ascq in (0x05, 0x06):
        pass  # these two go with "all others"
    elif asc == 0x29 and ascq <= 0x07:
        return ascq
    elif asc == 0x2F and ascq == 0x01:
        return 8
    return (asc << 8) | ascq


def scsi_bus_set_ua(bus: "SCSIBus", sense: SCSISense) -> None:
    """scsi-bus.c scsi_bus_set_ua."""
    if sense.key != UNIT_ATTENTION:
        return
    if scsi_ua_precedence(sense) < scsi_ua_precedence(bus.unit_attention):
        bus.unit_attention = sense


def scsi_device_set_ua(sdev: "SCSIHardDisk", sense: SCSISense) -> None:
    """scsi-bus.c scsi_device_set_ua."""
    if sense.key != UNIT_ATTENTION:
        return
    if scsi_ua_precedence(sense) < scsi_ua_precedence(sdev.unit_attention):
        sdev.unit_attention = sense


# ---------------------------------------------------------------------------
# hw/scsi/scsi-bus.c -- SCSIRequest and its life cycle
# ---------------------------------------------------------------------------
class SCSIRequest:
    """include/hw/scsi/scsi.h SCSIRequest; subclasses are the SCSIReqOps.

    Subclasses override the "ops" hooks: init_req, send_command, read_data,
    write_data, _get_buf (QEMU: NULL hooks are never called for these ops).
    """

    is_unit_attention_ops = False  # req->ops == &reqops_unit_attention

    def __init__(self, dev: "SCSIHardDisk", tag: int, lun: int, hba_private) -> None:
        # scsi_req_alloc
        self.bus: SCSIBus = dev.bus
        self.dev = dev
        self.tag = tag
        self.lun = lun
        self.hba_private = hba_private
        self.status = -1
        self.host_status = -1
        self.residual = 0
        self.cmd = SCSICommand()
        self.sense = bytearray(SCSI_SENSE_BUF_SIZE)
        self.sense_len = 0
        self.enqueued = False
        self.io_canceled = False
        self.retry = False
        self.dma_started = False
        self.aiocb = None  # never pending: AIO completes in-line
        self.sg = None     # ESP has no get_sg_list
        self.init_req()

    # --- SCSIReqOps hooks -------------------------------------------------
    def init_req(self) -> None:
        pass

    def send_command(self, buf) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def read_data(self) -> None:  # pragma: no cover - never reached
        raise NotImplementedError(f"{type(self).__name__}.read_data")

    def write_data(self) -> None:  # pragma: no cover - never reached
        raise NotImplementedError(f"{type(self).__name__}.write_data")

    def _get_buf(self):
        return None

    # --- public API mirroring scsi_req_* ----------------------------------
    def enqueue(self) -> int:
        return scsi_req_enqueue(self)

    def continue_(self) -> None:
        scsi_req_continue(self)

    def get_buf(self):
        return scsi_req_get_buf(self)

    def cancel(self) -> None:
        scsi_req_cancel(self)

    def get_sense(self, length: int = SCSI_SENSE_BUF_SIZE) -> bytes:
        return scsi_req_get_sense(self, length)

    def build_sense(self, sense: SCSISense) -> None:
        scsi_req_build_sense(self, sense)

    def complete(self, status: int) -> None:
        scsi_req_complete(self, status)

    def __repr__(self) -> str:
        return (f"<{type(self).__name__} tag={self.tag} lun={self.lun} "
                f"cmd={self.cmd!r} status={self.status} residual={self.residual}>")


def scsi_req_build_sense(req: SCSIRequest, sense: SCSISense) -> None:
    """scsi-bus.c scsi_req_build_sense."""
    data = scsi_build_sense(sense)
    req.sense[:len(data)] = data
    req.sense_len = len(data)


def scsi_req_enqueue(req: SCSIRequest) -> int:
    """scsi-bus.c scsi_req_enqueue (+ scsi_req_enqueue_internal)."""
    assert not req.retry
    assert not req.enqueued
    req.sg = None
    req.enqueued = True
    req.dev.requests.append(req)
    return req.send_command(req.cmd.buf)


def scsi_req_dequeue(req: SCSIRequest) -> None:
    """scsi-bus.c scsi_req_dequeue."""
    req.retry = False
    if req.enqueued:
        req.dev.requests.remove(req)
        req.enqueued = False


def scsi_req_get_buf(req: SCSIRequest):
    """scsi-bus.c scsi_req_get_buf -> ops->get_buf."""
    return req._get_buf()


def scsi_req_continue(req: SCSIRequest) -> None:
    """scsi-bus.c scsi_req_continue."""
    if req.io_canceled:
        return
    if req.cmd.mode == SCSI_XFER_TO_DEV:
        req.write_data()
    else:
        req.read_data()


def scsi_req_data(req: SCSIRequest, length: int) -> None:
    """scsi-bus.c scsi_req_data (no scatter/gather list: HBA does the DMA)."""
    if req.io_canceled:
        return
    assert req.cmd.mode != SCSI_XFER_NONE
    req.residual -= length
    req.bus.hba.transfer_data(req, length)


def scsi_req_complete(req: SCSIRequest, status: int) -> None:
    """scsi-bus.c scsi_req_complete."""
    assert req.status == -1 and req.host_status == -1
    req.status = status
    req.host_status = SCSI_HOST_OK
    assert req.sense_len <= SCSI_SENSE_BUF_SIZE
    if status == GOOD:
        req.sense_len = 0
    dev = req.dev
    if req.sense_len:
        dev.sense[:req.sense_len] = req.sense[:req.sense_len]
        dev.sense_len = req.sense_len
        dev.sense_is_ua = req.is_unit_attention_ops
    else:
        dev.sense_len = 0
        dev.sense_is_ua = False
    scsi_req_dequeue(req)
    req.bus.hba.complete(req, req.residual)


def scsi_req_cancel_complete(req: SCSIRequest) -> None:
    """scsi-bus.c scsi_req_cancel_complete."""
    assert req.io_canceled
    cancel = getattr(req.bus.hba, "request_cancelled", None)
    if cancel is not None:
        cancel(req)


def scsi_req_cancel_async(req: SCSIRequest, notifier=None) -> None:
    """scsi-bus.c scsi_req_cancel_async (aiocb is never pending here)."""
    if req.io_canceled:
        return
    scsi_req_dequeue(req)
    req.io_canceled = True
    scsi_req_cancel_complete(req)


def scsi_req_cancel(req: SCSIRequest) -> None:
    """scsi-bus.c scsi_req_cancel."""
    if not req.enqueued:
        return
    assert not req.io_canceled
    scsi_req_dequeue(req)
    req.io_canceled = True
    scsi_req_cancel_complete(req)


def scsi_req_get_sense(req: SCSIRequest, length: int) -> bytes:
    """scsi-bus.c scsi_req_get_sense (autosense; clears a reported UA)."""
    assert length >= 14
    if not req.sense_len:
        return b""
    ret = scsi_convert_sense(req.sense, req.sense_len, length, True)
    dev = req.dev
    if dev.sense_is_ua:
        dev.unit_attention_reported()
        dev.sense_len = 0
        dev.sense_is_ua = False
    return ret


def scsi_device_get_sense(dev, length: int, fixed: bool) -> bytes:
    """scsi-bus.c scsi_device_get_sense."""
    return scsi_convert_sense(dev.sense, dev.sense_len, length, fixed)


def scsi_device_purge_requests(sdev, sense: SCSISense) -> None:
    """scsi-bus.c scsi_device_purge_requests.

    scsi_device_for_each_req_async collects the requests with
    g_list_prepend, so they are cancelled in reverse queue order.
    """
    for req in reversed(list(sdev.requests)):
        scsi_req_cancel_async(req, None)
    scsi_device_set_ua(sdev, sense)


def scsi_device_report_change(dev, sense: SCSISense) -> None:
    """scsi-bus.c scsi_device_report_change (ESP has no ->change hook)."""
    scsi_device_set_ua(dev, sense)


# --- reqops_invalid_field / reqops_invalid_opcode ---------------------------
class InvalidFieldReq(SCSIRequest):
    """scsi-bus.c reqops_invalid_field."""

    def send_command(self, buf) -> int:
        scsi_req_build_sense(self, SENSE_CODE["INVALID_FIELD"])
        scsi_req_complete(self, CHECK_CONDITION)
        return 0


class InvalidOpcodeReq(SCSIRequest):
    """scsi-bus.c reqops_invalid_opcode."""

    def send_command(self, buf) -> int:
        scsi_req_build_sense(self, SENSE_CODE["INVALID_OPCODE"])
        scsi_req_complete(self, CHECK_CONDITION)
        return 0


# --- reqops_unit_attention ---------------------------------------------------
class UnitAttentionReq(SCSIRequest):
    """scsi-bus.c reqops_unit_attention."""

    is_unit_attention_ops = True

    def init_req(self) -> None:
        # scsi_fetch_unit_attention_sense
        ua_owner = None
        if self.dev.unit_attention.key == UNIT_ATTENTION:
            ua_owner = self.dev
        elif self.bus.unit_attention.key == UNIT_ATTENTION:
            ua_owner = self.bus
        if ua_owner is not None:
            scsi_req_build_sense(self, ua_owner.unit_attention)
            ua_owner.unit_attention = SENSE_CODE["NO_SENSE"]

    def send_command(self, buf) -> int:
        # scsi_unit_attention
        scsi_req_complete(self, CHECK_CONDITION)
        return 0


# --- reqops_target_command -----------------------------------------------------
def _store_lun(lun: int) -> bytes:
    """scsi-bus.c store_lun (first 2 bytes of an 8-byte LUN entry)."""
    if lun < 256:
        return bytes((0, lun))
    return bytes((0x40 | (lun >> 8), lun & 255))


def scsi_clear_reported_luns_changed(req: SCSIRequest) -> None:
    """scsi-bus.c scsi_clear_reported_luns_changed."""
    if req.dev.unit_attention.key == UNIT_ATTENTION:
        owner = req.dev
    elif req.bus.unit_attention.key == UNIT_ATTENTION:
        owner = req.bus
    else:
        return
    rl = SENSE_CODE["REPORTED_LUNS_CHANGED"]
    if owner.unit_attention.asc == rl.asc and owner.unit_attention.ascq == rl.ascq:
        owner.unit_attention = SENSE_CODE["NO_SENSE"]


class TargetReq(SCSIRequest):
    """scsi-bus.c SCSITargetReq / reqops_target_command.

    Used for REPORT LUNS, REQUEST SENSE with pending device sense, and any
    command addressed to a LUN other than the device's own.
    """

    def init_req(self) -> None:
        self.len = 0
        self.buf: Optional[bytearray] = None
        self.buf_len = 0

    def _alloc_buf(self, length: int) -> bytearray:
        # scsi_target_alloc_buf (g_malloc: contents undefined -> zeros here)
        self.buf = bytearray(length)
        self.buf_len = length
        return self.buf

    def _get_buf(self):
        return self.buf

    def _emulate_report_luns(self) -> bool:
        """scsi-bus.c scsi_target_emulate_report_luns."""
        if self.cmd.xfer < 16:
            return False
        if self.cmd.buf[2] > 2:
            return False
        out = bytearray(16)  # header (length filled below) + LUN 0
        channel, target = self.dev.channel, self.dev.id
        for dev in self.bus.children:
            if dev.channel == channel and dev.id == target and dev.lun != 0:
                out += _store_lun(dev.lun) + bytes(6)
        length = len(out)
        self.buf_len = length
        self.buf = out
        self.len = min(length, self.cmd.xfer & ~7)
        _st32(self.buf, 0, length - 8)
        scsi_clear_reported_luns_changed(self)
        return True

    def _emulate_inquiry(self) -> bool:
        """scsi-bus.c scsi_target_emulate_inquiry."""
        assert self.dev.lun != self.lun
        self._alloc_buf(SCSI_INQUIRY_LEN)
        b = self.buf
        if self.cmd.buf[1] & 0x2:
            return False  # command support data - not implemented
        if self.cmd.buf[1] & 0x1:
            page_code = self.cmd.buf[2]
            b[self.len] = page_code
            self.len += 1
            b[self.len] = 0x00
            self.len += 1
            if page_code == 0x00:
                pages = self.len
                self.len += 1
                b[self.len] = 0x00
                self.len += 1
                b[pages] = self.len - pages - 1
            else:
                return False
            assert self.len < self.buf_len
            self.len = min(self.cmd.xfer, self.len)
            return True
        if self.cmd.buf[2] != 0:
            return False
        self.len = min(self.cmd.xfer, SCSI_INQUIRY_LEN)
        b[:self.len] = bytes(self.len)
        if self.lun != 0:
            b[0] = TYPE_NO_LUN
        else:
            # NB: QEMU writes these unconditionally; the buffer is 36 bytes.
            b[0] = TYPE_NOT_PRESENT | TYPE_INACTIVE
            b[2] = 5
            b[3] = 2 | 0x10
            b[4] = (self.len - 5) & 0xFF
            b[7] = 0x10 | (0x02 if self.bus.tcq else 0)
            b[8:16] = b"QEMU    "
            b[16:32] = b"QEMU TARGET     "
            b[32:36] = QEMU_HW_VERSION[:3].encode() + b"\0"  # pstrcpy(.., 4, ..)
        return True

    def send_command(self, buf) -> int:
        """scsi-bus.c scsi_target_send_command."""
        req = self
        fixed_sense = (req.cmd.buf[1] & 1) == 0
        op = buf[0]
        if req.lun != 0 and op != INQUIRY and op != REQUEST_SENSE:
            scsi_req_build_sense(req, SENSE_CODE["LUN_NOT_SUPPORTED"])
            scsi_req_complete(req, CHECK_CONDITION)
            return 0
        illegal = False
        if op == REPORT_LUNS:
            illegal = not self._emulate_report_luns()
        elif op == INQUIRY:
            illegal = not self._emulate_inquiry()
        elif op == REQUEST_SENSE:
            sense_len = SCSI_SENSE_LEN_SCANNER if req.dev.type == TYPE_SCANNER else SCSI_SENSE_LEN
            self._alloc_buf(sense_len)
            if req.lun != 0:
                data = scsi_build_sense_buf(req.cmd.xfer, SENSE_CODE["LUN_NOT_SUPPORTED"],
                                            fixed_sense)
            else:
                data = scsi_device_get_sense(req.dev, min(req.cmd.xfer, self.buf_len),
                                             fixed_sense)
            self.buf[:len(data)] = data
            self.len = len(data)
            if req.dev.sense_is_ua:
                req.dev.unit_attention_reported()
                req.dev.sense_len = 0
                req.dev.sense_is_ua = False
        elif op == TEST_UNIT_READY:
            pass
        else:
            scsi_req_build_sense(req, SENSE_CODE["INVALID_OPCODE"])
            scsi_req_complete(req, CHECK_CONDITION)
            return 0
        if illegal:
            scsi_req_build_sense(req, SENSE_CODE["INVALID_FIELD"])
            scsi_req_complete(req, CHECK_CONDITION)
            return 0
        if not self.len:
            scsi_req_complete(req, GOOD)
        return self.len

    def read_data(self) -> None:
        """scsi-bus.c scsi_target_read_data."""
        n = self.len
        if n > 0:
            self.len = 0
            scsi_req_data(self, n)
        else:
            scsi_req_complete(self, GOOD)


# --- scsi_req_new --------------------------------------------------------------
_UA_EXEMPT_OPCODES = frozenset({INQUIRY, REPORT_LUNS, GET_CONFIGURATION,
                                GET_EVENT_STATUS_NOTIFICATION})


def scsi_req_new(d: "SCSIHardDisk", tag: int, lun: int, buf, hba_private=None,
                 buf_len: Optional[int] = None) -> SCSIRequest:
    """scsi-bus.c scsi_req_new.

    ``buf`` is the CDB as received by the HBA; ``buf_len`` defaults to
    ``len(buf)`` (QEMU's ESP passes the whole command FIFO length).
    """
    buf = bytes(buf)
    if buf_len is None:
        buf_len = len(buf)
    bus = d.bus
    cmd = SCSICommand()

    if buf_len == 0:
        req: SCSIRequest = InvalidOpcodeReq(d, tag, lun, hba_private)
    else:
        op = buf[0]
        if ((d.unit_attention.key == UNIT_ATTENTION or
             bus.unit_attention.key == UNIT_ATTENTION) and
                op not in _UA_EXEMPT_OPCODES and
                # report a pending UA before triggering another one
                not (op == REQUEST_SENSE and d.sense_is_ua)):
            ops = UnitAttentionReq
        elif lun != d.lun or op == REPORT_LUNS or (op == REQUEST_SENSE and d.sense_len):
            ops = TargetReq
        else:
            ops = None

        # scsi-hd has no ->parse_cdb, so scsi_req_parse_cdb is used either way.
        ret = scsi_req_parse_cdb(d, cmd, buf, buf_len)
        if ret != 0:
            req = InvalidOpcodeReq(d, tag, lun, hba_private)
        elif cmd.xfer > INT32_MAX:
            req = InvalidFieldReq(d, tag, lun, hba_private)
        elif ops is not None:
            req = ops(d, tag, lun, hba_private)
        else:
            req = d.alloc_req(tag, lun, buf, hba_private)

    req.cmd = cmd
    req.residual = cmd.xfer
    return req


# ---------------------------------------------------------------------------
# SCSIBus
# ---------------------------------------------------------------------------
class SCSIBus:
    """include/hw/scsi/scsi.h SCSIBus + SCSIBusInfo (defaults = ESP's)."""

    def __init__(self, hba, *, tcq: bool = False, max_channel: int = 0,
                 max_target: int = ESP_MAX_DEVS, max_lun: int = 7) -> None:
        self.hba = hba
        self.tcq = tcq
        self.max_channel = max_channel
        self.max_target = max_target
        self.max_lun = max_lun
        self.unit_attention = SENSE_CODE["NO_SENSE"]
        # qbus.children: bus_add_child uses QTAILQ_INSERT_HEAD, so the most
        # recently attached device is first.
        self.children: list[SCSIHardDisk] = []

    def attach(self, dev: "SCSIHardDisk", scsi_id: int, lun: int = 0) -> None:
        """scsi_bus_check_address + scsi_qdev_realize (explicit id/lun)."""
        if dev.channel > self.max_channel:
            raise ValueError(f"bad scsi channel id: {dev.channel}")
        if scsi_id > self.max_target:
            raise ValueError(f"bad scsi device id: {scsi_id}")
        if lun > self.max_lun:
            raise ValueError(f"bad scsi device lun: {lun}")
        for d in self.children:
            if d.channel == dev.channel and d.id == scsi_id and d.lun == lun:
                raise ValueError("lun already used")
        dev.bus = self
        dev.id = scsi_id
        dev.lun = lun
        self.children.insert(0, dev)

    def device_find(self, channel: int, id: int, lun: int):  # noqa: A002
        """scsi-bus.c do_scsi_device_find: exact match, else the first
        device with matching channel/id (any LUN), else None."""
        retval = None
        for dev in self.children:
            if dev.channel == channel and dev.id == id:
                if dev.lun == lun:
                    return dev
                if retval is None:
                    retval = dev
        return retval

    def reset(self) -> None:
        """bus_cold_reset: legacy-reset every child device."""
        for dev in list(self.children):
            dev.reset()

    def set_ua(self, sense: SCSISense) -> None:
        scsi_bus_set_ua(self, sense)

    def req_new(self, dev, tag: int, lun: int, buf, hba_private=None,
                buf_len: Optional[int] = None) -> SCSIRequest:
        return scsi_req_new(dev, tag, lun, buf, hba_private, buf_len)


def scsi_device_find(bus: SCSIBus, channel: int, id: int, lun: int):  # noqa: A002
    return bus.device_find(channel, id, lun)


# ---------------------------------------------------------------------------
# hw/block/hd-geometry.c -- default CHS used by mode pages 4/5
# ---------------------------------------------------------------------------
def _guess_chs_for_size(nb_sectors: int) -> tuple[int, int, int]:
    """hd-geometry.c guess_chs_for_size."""
    cylinders = nb_sectors // (16 * 63)
    if cylinders > 16383:
        cylinders = 16383
    elif cylinders < 2:
        cylinders = 2
    return cylinders, 16, 63


def _guess_disk_lchs(image, nb_sectors: int):
    """hd-geometry.c guess_disk_lchs (MS-DOS partition table probe)."""
    if len(image) < 512:
        return None
    buf = bytes(image[:512])
    if buf[510] != 0x55 or buf[511] != 0xAA:
        return None
    for i in range(4):
        p = 0x1BE + 16 * i
        end_head = buf[p + 5]
        end_sector = buf[p + 6]
        nr_sects = int.from_bytes(buf[p + 12:p + 16], "little")
        if nr_sects and end_head:
            heads = end_head + 1
            sectors = end_sector & 63
            if sectors == 0:
                continue
            cylinders = nb_sectors // (heads * sectors)
            if cylinders < 1 or cylinders > 16383:
                continue
            return cylinders, heads, sectors
    return None


def hd_geometry_guess(image, nb_sectors: int) -> tuple[int, int, int]:
    """hd-geometry.c hd_geometry_guess (blk_probe_geometry fails on files)."""
    lchs = _guess_disk_lchs(image, nb_sectors)
    if lchs is None:
        return _guess_chs_for_size(nb_sectors)
    cylinders, heads, secs = lchs
    if heads > 16:
        return _guess_chs_for_size(nb_sectors)
    return cylinders, heads, secs


# ---------------------------------------------------------------------------
# hw/block/cdrom.c (READ TOC is dispatched for scsi-hd too)
# ---------------------------------------------------------------------------
def _lba_to_msf(lba: int) -> bytes:
    lba += 150
    return bytes(((lba // 75) // 60 & 0xFF, (lba // 75) % 60, lba % 75))


def cdrom_read_toc(nb_sectors: int, msf: int, start_track: int):
    if start_track > 1 and start_track != 0xAA:
        return None
    q = bytearray(b"\0\0\x01\x01")
    if start_track <= 1:
        q += bytes((0, 0x14, 1, 0))
        q += (b"\0" + _lba_to_msf(0)) if msf else (0).to_bytes(4, "big")
    q += bytes((0, 0x16, 0xAA, 0))
    q += (b"\0" + _lba_to_msf(nb_sectors)) if msf else (nb_sectors & 0xFFFFFFFF).to_bytes(4, "big")
    _st16(q, 0, len(q) - 2)
    return q


def cdrom_read_toc_raw(nb_sectors: int, msf: int, session_num: int):
    q = bytearray(b"\0\0\x01\x01")
    q += bytes((1, 0x14, 0, 0xA0, 0, 0, 0, 0, 1, 0x00, 0x00))
    q += bytes((1, 0x14, 0, 0xA1, 0, 0, 0, 0, 1, 0x00, 0x00))
    q += bytes((1, 0x14, 0, 0xA2, 0, 0, 0))
    q += (b"\0" + _lba_to_msf(nb_sectors)) if msf else (nb_sectors & 0xFFFFFFFF).to_bytes(4, "big")
    q += bytes((1, 0x14, 0, 1, 0, 0, 0))
    q += (b"\0" + _lba_to_msf(0)) if msf else bytes(4)
    _st16(q, 0, len(q) - 2)
    return q


# ---------------------------------------------------------------------------
# hw/scsi/scsi-disk.c -- SCSIDiskReq (common) and helpers
# ---------------------------------------------------------------------------
class _DiskReq(SCSIRequest):
    """scsi-disk.c SCSIDiskReq."""

    def init_req(self) -> None:
        self.sector = 0        # in BDRV_SECTOR_SIZE units
        self.sector_count = 0  # in BDRV_SECTOR_SIZE units
        self.buflen = 0
        self.started = False
        self.need_fua = False
        self.iov_base: Optional[bytearray] = None
        self.iov_len = 0
        self.qiov_size = 0

    def _get_buf(self):
        # scsi_get_buf
        return self.iov_base

    def check_condition(self, sense: SCSISense) -> None:
        """scsi-disk.c scsi_check_condition."""
        scsi_req_build_sense(self, sense)
        scsi_req_complete(self, CHECK_CONDITION)

    def _init_iovec(self, size: int) -> None:
        """scsi-disk.c scsi_init_iovec."""
        if self.iov_base is None:
            self.buflen = size
            self.iov_base = bytearray(self.buflen)
        self.iov_len = min(self.sector_count * BDRV_SECTOR_SIZE, self.buflen)
        self.qiov_size = self.iov_len

    def _handle_rw_error(self, ret: int) -> bool:
        """scsi-disk.c scsi_handle_rw_error for the errno cases reachable here.

        rerror/werror default to "report" for EINVAL/ENOMEDIUM, so the guest
        gets CHECK CONDITION with scsi_sense_from_errno's sense.
        """
        if ret == -ENOMEDIUM:
            sense = SENSE_CODE["NO_MEDIUM"]
        elif ret == -EINVAL:
            sense = SENSE_CODE["INVALID_FIELD"]
        else:  # pragma: no cover - no other errors are generated
            sense = SENSE_CODE["IO_ERROR"]
        scsi_req_build_sense(self, sense)
        scsi_req_complete(self, CHECK_CONDITION)
        return True

    def _check_error(self, ret: int) -> bool:
        """scsi-disk.c scsi_disk_req_check_error.

        With in-line AIO a cancelled request has already been through
        scsi_req_cancel_complete, so io_canceled just stops the chain.
        """
        if self.io_canceled:
            return True
        if ret != 0:
            return self._handle_rw_error(ret)
        return False

    def _aio_complete(self, ret: int) -> None:
        """scsi-disk.c scsi_aio_complete (flush / write-zeroes completion)."""
        if self._check_error(ret):
            return
        scsi_req_complete(self, GOOD)


def check_lba_range(s: "SCSIHardDisk", sector_num: int, nb_sectors: int) -> bool:
    """scsi-disk.c check_lba_range (uint64 arithmetic, qdev blocksize units)."""
    end = (sector_num + nb_sectors) & UINT64_MASK
    return sector_num <= end and end <= s.max_lba + 1


# ---------------------------------------------------------------------------
# scsi_disk_dma_reqops: READ/WRITE(6/10/12/16), WRITE AND VERIFY
# ---------------------------------------------------------------------------
_DMA_READ_OPS = frozenset({READ_6, READ_10, READ_12, READ_16})
_DMA_WRITE_OPS = frozenset({WRITE_6, WRITE_10, WRITE_12, WRITE_16,
                            WRITE_VERIFY_10, WRITE_VERIFY_12, WRITE_VERIFY_16})


def scsi_is_cmd_fua(cmd: SCSICommand) -> bool:
    """scsi-disk.c scsi_is_cmd_fua (FUA has no observable effect here)."""
    op = cmd.buf[0]
    if op in (READ_10, READ_12, READ_16, WRITE_10, WRITE_12, WRITE_16):
        return (cmd.buf[1] & 8) != 0
    if op in (VERIFY_10, VERIFY_12, VERIFY_16, WRITE_VERIFY_10, WRITE_VERIFY_12,
              WRITE_VERIFY_16):
        return True
    return False


class DiskDMAReq(_DiskReq):
    """scsi-disk.c scsi_disk_dma_reqops."""

    def send_command(self, buf) -> int:
        """scsi-disk.c scsi_disk_dma_command."""
        s: SCSIHardDisk = self.dev
        command = buf[0]
        if not s._blk_is_available():
            self.check_condition(SENSE_CODE["NO_MEDIUM"])
            return 0
        length = scsi_data_cdb_xfer(self.cmd.buf)
        if command in _DMA_WRITE_OPS and not s._blk_is_writable():
            self.check_condition(SENSE_CODE["WRITE_PROTECTED"])
            return 0
        if command in _DMA_READ_OPS or command in _DMA_WRITE_OPS or \
                command in (VERIFY_10, VERIFY_12, VERIFY_16):
            # Protection information is not supported (SCSI > 2).
            if s.scsi_version > 2 and (self.cmd.buf[1] & 0xE0):
                self.check_condition(SENSE_CODE["INVALID_FIELD"])
                return 0
            if not check_lba_range(s, self.cmd.lba, length):
                self.check_condition(SENSE_CODE["LBA_OUT_OF_RANGE"])
                return 0
            spb = s.blocksize // BDRV_SECTOR_SIZE
            self.sector = self.cmd.lba * spb
            self.sector_count = (length * spb) & UINT32_MAX
        else:  # pragma: no cover - dispatch table never routes others here
            raise AssertionError("abort()")
        self.need_fua = scsi_is_cmd_fua(self.cmd)
        if self.sector_count == 0:
            scsi_req_complete(self, GOOD)
        assert self.iov_len == 0
        n = self.sector_count * BDRV_SECTOR_SIZE
        return -n if self.cmd.mode == SCSI_XFER_TO_DEV else n

    # --- read path ---------------------------------------------------------
    def read_data(self) -> None:
        """scsi-disk.c scsi_read_data."""
        if self.sector_count == 0:
            # This also clears the sense buffer for REQUEST SENSE.
            scsi_req_complete(self, GOOD)
            return
        assert self.aiocb is None
        if self.cmd.mode == SCSI_XFER_TO_DEV:
            self._read_complete_noio(-EINVAL)
            return
        if not self.dev._blk_is_available():
            self._read_complete_noio(-ENOMEDIUM)
            return
        self.started = True
        # first && need_fua: blk_aio_flush -> scsi_do_read_cb -> scsi_do_read.
        # The flush is a no-op on an in-memory image; the call order is kept.
        self._do_read(0)

    def _do_read(self, ret: int) -> None:
        """scsi-disk.c scsi_do_read (+ in-line scsi_read_complete)."""
        if self._check_error(ret):
            return
        self._init_iovec(SCSI_DMA_BUF_SIZE)
        ret = self.dev._blk_preadv(self.sector << BDRV_SECTOR_BITS, self.iov_base,
                                   self.qiov_size)
        self._read_complete_noio(ret)

    def _read_complete_noio(self, ret: int) -> None:
        """scsi-disk.c scsi_read_complete_noio."""
        if self._check_error(ret):
            return
        n = self.qiov_size // BDRV_SECTOR_SIZE
        self.sector += n
        self.sector_count -= n
        scsi_req_data(self, self.qiov_size)

    # --- write path ----------------------------------------------------------
    def write_data(self) -> None:
        """scsi-disk.c scsi_write_data."""
        assert self.aiocb is None
        if self.cmd.mode != SCSI_XFER_TO_DEV:
            self._write_complete_noio(-EINVAL)
            return
        if not self.qiov_size:
            # Called for the first time.  Ask the driver to send us more data.
            self.started = True
            self._write_complete_noio(0)
            return
        if not self.dev._blk_is_available():
            self._write_complete_noio(-ENOMEDIUM)
            return
        # (VERIFY_xx never reaches the dma reqops for scsi-hd.)
        ret = self.dev._blk_pwritev(self.sector << BDRV_SECTOR_BITS, self.iov_base,
                                    self.qiov_size)
        self._write_complete_noio(ret)

    def _write_complete_noio(self, ret: int) -> None:
        """scsi-disk.c scsi_write_complete_noio."""
        if self._check_error(ret):
            return
        n = self.qiov_size // BDRV_SECTOR_SIZE
        self.sector += n
        self.sector_count -= n
        if self.sector_count == 0:
            scsi_req_complete(self, GOOD)
        else:
            self._init_iovec(SCSI_DMA_BUF_SIZE)
            scsi_req_data(self, self.qiov_size)


# ---------------------------------------------------------------------------
# scsi_disk_emulate_reqops
# ---------------------------------------------------------------------------
# mode_sense_page: mode_sense_valid[] (bitmask of device types per page)
MODE_SENSE_VALID = {
    MODE_PAGE_VENDOR_SPECIFIC: (1 << TYPE_DISK) | (1 << TYPE_ROM),
    MODE_PAGE_HD_GEOMETRY: (1 << TYPE_DISK),
    MODE_PAGE_FLEXIBLE_DISK_GEOMETRY: (1 << TYPE_DISK),
    MODE_PAGE_CACHING: (1 << TYPE_DISK) | (1 << TYPE_ROM),
    MODE_PAGE_R_W_ERROR: (1 << TYPE_DISK) | (1 << TYPE_ROM),
    MODE_PAGE_AUDIO_CTL: (1 << TYPE_ROM),
    MODE_PAGE_CAPABILITIES: (1 << TYPE_ROM),
    MODE_PAGE_APPLE_VENDOR: (1 << TYPE_ROM),
}

# Commands that do not require media (scsi_disk_emulate_command preamble).
_NO_MEDIUM_OK_OPCODES = frozenset({
    INQUIRY, MODE_SENSE, MODE_SENSE_10, RESERVE, RESERVE_10, RELEASE,
    RELEASE_10, START_STOP, ALLOW_MEDIUM_REMOVAL, GET_CONFIGURATION,
    GET_EVENT_STATUS_NOTIFICATION, MECHANISM_STATUS, REQUEST_SENSE,
})


class DiskEmulateReq(_DiskReq):
    """scsi-disk.c scsi_disk_emulate_reqops."""

    def send_command(self, buf) -> int:
        """scsi-disk.c scsi_disk_emulate_command."""
        s: SCSIHardDisk = self.dev
        req = self
        op = req.cmd.buf[0]

        if op not in _NO_MEDIUM_OK_OPCODES and not s._blk_is_available():
            self.check_condition(SENSE_CODE["NO_MEDIUM"])
            return 0

        # FIXME in QEMU: very large ALLOCATION LENGTHs are rejected.
        if req.cmd.xfer > 65536:
            return self._illegal_request()
        self.buflen = max(4096, req.cmd.xfer)
        if self.iov_base is None:
            self.iov_base = bytearray(self.buflen)
        outbuf = self.iov_base
        outbuf[:self.buflen] = bytes(self.buflen)

        if op == TEST_UNIT_READY:
            assert s._blk_is_available()
        elif op == INQUIRY:
            if s._emulate_inquiry(req, outbuf) < 0:
                return self._illegal_request()
        elif op in (MODE_SENSE, MODE_SENSE_10):
            if s._emulate_mode_sense(self, outbuf) < 0:
                return self._illegal_request()
        elif op == READ_TOC:
            if s._emulate_read_toc(req, outbuf) < 0:
                return self._illegal_request()
        elif op in (RESERVE, RELEASE):
            if req.cmd.buf[1] & 1:
                return self._illegal_request()
        elif op in (RESERVE_10, RELEASE_10):
            if req.cmd.buf[1] & 3:
                return self._illegal_request()
        elif op == START_STOP:
            if s._emulate_start_stop(self) < 0:
                return 0
        elif op == ALLOW_MEDIUM_REMOVAL:
            s.tray_locked = bool(req.cmd.buf[4] & 1)
            # blk_lock_medium: no-op for an image file / empty drive
        elif op == READ_CAPACITY_10:
            outbuf[0:8] = bytes(8)
            nb_sectors = s._nb_sectors()
            if not nb_sectors:
                self.check_condition(SENSE_CODE["LUN_NOT_READY"])
                return 0
            if (req.cmd.buf[8] & 1) == 0 and req.cmd.lba:
                return self._illegal_request()
            nb_sectors //= s.blocksize // BDRV_SECTOR_SIZE
            nb_sectors -= 1  # address of the last sector
            s.max_lba = nb_sectors
            if nb_sectors > UINT32_MAX:  # clip to 2TB
                nb_sectors = UINT32_MAX
            _st32(outbuf, 0, nb_sectors)
            outbuf[4] = 0
            outbuf[5] = 0
            outbuf[6] = (s.blocksize >> 8) & 0xFF
            outbuf[7] = 0
        elif op == REQUEST_SENSE:
            # Just return "NO SENSE".
            data = scsi_convert_sense(None, 0, self.buflen, (req.cmd.buf[1] & 1) == 0)
            outbuf[:len(data)] = data
        elif op == MECHANISM_STATUS:
            if s._emulate_mechanism_status(outbuf) < 0:
                return self._illegal_request()
        elif op == GET_CONFIGURATION:
            if s._get_configuration(outbuf) < 0:
                return self._illegal_request()
        elif op == GET_EVENT_STATUS_NOTIFICATION:
            if s._get_event_status_notification(self, outbuf) < 0:
                return self._illegal_request()
        elif op == READ_DISC_INFORMATION:
            if s._read_disc_information(self, outbuf) < 0:
                return self._illegal_request()
        elif op == READ_DVD_STRUCTURE:
            if s._read_dvd_structure(self, outbuf) < 0:
                return self._illegal_request()
        elif op == SERVICE_ACTION_IN_16:
            if (req.cmd.buf[1] & 31) != SAI_READ_CAPACITY_16:
                return self._illegal_request()
            outbuf[:req.cmd.xfer] = bytes(req.cmd.xfer)
            nb_sectors = s._nb_sectors()
            if not nb_sectors:
                self.check_condition(SENSE_CODE["LUN_NOT_READY"])
                return 0
            if (req.cmd.buf[14] & 1) == 0 and req.cmd.lba:
                return self._illegal_request()
            nb_sectors //= s.blocksize // BDRV_SECTOR_SIZE
            nb_sectors -= 1
            s.max_lba = nb_sectors
            _st64(outbuf, 0, nb_sectors)
            outbuf[8] = 0
            outbuf[9] = 0
            outbuf[10] = (s.blocksize >> 8) & 0xFF
            outbuf[11] = 0
            outbuf[12] = 0
            outbuf[13] = s._physical_block_exp()
            if s.discard_granularity:  # TPE bit
                outbuf[14] = 0x80
        elif op == SYNCHRONIZE_CACHE:
            # blk_aio_flush -> scsi_aio_complete (in-line)
            self._aio_complete(0)
            return 0
        elif op == SEEK_10:
            if req.cmd.lba > s.max_lba:
                self.check_condition(SENSE_CODE["LBA_OUT_OF_RANGE"])
                return 0
        elif op in (MODE_SELECT, MODE_SELECT_10, UNMAP, WRITE_SAME_10,
                    WRITE_SAME_16, FORMAT_UNIT):
            pass
        elif op in (VERIFY_10, VERIFY_12, VERIFY_16):
            if req.cmd.buf[1] & 6:
                return self._illegal_request()
        else:
            self.check_condition(SENSE_CODE["INVALID_OPCODE"])
            return 0

        assert self.aiocb is None
        self.iov_len = min(self.buflen, req.cmd.xfer)
        if self.iov_len == 0:
            scsi_req_complete(self, GOOD)
        if self.cmd.mode == SCSI_XFER_TO_DEV:
            assert self.iov_len == req.cmd.xfer
            return -self.iov_len
        return self.iov_len

    def _illegal_request(self) -> int:
        if self.status == -1:
            self.check_condition(SENSE_CODE["INVALID_FIELD"])
        return 0

    def read_data(self) -> None:
        """scsi-disk.c scsi_disk_emulate_read_data."""
        buflen = self.iov_len
        if buflen:
            self.iov_len = 0
            self.started = True
            scsi_req_data(self, buflen)
            return
        # This also clears the sense buffer for REQUEST SENSE.
        scsi_req_complete(self, GOOD)

    def write_data(self) -> None:
        """scsi-disk.c scsi_disk_emulate_write_data."""
        if self.iov_len:
            buflen = self.iov_len
            self.iov_len = 0
            scsi_req_data(self, buflen)
            return
        s: SCSIHardDisk = self.dev
        op = self.cmd.buf[0]
        if op in (MODE_SELECT, MODE_SELECT_10):
            s._emulate_mode_select(self, self.iov_base)
        elif op == UNMAP:
            s._emulate_unmap(self, self.iov_base)
        elif op in (VERIFY_10, VERIFY_12, VERIFY_16):
            if self.status == -1:
                self.check_condition(SENSE_CODE["INVALID_FIELD"])
        elif op in (WRITE_SAME_10, WRITE_SAME_16):
            s._emulate_write_same(self, self.iov_base)
        elif op == FORMAT_UNIT:
            scsi_req_complete(self, GOOD)
        else:  # pragma: no cover
            raise AssertionError("abort()")


# scsi-disk.c scsi_disk_reqops_dispatch[]; anything else -> emulate reqops.
SCSI_DISK_REQOPS_DISPATCH = {op: DiskDMAReq for op in (_DMA_READ_OPS | _DMA_WRITE_OPS)}


# ---------------------------------------------------------------------------
# The scsi-hd device
# ---------------------------------------------------------------------------
class SCSIHardDisk:
    """scsi-disk.c "scsi-hd" (SCSIDiskState + SCSIDevice) with q800 defaults.

    ``image`` is the raw disk image (``-drive format=raw``).  A ``bytearray``
    (or writable memoryview) is written in place by WRITE commands; pass
    ``bytes`` or ``read_only=True`` for a write-protected disk.
    """

    def __init__(self, image, *,
                 vendor: Optional[str] = " SEAGATE",
                 product: Optional[str] = "          ST225N",
                 version: Optional[str] = "1.0 ",
                 quirk_mode_page_vendor_specific_apple: bool = True,
                 blocksize: int = 512,              # logical_block_size
                 physical_block_size: int = 512,
                 serial: Optional[str] = None,
                 device_id: Optional[str] = None,
                 drive_id: str = "hd0",             # blk_name(): -drive id=
                 wwn: int = 0, port_wwn: int = 0, port_index: int = 0,
                 removable: bool = False, dpofua: bool = True,
                 read_only: bool = False, write_cache: bool = True,
                 rotation_rate: int = 0, scsi_version: int = 5,
                 max_unmap_size: int = DEFAULT_MAX_UNMAP_SIZE,
                 max_io_size: int = DEFAULT_MAX_IO_SIZE,
                 min_io_size: int = 0, opt_io_size: int = 0,
                 discard_granularity: int = -1,
                 cyls: int = 0, heads: int = 0, secs: int = 0) -> None:
        if image is None:
            # scsi_realize: !removable && !blk_is_inserted
            raise ValueError("Device needs media, but drive is empty")
        self._init_state(image, scsi_version=scsi_version, wwn=wwn, port_wwn=port_wwn,
                         logical_block_size=blocksize,
                         physical_block_size=physical_block_size,
                         min_io_size=min_io_size, opt_io_size=opt_io_size,
                         port_index=port_index, max_unmap_size=max_unmap_size,
                         max_io_size=max_io_size, rotation_rate=rotation_rate,
                         write_cache=write_cache)
        self.removable = removable                 # SCSI_DISK_F_REMOVABLE
        self.dpofua = dpofua                       # SCSI_DISK_F_DPOFUA
        self.quirks = (1 << SCSI_DISK_QUIRK_MODE_PAGE_VENDOR_SPECIFIC_APPLE
                       if quirk_mode_page_vendor_specific_apple else 0)
        self.read_only = read_only or isinstance(image, bytes)

        # scsi_hd_realize
        if blocksize < 512 or blocksize & (blocksize - 1):
            raise ValueError("logical_block_size must be a power of 2 >= 512")
        self.blocksize = self.logical_block_size
        self.type = TYPE_DISK
        self.product = product if product is not None else "QEMU HARDDISK"
        self._scsi_realize(version=version, vendor=vendor, serial=serial,
                           device_id=device_id, drive_id=drive_id,
                           discard_granularity=discard_granularity,
                           cyls=cyls, heads=heads, secs=secs)

    def _init_state(self, image, *, scsi_version: int, wwn: int, port_wwn: int,
                    logical_block_size: int, physical_block_size: int,
                    min_io_size: int, opt_io_size: int, port_index: int,
                    max_unmap_size: int, max_io_size: int, rotation_rate: int,
                    write_cache: bool) -> None:
        """Instance state shared by scsi-hd and scsi-cd (property defaults)."""
        self.image = image
        # SCSIDevice
        self.bus: Optional[SCSIBus] = None
        self.channel = 0
        self.id = -1
        self.lun = -1
        self.type = TYPE_DISK
        self.unit_attention = SENSE_CODE["NO_SENSE"]
        self.sense = bytearray(SCSI_SENSE_BUF_SIZE)
        self.sense_len = 0
        self.sense_is_ua = False
        self.requests: list[SCSIRequest] = []
        self.max_lba = 0
        self.scsi_version = 0
        self.default_scsi_version = scsi_version
        self.wwn = wwn
        self.port_wwn = port_wwn
        # BlockConf
        self.logical_block_size = logical_block_size
        self.physical_block_size = physical_block_size
        self.min_io_size = min_io_size
        self.opt_io_size = opt_io_size
        # SCSIDiskState
        self.removable = False
        self.dpofua = False
        self.quirks = 0
        self.port_index = port_index
        self.max_unmap_size = max_unmap_size
        self.max_io_size = max_io_size
        self.rotation_rate = rotation_rate
        self.media_changed = False
        self.media_event = False
        self.eject_request = False
        self.tray_open = False
        self.tray_locked = False
        self.read_only = False
        self.write_cache = write_cache             # blk_enable_write_cache

    def _scsi_realize(self, *, version, vendor, serial, device_id, drive_id,
                      discard_granularity, cyls, heads, secs) -> None:
        """scsi-disk.c scsi_realize (after the type-specific realize)."""
        if self.type == TYPE_DISK:
            if not (cyls or heads or secs):
                cyls, heads, secs = hd_geometry_guess(self.image, self._nb_sectors())
        self.cyls, self.heads, self.secs = cyls, heads, secs
        if self.type == TYPE_ROM:
            self.read_only = True
        if discard_granularity == -1:
            discard_granularity = max(self.logical_block_size, DEFAULT_DISCARD_GRANULARITY)
        self.discard_granularity = discard_granularity
        self.version = version if version is not None else QEMU_HW_VERSION
        self.vendor = vendor if vendor is not None else "QEMU"
        if serial is not None and len(serial) > MAX_SERIAL_LEN:
            raise ValueError(f"The serial number can't be longer than {MAX_SERIAL_LEN} characters")
        self.serial = serial
        if device_id is None:
            if serial is not None:
                if len(serial) > MAX_SERIAL_LEN_FOR_DEVID:
                    raise ValueError("serial too long to be the default device_id")
                device_id = serial
            elif drive_id:
                device_id = drive_id
        self.device_id = device_id

    # --- block backend helpers -----------------------------------------------
    def _blk_is_inserted(self) -> bool:
        """blk_is_inserted: a medium (BlockDriverState) is attached."""
        return self.image is not None

    def _nb_sectors(self) -> int:
        """blk_get_geometry: image size in 512-byte sectors (rounded up);
        0 when no medium is inserted."""
        if self.image is None:
            return 0
        return (len(self.image) + BDRV_SECTOR_SIZE - 1) // BDRV_SECTOR_SIZE

    def _blk_is_available(self) -> bool:
        # blk_is_inserted && !blk_dev_is_tray_open (removable dev ops only)
        return self._blk_is_inserted() and not (self.removable and self.tray_open)

    def _blk_is_writable(self) -> bool:
        return not self.read_only

    def _physical_block_exp(self) -> int:
        """include/hw/block/block.h get_physical_block_exp."""
        exp, size = 0, self.physical_block_size
        while size > self.logical_block_size:
            exp += 1
            size >>= 1
        return exp

    def _blk_preadv(self, offset: int, buf: bytearray, n: int) -> int:
        """blk_aio_preadv into buf[0:n] (bytes past EOF read as zero)."""
        img = self.image
        avail = max(0, min(n, len(img) - offset))
        if avail:
            with memoryview(img) as mv:
                buf[0:avail] = mv[offset:offset + avail]
        if avail < n:
            buf[avail:n] = bytes(n - avail)
        return 0

    def _blk_pwritev(self, offset: int, buf: bytearray, n: int) -> int:
        """blk_aio_pwritev from buf[0:n] (never grows the image)."""
        img = self.image
        avail = max(0, min(n, len(img) - offset))
        if avail:
            with memoryview(buf) as mv:
                img[offset:offset + avail] = mv[:avail]
        return 0

    # --- SCSIDeviceClass hooks ----------------------------------------------------
    def alloc_req(self, tag: int, lun: int, buf, hba_private) -> SCSIRequest:
        """scsi-disk.c scsi_new_request (scsi_disk_reqops_dispatch)."""
        ops = SCSI_DISK_REQOPS_DISPATCH.get(buf[0], DiskEmulateReq)
        return ops(self, tag, lun, hba_private)

    def unit_attention_reported(self) -> None:
        """scsi-disk.c scsi_disk_unit_attention_reported."""
        if self.media_changed:
            self.media_changed = False
            scsi_device_set_ua(self, SENSE_CODE["MEDIUM_CHANGED"])

    # --- BlockDevOps (scsi_disk_removable_block_ops) ----------------------------------
    def change_media_cb(self, load: bool) -> None:
        """scsi-disk.c scsi_cd_change_media_cb.

        Called by the block layer (blk_dev_change_media_cb) when the host
        opens/closes the tray or inserts/removes a medium (QMP eject /
        change / blockdev-*-tray).  Never called at realize or reset: a
        -drive opened before the device attaches has no dev_ops yet, and an
        empty drive has no medium to attach.  Only removable devices
        (scsi-cd, scsi-hd removable=on) have this hook.
        """
        if not self.removable:
            return
        self.media_changed = load
        self.tray_open = not load
        scsi_device_set_ua(self, SENSE_CODE["UNIT_ATTENTION_NO_MEDIUM"])
        self.media_event = True
        self.eject_request = False

    def eject_request_cb(self, force: bool) -> None:
        """scsi-disk.c scsi_cd_eject_request_cb (host asked a locked tray to open)."""
        if not self.removable:
            return
        self.eject_request = True
        if force:
            self.tray_locked = False

    def reset(self) -> None:
        """scsi-disk.c scsi_disk_reset (device legacy reset)."""
        scsi_device_purge_requests(self, SENSE_CODE["RESET"])
        nb_sectors = self._nb_sectors() // (self.blocksize // BDRV_SECTOR_SIZE)
        if nb_sectors:
            nb_sectors -= 1
        self.max_lba = nb_sectors
        self.tray_locked = False
        self.tray_open = False
        self.scsi_version = self.default_scsi_version

    def set_ua(self, sense: SCSISense) -> None:
        scsi_device_set_ua(self, sense)

    # --- INQUIRY ----------------------------------------------------------------
    def _emulate_vpd_page(self, req: SCSIRequest, outbuf: bytearray) -> int:
        """scsi-disk.c scsi_disk_emulate_vpd_page."""
        page_code = req.cmd.buf[2]
        outbuf[0] = self.type & 0x1F
        outbuf[1] = page_code
        outbuf[2] = 0x00
        outbuf[3] = 0x00
        start = buflen = 4

        if page_code == 0x00:  # supported page codes
            pages = [0x00]
            if self.serial is not None:
                pages.append(0x80)
            pages.append(0x83)
            if self.type == TYPE_DISK:
                pages += [0xB0, 0xB1, 0xB2]
            outbuf[buflen:buflen + len(pages)] = bytes(pages)
            buflen += len(pages)
        elif page_code == 0x80:  # unit serial number
            if self.serial is None:
                return -1
            sn = self.serial.encode("latin-1")[:MAX_SERIAL_LEN]
            outbuf[buflen:buflen + len(sn)] = sn
            buflen += len(sn)
        elif page_code == 0x83:  # device identification
            did = self.device_id.encode("latin-1") if self.device_id else b""
            id_len = min(len(did), 255 - 8)
            if id_len:
                outbuf[buflen:buflen + 4] = bytes((0x2, 0, 0, id_len))
                buflen += 4
                outbuf[buflen:buflen + id_len] = did[:id_len]
                buflen += id_len
            if self.wwn:
                outbuf[buflen:buflen + 4] = bytes((0x1, 0x3, 0, 8))
                buflen += 4
                _st64(outbuf, buflen, self.wwn)
                buflen += 8
            if self.port_wwn:
                outbuf[buflen:buflen + 4] = bytes((0x61, 0x93, 0, 8))
                buflen += 4
                _st64(outbuf, buflen, self.port_wwn)
                buflen += 8
            if self.port_index:
                outbuf[buflen:buflen + 4] = bytes((0x61, 0x94, 0, 4))
                _st16(outbuf, buflen + 2, self.port_index)
                buflen += 4
        elif page_code == 0xB0:  # block limits
            if self.type == TYPE_ROM:
                return -1
            bs = self.blocksize
            unmap_sectors = self.discard_granularity // bs
            min_io = self.min_io_size // bs
            opt_io = self.opt_io_size // bs
            max_unmap_sectors = self.max_unmap_size // bs
            max_io_sectors = self.max_io_size // bs
            # blk_get_max_transfer: no driver limit -> INT_MAX
            max_io_sectors_blk = INT_MAX // bs
            max_io_sectors = (min(max_io_sectors_blk, max_io_sectors)
                              if max_io_sectors_blk and max_io_sectors
                              else (max_io_sectors_blk or max_io_sectors))
            # hw/scsi/emulation.c scsi_emulate_block_limits
            o = buflen
            outbuf[o:o + 0x3C] = bytes(0x3C)
            outbuf[o] = 1  # wsnz
            if max_io_sectors:
                _st16(outbuf, o + 2, min(min_io, max_io_sectors))
                _st32(outbuf, o + 4, max_io_sectors)
                _st32(outbuf, o + 8, min(opt_io, max_io_sectors))
            else:
                _st16(outbuf, o + 2, min_io)
                _st32(outbuf, o + 8, opt_io)
            _st32(outbuf, o + 16, max_unmap_sectors)
            _st32(outbuf, o + 20, 255)  # max unmap descriptors
            _st32(outbuf, o + 24, unmap_sectors)
            _st32(outbuf, o + 36, max_io_sectors)
            buflen += 0x3C
        elif page_code == 0xB1:  # block device characteristics
            buflen = 0x40
            outbuf[4] = (self.rotation_rate >> 8) & 0xFF
            outbuf[5] = self.rotation_rate & 0xFF
            outbuf[6] = 0
            outbuf[7] = 0
            outbuf[8] = 0
        elif page_code == 0xB2:  # thin provisioning
            buflen = 8
            outbuf[4] = 0
            outbuf[5] = 0xE0
            outbuf[6] = 2 if self.discard_granularity else 1
            outbuf[7] = 0
        else:
            return -1
        assert buflen - start <= 255
        outbuf[start - 1] = buflen - start
        return buflen

    def _emulate_inquiry(self, req: SCSIRequest, outbuf: bytearray) -> int:
        """scsi-disk.c scsi_disk_emulate_inquiry.

        NB: the caller transfers MIN(buflen, cmd.xfer) bytes regardless of the
        length returned here (QEMU ignores it except for the < 0 check).
        """
        if req.cmd.buf[1] & 0x1:
            return self._emulate_vpd_page(req, outbuf)
        if req.cmd.buf[2] != 0:
            return -1
        buflen = min(req.cmd.xfer, SCSI_MAX_INQUIRY_LEN)
        outbuf[0] = self.type & 0x1F
        outbuf[1] = 0x80 if self.removable else 0
        outbuf[16:32] = _strpad(self.product, 16)
        outbuf[8:16] = _strpad(self.vendor, 8)
        ver = self.version.encode("latin-1")[:4]
        outbuf[32:36] = ver + bytes(4 - len(ver))
        outbuf[2] = self.default_scsi_version & 0xFF
        outbuf[3] = 2 | 0x10  # format 2, HiSup
        if buflen > 36:
            outbuf[4] = (buflen - 5) & 0xFF
        else:
            outbuf[4] = 36 - 5
        outbuf[7] = 0x10 | (0x02 if req.bus.tcq else 0)  # Sync, TCQ
        return buflen

    # --- MODE SENSE / MODE SELECT -------------------------------------------------
    def mode_sense_page(self, page: int, page_control: int) -> Optional[bytearray]:
        """scsi-disk.c mode_sense_page: returns header+page bytes, or None.

        Offsets in ``p`` are relative to the 2-byte page header, as in QEMU.
        """
        assert page < 0x3F
        if (MODE_SENSE_VALID.get(page, 0) & (1 << self.type)) == 0:
            return None
        changeable = page_control == 1
        if page == MODE_PAGE_HD_GEOMETRY:
            length = 0x16
            p = bytearray(length)
            if not changeable:
                c = self.cyls
                p[0:3] = (c & 0xFFFFFF).to_bytes(3, "big")
                p[3] = self.heads & 0xFF
                p[4:7] = (c & 0xFFFFFF).to_bytes(3, "big")   # write precomp
                p[7:10] = (c & 0xFFFFFF).to_bytes(3, "big")  # reduced current
                p[10] = 0
                p[11] = 200                                  # step rate
                p[12] = p[13] = p[14] = 0xFF                 # landing zone
                p[18] = (5400 >> 8) & 0xFF                   # 5400 rpm
                p[19] = 5400 & 0xFF
        elif page == MODE_PAGE_FLEXIBLE_DISK_GEOMETRY:
            length = 0x1E
            p = bytearray(length)
            if not changeable:
                c = self.cyls
                p[0] = 5000 >> 8                             # 5 Mbit/s
                p[1] = 5000 & 0xFF
                p[2] = self.heads & 0xFF
                p[3] = self.secs & 0xFF
                p[4] = (self.blocksize >> 8) & 0xFF
                p[6] = (c >> 8) & 0xFF
                p[7] = c & 0xFF
                p[8] = (c >> 8) & 0xFF
                p[9] = c & 0xFF
                p[10] = (c >> 8) & 0xFF
                p[11] = c & 0xFF
                p[12] = 0
                p[13] = 1
                p[14] = 1
                p[15] = 0
                p[16] = 1
                p[17] = 1
                p[18] = 1
                p[26] = (5400 >> 8) & 0xFF
                p[27] = 5400 & 0xFF
        elif page == MODE_PAGE_CACHING:
            length = 0x12
            p = bytearray(length)
            if changeable or self.write_cache:
                p[0] = 4  # WCE
        elif page == MODE_PAGE_R_W_ERROR:
            length = 10
            p = bytearray(length)
            if changeable:
                if self.type == TYPE_ROM:
                    p[0] = 0x80
            else:
                p[0] = 0x80  # automatic write reallocation enabled
                if self.type == TYPE_ROM:
                    p[1] = 0x20
        elif page == MODE_PAGE_AUDIO_CTL:
            length = 14
            p = bytearray(length)
        elif page == MODE_PAGE_CAPABILITIES:
            length = 0x14
            p = bytearray(length)
            if not changeable:
                p[0] = 0x3B   # CD-R & CD-RW read
                p[1] = 0      # writing not supported
                p[2] = 0x7F   # audio, composite, digital out, mode 2 form 1&2, multi session
                p[3] = 0xFF   # CD DA, DA accurate, RW supported/corrected, C2, ISRC, UPC, bar code
                p[4] = 0x2D | (2 if self.tray_locked else 0)  # locking, jumper, eject, tray
                p[5] = 0      # no volume & mute control, no changer
                _st16(p, 6, 50 * 176)    # 50x read speed
                _st16(p, 8, 2)           # two volume levels
                _st16(p, 10, 2048)       # 2M buffer
                _st16(p, 12, 16 * 176)   # 16x read speed current
                _st16(p, 16, 16 * 176)   # 16x write speed
                _st16(p, 18, 16 * 176)   # 16x write speed current
        elif page == MODE_PAGE_APPLE_VENDOR:
            if self.quirks & (1 << SCSI_DISK_QUIRK_MODE_PAGE_APPLE_VENDOR):
                length = 0x1E
                p = bytearray(length)
                if not changeable:
                    # strcpy(p + 8, ...): its NUL lands at p[30], i.e. just past
                    # the page in the already-zeroed outbuf -- not observable.
                    p[8:30] = b"APPLE COMPUTER, INC   "
            else:
                return None
        elif page == MODE_PAGE_VENDOR_SPECIFIC:
            if self.type == TYPE_DISK and (
                    self.quirks & (1 << SCSI_DISK_QUIRK_MODE_PAGE_VENDOR_SPECIFIC_APPLE)):
                length = 0x2
                p = bytearray(length)
                if changeable:
                    p[0] = 0xFF
                    p[1] = 0xFF
            else:
                return None
        else:  # pragma: no cover - mode_sense_valid[] already filtered
            return None
        assert length + 2 <= SCSI_MAX_MODE_LEN
        return bytearray((page, length)) + p

    def _emulate_mode_sense(self, r: DiskEmulateReq, outbuf: bytearray) -> int:
        """scsi-disk.c scsi_disk_emulate_mode_sense."""
        cdb = r.cmd.buf
        dbd = (cdb[1] & 0x8) != 0
        page = cdb[2] & 0x3F
        page_control = (cdb[2] & 0xC0) >> 6
        outbuf[:r.cmd.xfer] = bytes(r.cmd.xfer)

        if self.type == TYPE_DISK:
            dev_specific_param = 0x10 if self.dpofua else 0
            if not self._blk_is_writable():
                dev_specific_param |= 0x80  # read-only
        elif self.quirks & (1 << SCSI_DISK_QUIRK_MODE_SENSE_ROM_USE_DBD):
            # Use DBD from the request, unless MODE_PAGE_APPLE_VENDOR is asked
            # for: that must never return a block descriptor (MacOS CD-ROM
            # detection fails otherwise).
            dev_specific_param = 0x00
            if (self.quirks & (1 << SCSI_DISK_QUIRK_MODE_PAGE_APPLE_VENDOR) and
                    page == MODE_PAGE_APPLE_VENDOR):
                dbd = True
        else:
            # MMC: CD/DVD drives have no block descriptors and no
            # device-specific parameter.
            dev_specific_param = 0x00
            dbd = True

        six = cdb[0] == MODE_SENSE
        if six:
            outbuf[1] = 0                   # default media type
            outbuf[2] = dev_specific_param
            outbuf[3] = 0                   # block descriptor length
            p = 4
        else:
            outbuf[2] = 0
            outbuf[3] = dev_specific_param
            outbuf[6] = outbuf[7] = 0
            p = 8

        nb_sectors = self._nb_sectors()
        if not dbd and nb_sectors:
            if six:
                outbuf[3] = 8
            else:
                outbuf[7] = 8
            nb_sectors //= self.blocksize // BDRV_SECTOR_SIZE
            if nb_sectors > 0xFFFFFF:
                nb_sectors = 0
            outbuf[p + 0] = 0               # media density code
            outbuf[p + 1] = (nb_sectors >> 16) & 0xFF
            outbuf[p + 2] = (nb_sectors >> 8) & 0xFF
            outbuf[p + 3] = nb_sectors & 0xFF
            outbuf[p + 4] = 0
            outbuf[p + 5] = 0               # bytes 5-7: block length
            outbuf[p + 6] = (self.blocksize >> 8) & 0xFF
            outbuf[p + 7] = 0
            p += 8

        if page_control == 3:  # saved values
            r.check_condition(SENSE_CODE["SAVING_PARAMS_NOT_SUPPORTED"])
            return -1

        if page == MODE_PAGE_ALLS:
            for pg in range(0x3F):
                data = self.mode_sense_page(pg, page_control)
                if data is not None:
                    outbuf[p:p + len(data)] = data
                    p += len(data)
        else:
            data = self.mode_sense_page(page, page_control)
            if data is None:
                return -1
            outbuf[p:p + len(data)] = data
            p += len(data)

        buflen = p
        if six:
            outbuf[0] = (buflen - 1) & 0xFF
        else:
            outbuf[0] = ((buflen - 2) >> 8) & 0xFF
            outbuf[1] = (buflen - 2) & 0xFF
        return buflen

    def _check_mode_select(self, page: int, inbuf, off: int, inlen: int) -> int:
        """scsi-disk.c scsi_disk_check_mode_select (inbuf[off:] = page body)."""
        expected_len = inlen + 2
        if expected_len > SCSI_MAX_MODE_LEN:
            return -1
        if page == MODE_PAGE_ALLS:
            return -1
        mode_current = self.mode_sense_page(page, 0)
        if mode_current is None or expected_len > len(mode_current):
            return -1
        mode_changeable = self.mode_sense_page(page, 1)
        assert len(mode_changeable) == len(mode_current)
        for i in range(2, expected_len):
            if ((mode_current[i] ^ inbuf[off + i - 2]) & ~mode_changeable[i]) & 0xFF:
                return -1
        return 0

    def _apply_mode_select(self, page: int, inbuf, off: int, length: int) -> None:
        """scsi-disk.c scsi_disk_apply_mode_select."""
        if page == MODE_PAGE_CACHING and length > 0:
            self.write_cache = (inbuf[off] & 4) != 0

    def _mode_select_pages(self, r: DiskEmulateReq, inbuf, off: int, length: int,
                           change: bool) -> int:
        """scsi-disk.c mode_select_pages."""
        while length > 0:
            page = inbuf[off] & 0x3F
            if inbuf[off] & 0x40:
                if length < 4:
                    r.check_condition(SENSE_CODE["INVALID_PARAM_LEN"])
                    return -1
                subpage = inbuf[off + 1]
                page_len = _be16(inbuf, off + 2)
                off += 4
                length -= 4
            else:
                if length < 2:
                    r.check_condition(SENSE_CODE["INVALID_PARAM_LEN"])
                    return -1
                subpage = 0
                page_len = inbuf[off + 1]
                off += 2
                length -= 2
            if subpage:
                r.check_condition(SENSE_CODE["INVALID_PARAM"])
                return -1
            if page_len > length:
                # QEMU tests the quirk *number*, not its bit: quirks & 3.
                if not (self.quirks & SCSI_DISK_QUIRK_MODE_PAGE_TRUNCATED):
                    r.check_condition(SENSE_CODE["INVALID_PARAM_LEN"])
                    return -1
                page_len = length
            if not change:
                if self._check_mode_select(page, inbuf, off, page_len) < 0:
                    r.check_condition(SENSE_CODE["INVALID_PARAM"])
                    return -1
            else:
                self._apply_mode_select(page, inbuf, off, page_len)
            off += page_len
            length -= page_len
        return 0

    def _emulate_mode_select(self, r: DiskEmulateReq, inbuf) -> None:
        """scsi-disk.c scsi_disk_emulate_mode_select."""
        cmd = r.cmd.buf[0]
        length = r.cmd.xfer
        hdr_len = 4 if cmd == MODE_SELECT else 8
        if (r.cmd.buf[1] & 0x11) != 0x10:
            if not (self.quirks & (1 << SCSI_DISK_QUIRK_MODE_PAGE_VENDOR_SPECIFIC_APPLE)):
                r.check_condition(SENSE_CODE["INVALID_FIELD"])  # PF=1, SP=0 only
                return
        if length < hdr_len:
            r.check_condition(SENSE_CODE["INVALID_PARAM_LEN"])
            return
        bd_len = inbuf[3] if cmd == MODE_SELECT else _be16(inbuf, 6)
        length -= hdr_len
        off = hdr_len
        if length < bd_len:
            r.check_condition(SENSE_CODE["INVALID_PARAM_LEN"])
            return
        if bd_len != 0 and bd_len != 8:
            r.check_condition(SENSE_CODE["INVALID_PARAM"])
            return
        if bd_len:  # allow changing the block size
            bs = (inbuf[off + 5] << 16) | (inbuf[off + 6] << 8) | inbuf[off + 7]
            if bs and not (bs & ~0xFE00) and bs != self.blocksize:
                self.blocksize = bs
        length -= bd_len
        off += bd_len
        # Ensure no change is made if there is an error!
        for pass_ in range(2):
            if self._mode_select_pages(r, inbuf, off, length, pass_ == 1) < 0:
                assert pass_ == 0
                return
        # !write_cache: blk_aio_flush -> scsi_aio_complete (same outcome)
        scsi_req_complete(r, GOOD)

    # --- misc emulated commands ------------------------------------------------------
    def _emulate_read_toc(self, req: SCSIRequest, outbuf: bytearray) -> int:
        """scsi-disk.c scsi_disk_emulate_read_toc (not type-checked in QEMU)."""
        msf = req.cmd.buf[1] & 2
        fmt = req.cmd.buf[2] & 0xF
        start_track = req.cmd.buf[6]
        nb_sectors = self._nb_sectors() // (self.blocksize // BDRV_SECTOR_SIZE)
        if fmt == 0:
            data = cdrom_read_toc(nb_sectors, msf, start_track)
            if data is None:
                return -1
        elif fmt == 1:
            data = bytearray(12)
            data[1] = 0x0A
            data[2] = 0x01
            data[3] = 0x01
        elif fmt == 2:
            data = cdrom_read_toc_raw(nb_sectors, msf, start_track)
        else:
            return -1
        outbuf[:len(data)] = data
        return len(data)

    def _emulate_start_stop(self, r: DiskEmulateReq) -> int:
        """scsi-disk.c scsi_disk_emulate_start_stop."""
        b4 = r.cmd.buf[4]
        start = bool(b4 & 1)
        loej = bool(b4 & 2)
        if b4 & 0xF0:  # power condition: no eject/load
            return 0
        if self.removable and loej:
            if not start and not self.tray_open and self.tray_locked:
                r.check_condition(SENSE_CODE["ILLEGAL_REQ_REMOVAL_PREVENTED"]
                                  if self._blk_is_inserted()
                                  else SENSE_CODE["NOT_READY_REMOVAL_PREVENTED"])
                return -1
            if self.tray_open != (not start):
                # blk_eject: bdrv_eject is a no-op for image files / no medium
                self.tray_open = not start
        return 0

    # --- MMC commands (scsi-cd only; scsi-hd answers INVALID FIELD) -------------------
    def _media_is_dvd(self) -> bool:
        """scsi-disk.c media_is_dvd."""
        if self.type != TYPE_ROM or not self._blk_is_available():
            return False
        return self._nb_sectors() > CD_MAX_SECTORS

    def _media_is_cd(self) -> bool:
        """scsi-disk.c media_is_cd."""
        if self.type != TYPE_ROM or not self._blk_is_available():
            return False
        return self._nb_sectors() <= CD_MAX_SECTORS

    def _read_disc_information(self, r: DiskEmulateReq, outbuf: bytearray) -> int:
        """scsi-disk.c scsi_read_disc_information."""
        if self.type != TYPE_ROM:
            return -1
        if r.cmd.buf[1] & 7:  # types 1/2 are only defined for Blu-Ray
            r.check_condition(SENSE_CODE["INVALID_FIELD"])
            return -1
        outbuf[0:34] = bytes(34)
        outbuf[1] = 32
        outbuf[2] = 0xE   # last session complete, disc finalized
        outbuf[3] = 1     # first track on disc
        outbuf[4] = 1     # number of sessions
        outbuf[5] = 1     # first track of last session
        outbuf[6] = 1     # last track of last session
        outbuf[7] = 0x20  # unrestricted use
        outbuf[8] = 0x00  # CD-ROM or DVD-ROM
        return 34

    _RDS_CAPS_SIZE = (2048 + 4, 4 + 4, 0, 188 + 4, 2048 + 4)

    def _read_dvd_structure(self, r: DiskEmulateReq, outbuf: bytearray) -> int:
        """scsi-disk.c scsi_read_dvd_structure."""
        media = r.cmd.buf[1]
        layer = r.cmd.buf[6]
        fmt = r.cmd.buf[7]
        if self.type != TYPE_ROM:
            return -1
        if media != 0:
            r.check_condition(SENSE_CODE["INVALID_FIELD"])
            return -1
        caps = self._RDS_CAPS_SIZE
        if fmt != 0xFF:
            if not self._blk_is_available():
                r.check_condition(SENSE_CODE["NO_MEDIUM"])
                return -1
            if self._media_is_cd():
                r.check_condition(SENSE_CODE["INCOMPATIBLE_FORMAT"])
                return -1
            if fmt >= len(caps):
                return -1
            size = caps[fmt]
            outbuf[0:size] = bytes(size)
        if fmt == 0x00:  # physical format information
            if layer != 0:
                return -1
            nb_sectors = self._nb_sectors()
            outbuf[4] = 1    # DVD-ROM, part version 1
            outbuf[5] = 0xF  # 120mm disc, minimum rate unspecified
            outbuf[6] = 1    # one layer, read-only
            outbuf[7] = 0    # default densities
            _st32(outbuf, 12, (nb_sectors >> 2) - 1)  # end sector
            _st32(outbuf, 16, (nb_sectors >> 2) - 1)  # l0 end sector
        elif fmt in (0x01, 0x04):  # copyright / manufacturing info: all zeros
            pass
        elif fmt == 0xFF:  # list capabilities
            size = 4
            for i, n in enumerate(caps):
                if not n:
                    continue
                outbuf[size] = i
                outbuf[size + 1] = 0x40  # not writable, readable
                _st16(outbuf, size + 2, n)
                size += 4
        else:  # 0x03 (no BCA info) and anything else
            return -1
        _st16(outbuf, 0, size - 2)
        return size

    def _event_status_media(self, outbuf: bytearray, o: int) -> int:
        """scsi-disk.c scsi_event_status_media."""
        media_status = 0
        if self.tray_open:
            media_status = MS_TRAY_OPEN
        elif self._blk_is_inserted():
            media_status = MS_MEDIA_PRESENT
        event_code = MEC_NO_CHANGE
        if media_status != MS_TRAY_OPEN:
            if self.media_event:
                event_code = MEC_NEW_MEDIA
                self.media_event = False
            elif self.eject_request:
                event_code = MEC_EJECT_REQUESTED
                self.eject_request = False
        outbuf[o] = event_code
        outbuf[o + 1] = media_status
        outbuf[o + 2] = 0
        outbuf[o + 3] = 0
        return 4

    def _get_event_status_notification(self, r: DiskEmulateReq, outbuf: bytearray) -> int:
        """scsi-disk.c scsi_get_event_status_notification."""
        buf = r.cmd.buf
        if self.type != TYPE_ROM:
            return -1
        if (buf[1] & 1) == 0:  # asynchronous
            return -1
        size = 4
        outbuf[0] = outbuf[1] = 0
        outbuf[3] = 1 << GESN_MEDIA  # supported events
        if buf[4] & (1 << GESN_MEDIA):
            outbuf[2] = GESN_MEDIA
            size += self._event_status_media(outbuf, size)
        else:
            outbuf[2] = 0x80
        _st16(outbuf, 0, size - 4)
        return size

    def _get_configuration(self, outbuf: bytearray) -> int:
        """scsi-disk.c scsi_get_configuration."""
        if self.type != TYPE_ROM:
            return -1
        if self._media_is_dvd():
            current = MMC_PROFILE_DVD_ROM
        elif self._media_is_cd():
            current = MMC_PROFILE_CD_ROM
        else:
            current = MMC_PROFILE_NONE
        outbuf[0:40] = bytes(40)
        _st32(outbuf, 0, 36)          # bytes after the data length field
        _st16(outbuf, 6, current)
        # Feature 0 - profile list
        outbuf[10] = 0x03             # persistent, current
        outbuf[11] = 8                # two profiles
        _st16(outbuf, 12, MMC_PROFILE_DVD_ROM)
        outbuf[14] = int(current == MMC_PROFILE_DVD_ROM)
        _st16(outbuf, 16, MMC_PROFILE_CD_ROM)
        outbuf[18] = int(current == MMC_PROFILE_CD_ROM)
        # Feature 1 - core feature
        _st16(outbuf, 20, 1)
        outbuf[22] = 0x08 | 0x03      # version 2, persistent, current
        outbuf[23] = 8
        _st32(outbuf, 24, 1)          # SCSI
        outbuf[28] = 1                # DBE = 1, mandatory
        # Feature 3 - removable media feature
        _st16(outbuf, 32, 3)
        outbuf[34] = 0x08 | 0x03
        outbuf[35] = 4
        outbuf[36] = 0x39             # tray, load, eject, unlocked at powerup, lock
        return 40

    def _emulate_mechanism_status(self, outbuf: bytearray) -> int:
        """scsi-disk.c scsi_emulate_mechanism_status."""
        if self.type != TYPE_ROM:
            return -1
        outbuf[0:8] = bytes(8)
        outbuf[5] = 1  # CD-ROM
        return 8

    def _emulate_unmap(self, r: DiskEmulateReq, inbuf) -> None:
        """scsi-disk.c scsi_disk_emulate_unmap.

        -drive's default discard=ignore makes blk_aio_pdiscard a successful
        no-op, so only the parameter validation is observable.
        """
        length = r.cmd.xfer
        if r.cmd.buf[1] & 0x1:  # ANCHOR=1
            r.check_condition(SENSE_CODE["INVALID_FIELD"])
            return
        if (length < 8 or length < _be16(inbuf, 0) + 2 or
                length < _be16(inbuf, 2) + 8 or (_be16(inbuf, 2) & 15)):
            r.check_condition(SENSE_CODE["INVALID_PARAM_LEN"])
            return
        if not self._blk_is_writable():
            r.check_condition(SENSE_CODE["WRITE_PROTECTED"])
            return
        # scsi_unmap_complete_noio loop
        count = _be16(inbuf, 2) >> 4
        off = 8
        while count > 0:
            sector_num = _be64(inbuf, off)
            nb_sectors = _be32(inbuf, off + 8)
            spb = self.blocksize // BDRV_SECTOR_SIZE
            r.sector = sector_num * spb
            r.sector_count = nb_sectors * spb
            if not check_lba_range(self, sector_num, nb_sectors):
                r.check_condition(SENSE_CODE["LBA_OUT_OF_RANGE"])
                return
            # blk_aio_pdiscard: ignored (discard=ignore) -> ret 0
            count -= 1
            off += 16
        scsi_req_complete(r, GOOD)

    def _emulate_write_same(self, r: DiskEmulateReq, inbuf) -> None:
        """scsi-disk.c scsi_disk_emulate_write_same."""
        nb_sectors = scsi_data_cdb_xfer(r.cmd.buf)
        if nb_sectors == 0 or (r.cmd.buf[1] & 0x16):  # PBDATA/LBDATA/ANCHOR
            r.check_condition(SENSE_CODE["INVALID_FIELD"])
            return
        if not self._blk_is_writable():
            r.check_condition(SENSE_CODE["WRITE_PROTECTED"])
            return
        if not check_lba_range(self, r.cmd.lba, nb_sectors):
            r.check_condition(SENSE_CODE["LBA_OUT_OF_RANGE"])
            return
        bs = self.blocksize
        if (r.cmd.buf[1] & 0x1) or not any(inbuf[:bs]):
            # blk_aio_pwrite_zeroes -> scsi_aio_complete
            off = r.cmd.lba * bs
            end = off + nb_sectors * bs
            zeros = bytes(SCSI_WRITE_SAME_MAX)
            while off < end:
                n = min(end - off, SCSI_WRITE_SAME_MAX)
                self._blk_pwritev(off, zeros, n)
                off += n
            r._aio_complete(0)
            return
        # Pattern write in SCSI_WRITE_SAME_MAX chunks (scsi_write_same_complete)
        sector = r.cmd.lba * (bs // BDRV_SECTOR_SIZE)
        remaining = nb_sectors * (bs // BDRV_SECTOR_SIZE)
        iov_len = min(remaining * BDRV_SECTOR_SIZE, SCSI_WRITE_SAME_MAX)
        buf = bytearray(iov_len)
        i = 0
        while i < iov_len:
            l = min(bs, iov_len - i)  # noqa: E741
            buf[i:i + l] = inbuf[:l]
            i += l
        while iov_len:
            self._blk_pwritev(sector << BDRV_SECTOR_BITS, buf, iov_len)
            remaining -= iov_len // BDRV_SECTOR_SIZE
            sector += iov_len // BDRV_SECTOR_SIZE
            iov_len = min(remaining * BDRV_SECTOR_SIZE, iov_len)
        scsi_req_complete(r, GOOD)

    def __repr__(self) -> str:
        size = "no medium" if self.image is None else f"{len(self.image)} bytes"
        return (f"<{type(self).__name__} id={self.id} lun={self.lun} "
                f"{size} bs={self.blocksize}>")


# ---------------------------------------------------------------------------
# The scsi-cd device
# ---------------------------------------------------------------------------
class SCSICDROM(SCSIHardDisk):
    """scsi-disk.c "scsi-cd" (scsi_cd_realize) with the q800 compat props.

    ``image=None`` is the empty drive QEMU's q800 creates by default
    (``scsi0-cd2``: -drive media=cdrom with no file, i.e. a BlockBackend with
    no medium): blk_is_inserted() is false, blk_get_geometry() is 0, so
    max_lba is 0 and every medium-access command fails with NOT READY /
    MEDIUM NOT PRESENT.  A ``bytes``/``bytearray`` image is an inserted ISO
    (never written: scsi-cd is always read-only).

    Realize posts no unit attention (scsi_cd_change_media_cb only runs on a
    host-side tray/medium change); the first non-exempt command after the
    machine reset reports POWER ON/RESET (06/29/00) and media_changed stays
    false, so no MEDIUM CHANGED follows.

    ``drive_id`` is blk_name(): "scsi0-cd2" for q800's default CD-ROM; it is
    the default VPD 0x83 device identifier.  Pass ``drive_id=""`` for an
    anonymous drive (``-device scsi-cd`` without ``drive=``).
    """

    def __init__(self, image=None, *,
                 vendor: Optional[str] = "MATSHITA",
                 product: Optional[str] = "CD-ROM CR-8005",
                 version: Optional[str] = "1.0k",
                 quirk_mode_page_apple_vendor: bool = True,
                 quirk_mode_sense_rom_use_dbd: bool = True,
                 quirk_mode_page_vendor_specific_apple: bool = True,
                 quirk_mode_page_truncated: bool = True,
                 logical_block_size: int = 0,       # 0: blkconf default (512)
                 physical_block_size: int = 0,      # non-zero overrides 2048
                 serial: Optional[str] = None,
                 device_id: Optional[str] = None,
                 drive_id: str = "scsi0-cd2",       # blk_name(): -drive id=
                 wwn: int = 0, port_wwn: int = 0, port_index: int = 0,
                 write_cache: bool = True,
                 scsi_version: int = 5,
                 max_io_size: int = DEFAULT_MAX_IO_SIZE,
                 min_io_size: int = 0, opt_io_size: int = 0,
                 discard_granularity: int = -1) -> None:
        if image is not None and not isinstance(image, (bytes, bytearray, memoryview)):
            raise TypeError("image must be None or a bytes-like ISO image")
        # scsi-cd has no rotation_rate / max_unmap_size properties: zero.
        self._init_state(image, scsi_version=scsi_version, wwn=wwn, port_wwn=port_wwn,
                         logical_block_size=logical_block_size,
                         physical_block_size=physical_block_size,
                         min_io_size=min_io_size, opt_io_size=opt_io_size,
                         port_index=port_index, max_unmap_size=0,
                         max_io_size=max_io_size, rotation_rate=0,
                         write_cache=write_cache)
        self.quirks = ((quirk_mode_page_apple_vendor << SCSI_DISK_QUIRK_MODE_PAGE_APPLE_VENDOR) |
                       (quirk_mode_sense_rom_use_dbd << SCSI_DISK_QUIRK_MODE_SENSE_ROM_USE_DBD) |
                       (quirk_mode_page_vendor_specific_apple
                        << SCSI_DISK_QUIRK_MODE_PAGE_VENDOR_SPECIFIC_APPLE) |
                       (quirk_mode_page_truncated << SCSI_DISK_QUIRK_MODE_PAGE_TRUNCATED))

        # scsi_cd_realize
        blocksize = 2048
        if self.physical_block_size != 0:
            blocksize = self.physical_block_size
        self.blocksize = blocksize
        self.type = TYPE_ROM
        self.removable = True                      # SCSI_DISK_F_REMOVABLE
        self.product = product if product is not None else "QEMU CD-ROM"
        # scsi_realize -> blkconf_blocksizes (no probe for files / no medium)
        for name in ("logical_block_size", "physical_block_size"):
            v = getattr(self, name)
            if v == 0:
                setattr(self, name, BDRV_SECTOR_SIZE)
            elif v < 512 or v & (v - 1):
                raise ValueError(f"{name} must be a power of 2 >= 512")
        self._scsi_realize(version=version, vendor=vendor, serial=serial,
                           device_id=device_id, drive_id=drive_id,
                           discard_granularity=discard_granularity,
                           cyls=0, heads=0, secs=0)


def _strpad(s: str, n: int) -> bytes:
    """cutils.c strpadcpy(buf, n, s, ' ')."""
    b = s.encode("latin-1")[:n]
    return b + b" " * (n - len(b))


__all__ = [
    "SCSIBus", "SCSIHardDisk", "SCSICDROM", "SCSIRequest", "SCSICommand", "SCSISense",
    "SENSE_CODE", "scsi_req_new", "scsi_req_enqueue", "scsi_req_continue",
    "scsi_req_get_buf", "scsi_req_cancel", "scsi_req_get_sense",
    "scsi_device_find", "scsi_cdb_length", "scsi_cdb_xfer",
    "scsi_data_cdb_xfer", "scsi_cmd_lba", "scsi_build_sense_buf",
    "scsi_convert_sense", "scsi_device_set_ua", "scsi_bus_set_ua",
    "GOOD", "CHECK_CONDITION", "SCSI_XFER_NONE", "SCSI_XFER_FROM_DEV",
    "SCSI_XFER_TO_DEV", "SCSI_DMA_BUF_SIZE",
]
