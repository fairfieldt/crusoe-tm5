#!/usr/bin/env python3
"""Make a same-size VAIO CMS candidate by changing only its version banner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from cms_flash_inspect import MAGIC, decompress_envelope, sha256, u32


VERSION_OFFSET = 0x30


class CandidateError(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CandidateError(message)


def make_banner_candidate(baseline: bytes, version: str) -> tuple[bytes, dict[str, Any]]:
    require(len(baseline) >= VERSION_OFFSET, "baseline envelope is too short")
    require(u32(baseline, 0) == MAGIC, "baseline envelope magic changed")
    header_bytes = u32(baseline, 0x08)
    declared_bytes = u32(baseline, 0x0C)
    require(header_bytes == 0x70, "baseline header is not the Sony 0x70-byte header")
    require(declared_bytes == len(baseline), "baseline must end at its declared size")
    require(header_bytes <= len(baseline), "baseline header is truncated")

    try:
        encoded = version.encode("ascii")
    except UnicodeEncodeError as error:
        raise CandidateError("version banner must be ASCII") from error
    field_bytes = header_bytes - VERSION_OFFSET
    require(encoded, "version banner must not be empty")
    require(b"\0" not in encoded, "version banner must not contain NUL")
    require(
        len(encoded) < field_bytes,
        f"version banner must fit with a NUL in {field_bytes} bytes",
    )

    baseline_payload, baseline_details = decompress_envelope(baseline, "baseline normal CMS")
    candidate = bytearray(baseline)
    candidate[VERSION_OFFSET:header_bytes] = bytes(field_bytes)
    candidate[VERSION_OFFSET : VERSION_OFFSET + len(encoded)] = encoded
    candidate = bytes(candidate)
    candidate_payload, candidate_details = decompress_envelope(candidate, "candidate normal CMS")

    require(candidate_payload == baseline_payload, "candidate changed the compressed payload")
    require(
        candidate[:VERSION_OFFSET] == baseline[:VERSION_OFFSET]
        and candidate[header_bytes:] == baseline[header_bytes:],
        "candidate changed bytes outside the version field",
    )
    changed = [index for index, pair in enumerate(zip(baseline, candidate)) if pair[0] != pair[1]]
    require(changed, "candidate banner is byte-identical to the baseline")
    require(
        min(changed) >= VERSION_OFFSET and max(changed) < header_bytes,
        "candidate differences escaped the version field",
    )

    return candidate, {
        "mode": "banner-only-candidate",
        "hardware_writes_performed": 0,
        "baseline_sha256": sha256(baseline),
        "candidate_sha256": sha256(candidate),
        "container_bytes": len(candidate),
        "header_bytes": header_bytes,
        "payload_bytes": candidate_details["payload_bytes"],
        "payload_sha256": sha256(candidate_payload),
        "payload_unchanged": True,
        "old_version": baseline_details["version"],
        "new_version": candidate_details["version"],
        "changed_byte_count": len(changed),
        "first_changed_offset": f"0x{min(changed):x}",
        "last_changed_offset": f"0x{max(changed):x}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        baseline = args.baseline.read_bytes()
        candidate, details = make_banner_candidate(baseline, args.version)
        require(not args.output.exists(), f"refusing to replace existing {args.output}")
        args.output.write_bytes(candidate)
    except (CandidateError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(details, indent=2))
    else:
        print(
            f"candidate: {details['candidate_sha256']} bytes={details['container_bytes']} "
            f"changed={details['changed_byte_count']} payload_unchanged=true"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
