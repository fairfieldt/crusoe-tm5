#!/usr/bin/env python3
"""Inspect Transmeta .cru update capsules without executing vendor code."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Callable


HEADER_BYTES = 0xC0
SIGNED_HEADER_MARKERS = {0x1F3D5B7A, 0x1F3D5B7B}
DSA_NAME = b"dsa_verify\x00"


class CruError(ValueError):
    pass


def u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def hex_int(value: int) -> str:
    return f"0x{value:x}"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha1(data: bytes) -> bytes:
    return hashlib.sha1(data).digest()


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment


def decompress_one_gzip(member: bytes) -> bytes:
    stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
    payload = stream.decompress(member) + stream.flush()
    if not stream.eof:
        raise CruError("declared gzip member is truncated")
    if stream.unused_data or stream.unconsumed_tail:
        raise CruError("declared gzip size includes data after the first member")
    return payload


def integer_decoders() -> dict[str, Callable[[bytes], int]]:
    def words(data: bytes, fmt: str, reverse: bool) -> int:
        values = list(struct.unpack(f"{fmt}{len(data) // 4}I", data))
        if reverse:
            values.reverse()
        result = 0
        for value in values:
            result = (result << 32) | value
        return result

    return {
        "bytes-big": lambda data: int.from_bytes(data, "big"),
        "bytes-little": lambda data: int.from_bytes(data, "little"),
        "little-words-high-first": lambda data: words(data, "<", False),
        "big-words-low-first": lambda data: words(data, ">", True),
    }


def find_embedded_dsa(payload: bytes, load_base: int) -> list[dict[str, Any]]:
    """Find the four bignum descriptors immediately before dsa_verify."""
    results: list[dict[str, Any]] = []
    start = 0
    while True:
        name_offset = payload.find(DSA_NAME, start)
        if name_offset < 0:
            break
        start = name_offset + 1
        descriptor_offset = name_offset - 4 * 16
        if descriptor_offset < 0:
            continue

        descriptors = []
        raw_values = []
        valid = True
        for index, label in enumerate(("p", "q", "g", "y")):
            length, capacity, sign, address = struct.unpack_from(
                "<IIII", payload, descriptor_offset + index * 16
            )
            data_offset = address - load_base
            byte_length = length * 4
            if (
                length == 0
                or length != capacity
                or sign not in (0, 1)
                or data_offset < 0
                or data_offset + byte_length > len(payload)
            ):
                valid = False
                break
            raw = payload[data_offset : data_offset + byte_length]
            raw_values.append(raw)
            descriptors.append(
                {
                    "label": label,
                    "words": length,
                    "capacity_words": capacity,
                    "sign": sign,
                    "runtime_address": hex_int(address),
                    "payload_offset": hex_int(data_offset),
                    "little_endian_hex": hex(int.from_bytes(raw, "little"))[2:],
                }
            )
        if not valid:
            continue

        p, q, g, y = (int.from_bytes(raw, "little") for raw in raw_values)
        invariants = {
            "p_bits": p.bit_length(),
            "q_bits": q.bit_length(),
            "q_divides_p_minus_1": q > 1 and (p - 1) % q == 0,
            "g_in_q_subgroup": p > 2 and q > 1 and pow(g, q, p) == 1,
            "y_in_q_subgroup": p > 2 and q > 1 and pow(y, q, p) == 1,
            "values_in_range": 1 < g < p and 1 < y < p,
        }
        results.append(
            {
                "name_offset": hex_int(name_offset),
                "descriptor_offset": hex_int(descriptor_offset),
                "encoding": "little-endian bytes (least-significant limb first)",
                "key_sha256": sha256(b"".join(raw_values)),
                "descriptors": descriptors,
                "invariants": invariants,
                "values": {"p": p, "q": q, "g": g, "y": y},
            }
        )
    return results


def dsa_verify(p: int, q: int, g: int, y: int, z: int, r: int, s: int) -> bool:
    if not (0 < r < q and 0 < s < q):
        return False
    try:
        inverse = pow(s, -1, q)
    except ValueError:
        return False
    u1 = (z * inverse) % q
    u2 = (r * inverse) % q
    return ((pow(g, u1, p) * pow(y, u2, p)) % p) % q == r


def test_trailer_as_dsa(
    trailer: list[bytes], key: dict[str, Any]
) -> list[dict[str, Any]]:
    """Try every component role and common byte/word ordering.

    This deliberately does not assert that a trailer component is a digest.
    It only answers whether such an interpretation verifies with this key.
    """
    if len(trailer) != 3:
        return []
    p, q, first, second = (key["values"][name] for name in ("p", "q", "g", "y"))
    decoders = integer_decoders()
    hits = []
    for key_order, g, y in (
        ("g,y", first, second),
        ("y,g", second, first),
    ):
        for z_index, r_index, s_index in itertools.permutations(range(3)):
            for z_encoding, r_encoding, s_encoding in itertools.product(
                decoders, repeat=3
            ):
                z = decoders[z_encoding](trailer[z_index])
                r = decoders[r_encoding](trailer[r_index])
                s = decoders[s_encoding](trailer[s_index])
                if dsa_verify(p, q, g, y, z, r, s):
                    hits.append(
                        {
                            "key_order": key_order,
                            "z_component": z_index,
                            "r_component": r_index,
                            "s_component": s_index,
                            "z_encoding": z_encoding,
                            "r_encoding": r_encoding,
                            "s_encoding": s_encoding,
                        }
                    )
    return hits


def transformed_hashes(value: bytes) -> dict[str, bytes]:
    words = [value[index : index + 4] for index in range(0, len(value), 4)]
    return {
        "raw": value,
        "bytes-reversed": value[::-1],
        "bytes-reversed-in-words": b"".join(word[::-1] for word in words),
        "word-order-reversed": b"".join(reversed(words)),
    }


def reverse_bytes_in_words(value: bytes) -> bytes:
    if len(value) % 4:
        raise CruError("word-byte reversal requires a four-byte-aligned range")
    return b"".join(
        value[index : index + 4][::-1] for index in range(0, len(value), 4)
    )


def verify_cms_parser_signature(
    data: bytes, trailer: list[bytes], key: dict[str, Any]
) -> dict[str, Any] | None:
    """Reproduce the Crusoe 4.3 signed-capsule verifier.

    Native SHA-1 consumes little-endian loaded words, while its compression
    function uses the usual SHA-1 numeric word order. The equivalent portable
    operation is to reverse the bytes in every input dword before hashlib.
    The five resulting SHA-1 words then become least-significant bignum limbs.
    """
    if len(trailer) != 3 or len(data) < 48:
        return None
    authenticated = data[8:-40]
    if len(authenticated) % 4:
        return None
    digest = sha1(reverse_bytes_in_words(authenticated))
    decode = integer_decoders()
    z = decode["big-words-low-first"](digest)
    r = int.from_bytes(trailer[1], "little")
    s = int.from_bytes(trailer[2], "little")
    p, q, g, y = (key["values"][name] for name in ("p", "q", "g", "y"))
    return {
        "authenticated_start": "0x8",
        "authenticated_end_exclusive": hex_int(len(data) - 40),
        "authenticated_bytes": len(authenticated),
        "input_word_order": "reverse bytes within each 32-bit word",
        "sha1": digest.hex(),
        "sha1_integer_order": "32-bit SHA-1 words as low limbs first",
        "opaque_signed_tail_component": 0,
        "r_component": 1,
        "s_component": 2,
        "signature_integer_order": "little-endian bytes",
        "verified": dsa_verify(p, q, g, y, z, r, s),
    }


def simple_sha1_ranges(
    data: bytes,
    header: bytes,
    gzip_member: bytes,
    payload: bytes,
    tail_offset: int,
) -> dict[str, bytes]:
    authenticated_range = data[8:tail_offset]
    # The two variable-length signature bignums are the final 40 bytes in the
    # observed DSA-1024 capsules. The preceding 20-byte tail component is part
    # of the authenticated input, not the digest supplied to dsa_verify.
    parser_authenticated_range = data[8 : len(data) - 40]
    candidates = {
        "header": header,
        "gzip-member": gzip_member,
        "payload": payload,
        "header+gzip-member": header + gzip_member,
        "capsule-before-aligned-tail": data[:tail_offset],
        # Keep the aligned-tail boundary as a nearby negative control for the
        # recovered parser range below.
        "capsule[8:aligned-tail]": authenticated_range,
        "capsule[8:aligned-tail]-word-byte-reversed": reverse_bytes_in_words(
            authenticated_range
        ),
        "capsule[8:final-two-tail-components]": parser_authenticated_range,
        "capsule[8:final-two-tail-components]-word-byte-reversed": (
            reverse_bytes_in_words(parser_authenticated_range)
        ),
    }
    prefix_length = u32(header, 0x2C)
    if 0 < prefix_length <= len(payload):
        candidates[f"payload[0:{prefix_length:#x}]"] = payload[:prefix_length]
    if len(gzip_member) >= 18 and gzip_member[3] == 0:
        candidates["raw-deflate-body"] = gzip_member[10:-8]
    return candidates


def match_simple_sha1_ranges(
    candidates: dict[str, bytes], trailer: list[bytes]
) -> list[dict[str, Any]]:

    matches = []
    for range_name, candidate in candidates.items():
        digest = sha1(candidate)
        for transform_name, transformed in transformed_hashes(digest).items():
            for component, value in enumerate(trailer):
                if transformed == value:
                    matches.append(
                        {
                            "component": component,
                            "range": range_name,
                            "transform": transform_name,
                            "sha1": digest.hex(),
                        }
                    )
    return matches


def test_computed_sha1_as_dsa(
    candidates: dict[str, bytes], trailer: list[bytes], key: dict[str, Any]
) -> list[dict[str, Any]]:
    """Try computed SHA-1 digests with every ordered trailer r/s pair.

    The unused third component may be metadata, a second digest, or material for
    a different verification stage. This test does not assign it a meaning.
    """
    if len(trailer) != 3:
        return []
    p, q, first, second = (key["values"][name] for name in ("p", "q", "g", "y"))
    decoders = integer_decoders()
    hits = []
    for key_order, g, y in (
        ("g,y", first, second),
        ("y,g", second, first),
    ):
        for range_name, candidate in candidates.items():
            digest = sha1(candidate)
            for r_index, s_index in itertools.permutations(range(3), 2):
                for z_encoding, r_encoding, s_encoding in itertools.product(
                    decoders, repeat=3
                ):
                    z = decoders[z_encoding](digest)
                    r = decoders[r_encoding](trailer[r_index])
                    s = decoders[s_encoding](trailer[s_index])
                    if dsa_verify(p, q, g, y, z, r, s):
                        hits.append(
                            {
                                "key_order": key_order,
                                "sha1_range": range_name,
                                "sha1": digest.hex(),
                                "unused_component": 3 - r_index - s_index,
                                "r_component": r_index,
                                "s_component": s_index,
                                "z_encoding": z_encoding,
                                "r_encoding": r_encoding,
                                "s_encoding": s_encoding,
                            }
                        )
    return hits


def inspect_cru(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < HEADER_BYTES:
        raise CruError(f"{path}: shorter than the 0xc0-byte header")
    header = data[:HEADER_BYTES]
    header_words = {f"0x{offset:02x}": u32(header, offset) for offset in range(0, 0x80, 4)}
    gzip_offset = u32(header, 0x08)
    declared_total = u32(header, 0x0C)
    load_base = u32(header, 0x24)
    declared_payload = u32(header, 0x28)
    signed_marker = u32(header, 0x30)
    gzip_size = u32(header, 0x40)
    gzip_end = gzip_offset + gzip_size
    if gzip_offset < HEADER_BYTES or gzip_end > len(data):
        raise CruError(f"{path}: declared gzip range is outside the file")
    gzip_member = data[gzip_offset:gzip_end]
    if not gzip_member.startswith(b"\x1f\x8b"):
        raise CruError(f"{path}: declared payload does not begin with gzip magic")
    payload = decompress_one_gzip(gzip_member)

    tail_offset = align_up(gzip_end, 4)
    if tail_offset > len(data):
        raise CruError(f"{path}: truncated alignment padding")
    padding = data[gzip_end:tail_offset]
    tail = data[tail_offset:]
    trailer = [tail[index : index + 20] for index in range(0, 60, 20)] if len(tail) == 60 else []
    version_offset = 0x80 if signed_marker in SIGNED_HEADER_MARKERS else 0x30
    version = header[version_offset:].split(b"\x00", 1)[0].decode("ascii", "replace")

    warnings = []
    if u32(header, 0) != 0x795B6151:
        warnings.append("unrecognized header magic")
    if gzip_offset != HEADER_BYTES:
        warnings.append("gzip offset is not 0xc0")
    if declared_total != len(data):
        warnings.append("declared total size does not match file size")
    if declared_payload != len(payload):
        warnings.append("declared payload size does not match decompressed size")
    if any(padding):
        warnings.append("gzip alignment padding is not all zero")
    if signed_marker in SIGNED_HEADER_MARKERS and len(tail) != 60:
        warnings.append("signed header marker is not followed by a 60-byte aligned tail")

    dsa_keys = find_embedded_dsa(payload, load_base)
    parser_signature = (
        verify_cms_parser_signature(data, trailer, dsa_keys[0])
        if trailer and dsa_keys
        else None
    )
    dsa_hits = test_trailer_as_dsa(trailer, dsa_keys[0]) if trailer and dsa_keys else []
    sha1_ranges = simple_sha1_ranges(
        data, header, gzip_member, payload, tail_offset
    )
    computed_sha1_dsa_hits = (
        test_computed_sha1_as_dsa(sha1_ranges, trailer, dsa_keys[0])
        if trailer and dsa_keys
        else []
    )
    sha1_matches = (
        match_simple_sha1_ranges(sha1_ranges, trailer)
        if trailer
        else []
    )
    timestamp = u32(header, 0x70)
    timestamp_utc = dt.datetime.fromtimestamp(timestamp, dt.UTC).isoformat()

    for key in dsa_keys:
        # JSON cannot represent these as fixed-width hexadecimal without help.
        key["values_hex"] = {
            name: hex(value)[2:] for name, value in key.pop("values").items()
        }

    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": sha256(data),
        "header_bytes": gzip_offset,
        "header_words_0x00_through_0x7c": header_words,
        "signed_header_marker": signed_marker in SIGNED_HEADER_MARKERS,
        "signed_header_marker_value": hex_int(signed_marker),
        "version": version,
        "header_timestamp_utc": timestamp_utc,
        "load_base": hex_int(load_base),
        "gzip_offset": hex_int(gzip_offset),
        "gzip_bytes": len(gzip_member),
        "gzip_sha256": sha256(gzip_member),
        "gzip_alignment_padding": padding.hex(),
        "payload_bytes": len(payload),
        "payload_sha256": sha256(payload),
        "tail_offset": hex_int(tail_offset),
        "tail_bytes": len(tail),
        "trailer_components": [value.hex() for value in trailer],
        "simple_sha1_matches": sha1_matches,
        "embedded_dsa": dsa_keys,
        "embedded_dsa_trailer_verification_hits": dsa_hits,
        "embedded_dsa_computed_sha1_verification_hits": computed_sha1_dsa_hits,
        "cms_parser_signature": parser_signature,
        "warnings": warnings,
    }


def corpus_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    components: dict[str, list[dict[str, Any]]] = {}
    keys: dict[str, list[str]] = {}
    for result in results:
        for index, value in enumerate(result["trailer_components"]):
            components.setdefault(value, []).append(
                {"path": result["path"], "component": index}
            )
        for key in result["embedded_dsa"]:
            keys.setdefault(key["key_sha256"], []).append(result["path"])
    return {
        "repeated_trailer_components": {
            value: locations
            for value, locations in components.items()
            if len(locations) > 1
        },
        "embedded_dsa_key_groups": keys,
    }


def print_human(result: dict[str, Any]) -> None:
    print(result["path"])
    print(f"  bytes: {result['bytes']}")
    print(f"  sha256: {result['sha256']}")
    print(f"  version: {result['version']}")
    print(
        "  header: "
        f"signed-marker={str(result['signed_header_marker']).lower()} "
        f"load-base={result['load_base']} timestamp={result['header_timestamp_utc']}"
    )
    print(
        "  gzip: "
        f"offset={result['gzip_offset']} bytes={result['gzip_bytes']} "
        f"padding={result['gzip_alignment_padding'] or 'none'}"
    )
    print(
        f"  payload: bytes={result['payload_bytes']} sha256={result['payload_sha256']}"
    )
    print(
        f"  aligned tail: offset={result['tail_offset']} bytes={result['tail_bytes']}"
    )
    for index, component in enumerate(result["trailer_components"]):
        print(f"    [{index}] {component}")
    for key in result["embedded_dsa"]:
        invariants = key["invariants"]
        print(
            "  embedded DSA: "
            f"name={key['name_offset']} descriptors={key['descriptor_offset']} "
            f"p={invariants['p_bits']} bits q={invariants['q_bits']} bits "
            f"key-sha256={key['key_sha256']}"
        )
        print(
            "    invariants: "
            + ", ".join(
                f"{name}={str(value).lower()}"
                for name, value in invariants.items()
                if not name.endswith("_bits")
            )
        )
    print(f"  simple SHA-1 trailer matches: {len(result['simple_sha1_matches'])}")
    print(
        "  embedded-key DSA trailer interpretations that verify: "
        f"{len(result['embedded_dsa_trailer_verification_hits'])}"
    )
    print(
        "  embedded-key DSA computed-SHA-1 interpretations that verify: "
        f"{len(result['embedded_dsa_computed_sha1_verification_hits'])}"
    )
    if result["cms_parser_signature"]:
        signature = result["cms_parser_signature"]
        print(
            "  recovered CMS-parser signature: "
            f"verified={str(signature['verified']).lower()} "
            f"range={signature['authenticated_start']}.."
            f"{signature['authenticated_end_exclusive']}"
        )
    for warning in result["warnings"]:
        print(f"  warning: {warning}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capsule", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args()
    try:
        results = [inspect_cru(path) for path in args.capsule]
    except (CruError, OSError, struct.error, zlib.error) as error:
        print(error, file=sys.stderr)
        return 1
    summary = corpus_summary(results)
    if args.json:
        print(json.dumps({"capsules": results, "corpus": summary}, indent=2))
    else:
        for index, result in enumerate(results):
            if index:
                print()
            print_human(result)
        if len(results) > 1:
            print()
            print("corpus")
            print(
                "  repeated trailer components: "
                f"{len(summary['repeated_trailer_components'])}"
            )
            for fingerprint, paths in summary["embedded_dsa_key_groups"].items():
                print(f"  embedded DSA key {fingerprint}: {len(paths)} capsule(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
