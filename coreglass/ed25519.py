"""Ed25519 sign and verify (RFC 8032), stdlib only.

Twisted Edwards arithmetic over 2**255 - 19. No external package and no
copied implementation. Signing uses a 32-byte seed; verification rejects
S >= L and points that are not on the curve.
"""

from __future__ import annotations

import hashlib

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, -1, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)  # sqrt(-1)


def _sha512(*parts: bytes) -> bytes:
    digest = hashlib.sha512()
    for part in parts:
        digest.update(part)
    return digest.digest()


def _inv(n: int) -> int:
    return pow(n, _P - 2, _P)


def _recover_x(y: int, sign: int) -> int:
    y2 = y * y % _P
    xx = (y2 - 1) * _inv(_D * y2 + 1) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = x * _I % _P
    if (x * x - xx) % _P != 0:
        raise ValueError("point is not on the Ed25519 curve")
    # RFC 8032 section 5.1.3: x == 0 with the sign bit set is non-canonical.
    if x == 0 and sign == 1:
        raise ValueError("non-canonical Ed25519 encoding")
    if (x & 1) != sign:
        x = _P - x
    return x


def _encode_point(x: int, y: int) -> bytes:
    bits = y | ((x & 1) << 255)
    return bits.to_bytes(32, "little")


def _decode_point(blob: bytes) -> tuple[int, int]:
    if len(blob) != 32:
        raise ValueError("Ed25519 point must be 32 bytes")
    bits = int.from_bytes(blob, "little")
    sign = bits >> 255
    y = bits & ((1 << 255) - 1)
    if y >= _P:
        raise ValueError("Ed25519 y is out of range")
    return _recover_x(y, sign), y


def _add(p1: tuple[int, int] | None, p2: tuple[int, int] | None) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    prod = _D * x1 * x2 * y1 * y2
    x3 = (x1 * y2 + y1 * x2) * _inv(1 + prod) % _P
    y3 = (y1 * y2 + x1 * x2) * _inv(1 - prod) % _P
    return x3, y3


def _scalarmult(point: tuple[int, int], scalar: int) -> tuple[int, int] | None:
    result: tuple[int, int] | None = None
    addend: tuple[int, int] | None = point
    while scalar:
        if scalar & 1:
            result = _add(result, addend)
        addend = _add(addend, addend)
        scalar >>= 1
    return result


_BY = 4 * _inv(5) % _P
_BX = _recover_x(_BY, 0)
_B = (_BX, _BY)


def _clamp(h0: bytes) -> int:
    a = bytearray(h0)
    a[0] &= 248
    a[31] &= 63
    a[31] |= 64
    return int.from_bytes(a, "little")


def public_key(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    a = _clamp(_sha512(seed)[:32])
    point = _scalarmult(_B, a)
    if point is None:
        raise ValueError("Ed25519 public key is the identity")
    return _encode_point(*point)


def sign(seed: bytes, message: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    digest = _sha512(seed)
    a = _clamp(digest[:32])
    prefix = digest[32:]
    a_point = _scalarmult(_B, a)
    if a_point is None:
        raise ValueError("Ed25519 public key is the identity")
    a_bytes = _encode_point(*a_point)
    r = int.from_bytes(_sha512(prefix, message), "little") % _L
    r_point = _scalarmult(_B, r)
    if r_point is None:
        raise ValueError("Ed25519 nonce point is the identity")
    r_bytes = _encode_point(*r_point)
    k = int.from_bytes(_sha512(r_bytes, a_bytes, message), "little") % _L
    s = (r + k * a) % _L
    return r_bytes + s.to_bytes(32, "little")


def verify(public: bytes, message: bytes, signature: bytes) -> bool:
    if len(signature) != 64 or len(public) != 32:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    try:
        a_point = _decode_point(public)
        r_point = _decode_point(signature[:32])
    except ValueError:
        return False
    k = int.from_bytes(_sha512(signature[:32], public, message), "little") % _L
    left = _scalarmult(_B, s)
    right = _add(r_point, _scalarmult(a_point, k))
    return left == right
