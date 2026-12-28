"""Systematic binary BCH(63,36,11), MSB first, primitive x^6 + x + 1.

Bit 0 of the public array represents x^62. Polynomial helpers below use
ordinary integer bit positions, so bit 0 of an integer represents x^0.
"""
from dataclasses import dataclass
import re
import secrets

import numpy as np

N, K, T = 63, 36, 5
PRIMITIVE = 0b1000011


def _field():
    exp, log = [], [-1] * 64
    v = 1
    for i in range(N):
        exp.append(v)
        log[v] = i
        v <<= 1
        if v & 64:
            v ^= PRIMITIVE
    assert v == 1 and len(set(exp)) == N
    return exp * 2, log


_EXP, _LOG = _field()


def _mul(a, b):
    return _EXP[_LOG[a] + _LOG[b]] if a and b else 0


def _generator():
    roots = {(r << j) % N for r in range(1, 2*T+1) for j in range(6)}
    coefs = [1]
    for r in sorted(roots):
        nxt = [0] * (len(coefs)+1)
        for i, c in enumerate(coefs):
            nxt[i] ^= _mul(c, _EXP[r])
            nxt[i+1] ^= c
        coefs = nxt
    assert len(coefs) == N-K+1 and set(coefs) == {0, 1}
    return sum(c << i for i, c in enumerate(coefs))


GENERATOR = _generator()


def _remainder(word):
    while word.bit_length() > N-K:
        word ^= GENERATOR << (word.bit_length() - (N-K+1))
    return word


def new_id():
    """业务编号。调用方必须以数据库唯一约束处理碰撞。"""
    return f"{secrets.randbits(K):09X}"


def _code(id_hex):
    if not isinstance(id_hex, str) or not re.fullmatch(r"[0-9a-fA-F]{9}", id_hex):
        raise ValueError("编号必须为 9 位十六进制字符串，含前导零")
    info = int(id_hex, 16) << (N-K)
    return info | _remainder(info)


def encode(id_hex):
    return np.fromiter(map(int, f"{_code(id_hex):063b}"), dtype=np.uint8, count=N)


def as_word(bits):
    a = np.asarray(bits)
    if a.shape != (N,) or not np.all((a == 0) | (a == 1)):
        raise ValueError("需要 63 个二进制位")
    return int.from_bytes(np.packbits(a).tobytes(), "big") >> 1


def _syndromes(word):
    positions = [i for i in range(N) if (word >> i) & 1]
    result = []
    for r in range(1, 2*T+1):
        s = 0
        for p in positions:
            s ^= _EXP[(p*r) % N]
        result.append(s)
    return result


def _locator(s):
    # Berlekamp–Massey, coefficients in ascending power order.
    c = [1] + [0] * (2*T)
    prev = c.copy()
    degree, gap, last = 0, 1, 1
    for n, value in enumerate(s):
        d = value
        for j in range(1, degree+1):
            d ^= _mul(c[j], s[n-j])
        if not d:
            gap += 1
            continue
        before = c.copy()
        factor = _EXP[(_LOG[d] - _LOG[last]) % N]
        for j in range(gap, len(c)):
            c[j] ^= _mul(factor, prev[j-gap])
        if 2*degree <= n:
            degree, prev, last, gap = n+1-degree, before, d, 1
        else:
            gap += 1
    return c[:degree+1]


@dataclass(frozen=True)
class Decoded:
    identifier: str
    corrected: int


def decode(bits) -> Decoded | None:
    """有界距离译码。超过 5 个错误可能误纠，仍须查询登记库。"""
    word = fixed = as_word(bits)
    if _remainder(word):
        locator = _locator(_syndromes(word))
        degree = len(locator)-1
        if not 1 <= degree <= T:
            return None
        for pos in range(N):
            x, val = _EXP[(-pos) % N], 0
            for coeff in reversed(locator):
                val = _mul(val, x) ^ coeff
            if not val:
                fixed ^= 1 << pos
        if (fixed ^ word).bit_count() != degree or _remainder(fixed):
            return None
    identifier = f"{fixed >> (N-K):09X}"
    distance = (_code(identifier) ^ word).bit_count()
    return Decoded(identifier, distance) if distance <= T else None
