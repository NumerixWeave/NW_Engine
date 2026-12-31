"""Exact references and error measures for the per-bin operations of ti.nw.grid.

Complex numbers are pairs of fractions. Sines and cosines are accurate to about 60 digits
and pi to 86. Norms use a floating-point square root. All other reference arithmetic is exact.
"""

from fractions import Fraction
import functools
import math

import numpy as np

SCHEMES = ("fourier", "central", "forward", "rotated")
CONVENTIONS = [(s, n) for s in SCHEMES for n in ("component", "plane", "native")
               if n != "native" or s in ("forward", "rotated")]
# Largest |d - exact| / (eps |exact|) the documentation of derivative_symbol allows.
SYMBOL_BOUND = {"fourier": 4, "central": 4, "forward": 8, "rotated": 20}
PI = Fraction("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803")
_ONE = 10**60


@functools.lru_cache(maxsize=None)
def sin_cos(m, n):
    """Sine and cosine of ``pi m / n``; exact where they are 0, 1 or -1."""
    m %= 2 * n
    if m >= n:
        s, c = sin_cos(m - n, n)
        return -s, -c
    if 2 * m == n:
        return Fraction(1), Fraction(0)
    if 2 * m > n:
        s, c = sin_cos(n - m, n)
        return s, -c
    x = int(PI * m / n * _ONE)
    total, term, j = [0, 0], _ONE, 0
    while term:
        total[j % 2] += term if j % 4 < 2 else -term
        j += 1
        term = term * x // (_ONE * j)
    return Fraction(total[1], _ONE), Fraction(total[0], _ONE)


def product(a, b):
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def conj(a):
    return a[0], -a[1]


def symbol(k, shape, h, scheme, nyquist):
    """The definition of derivative_symbol, one pair per axis."""
    zero = (Fraction(0), Fraction(0))
    w = []
    for b, n in zip(map(int, k), shape):
        if 2 * b == n:
            if nyquist == "plane":
                return [zero] * len(shape)
            b = b if nyquist == "native" else 0
        w.append(b if 2 * b <= n else b - n)
    h = [Fraction(v) for v in h]
    if scheme == "fourier":
        return [(Fraction(0), 2 * PI * v / n / s) for v, n, s in zip(w, shape, h)]
    if scheme == "central":
        return [(Fraction(0), sin_cos(2 * v, n)[0] / s) for v, n, s in zip(w, shape, h)]
    if scheme == "forward":
        return [((sin_cos(2 * v, n)[1] - 1) / s, sin_cos(2 * v, n)[0] / s) for v, n, s in zip(w, shape, h)]
    half = [sin_cos(v, n) for v, n in zip(w, shape)]
    phase = (Fraction(1), Fraction(0))
    for s, c in half:
        phase = product(phase, (c, s))
    out = []
    for a, step in enumerate(h):
        amplitude = 2 * half[a][0] / step
        for b, (_, c) in enumerate(half):
            if b != a:
                amplitude *= c
        out.append(product((Fraction(0), amplitude), phase))
    return out


def pairs(re, im):
    """The numbers of two arrays, exactly, as a flat list of pairs."""
    return [(Fraction(float(a)), Fraction(float(b))) for a, b in zip(np.ravel(re), np.ravel(im))]


def norm(values):
    total = sum(a * a + b * b for a, b in values)
    # Scaled, so that neither tiny nor huge values leave the range of a float.
    if total == 0:
        return Fraction(0)
    shift = (total.numerator.bit_length() - total.denominator.bit_length()) // 2
    return Fraction(math.sqrt(total / Fraction(4) ** shift)) * Fraction(2) ** shift


def error(re, im, exact, scale, eps):
    """``|(re, im) - exact| / (eps scale)`` in the Frobenius norm."""
    difference = [(a - c, b - d) for (a, b), (c, d) in zip(pairs(re, im), exact)]
    return float(norm(difference) / (Fraction(float(eps)) * Fraction(scale)))


def bins(shape, count, rng):
    """All bins of a small grid; else those around every Nyquist plane and the zero mode, and random ones."""
    if math.prod(shape) <= 400:
        return np.array(list(np.ndindex(*shape)), np.int32)
    near = {tuple((c + o) % n for c, o, n in zip(centre, offset, shape))
            for centre in np.ndindex(*(2,) * len(shape))
            for offset in np.ndindex(*(3,) * len(shape))
            for centre in [[n // 2 if c else 0 for c, n in zip(centre, shape)]]
            for offset in [[v - 1 for v in offset]]}
    drawn = {tuple(int(rng.integers(n)) for n in shape) for _ in range(count)}
    return np.array(sorted(near | drawn), np.int32)
