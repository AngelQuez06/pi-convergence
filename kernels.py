"""Core numerical kernels for Pi convergence experiments."""

import math
import sys

import numpy as np
from mpmath import mp
from numba import njit

# Allow converting large arbitrary-precision mantissas to decimal/binary strings.
sys.set_int_max_str_digits(10_000_000)

_UINT64_MAX = np.float64(18446744073709551615.0)


@njit
def xorshift_montecarlo(seed: int, points: int, sample_step: int = 1000):
    """Approximate Pi via Xorshift64 PRNG and Gaussian integral Monte Carlo.

    Uses the substitution t = (1 / x) - 1 to map [0, inf) onto (0, 1] and
    integrate exp(-t^2) dt = sqrt(pi) / 2, so pi ~= 4 * (mean ** 2).

    Returns:
        Tuple of (pi_estimate, sample_x, sample_y).
    """
    state = np.uint64(seed)
    if state == np.uint64(0):
        state = np.uint64(1)

    total = 0.0
    max_samples = points // sample_step if sample_step > 0 else 0
    sample_x = np.zeros(max_samples, dtype=np.float64)
    sample_y = np.zeros(max_samples, dtype=np.float64)
    sample_idx = 0

    for i in range(1, points + 1):
        state ^= state << np.uint64(13)
        state ^= state >> np.uint64(7)
        state ^= state << np.uint64(17)

        x = np.float64(state) / _UINT64_MAX
        if x != 0.0:
            inv_minus_one = (1.0 / x) - 1.0
            total += math.exp(-(inv_minus_one * inv_minus_one)) / (x * x)

        if sample_step > 0 and i % sample_step == 0 and sample_idx < max_samples:
            sample_x[sample_idx] = i
            sample_y[sample_idx] = x
            sample_idx += 1

    pi_estimate = 4.0 * ((total / points) ** 2) if points > 0 else 0.0
    return pi_estimate, sample_x, sample_y


def gauss_legendre(iterations: int, digits: int):
    """Compute Pi with quadratic convergence using Gauss-Legendre and mpmath."""
    mp.dps = digits
    a = mp.mpf(1)
    b = mp.mpf(1) / mp.sqrt(2)
    t = mp.mpf(1) / 4
    p = mp.mpf(1)

    for _ in range(iterations):
        a_next = (a + b) / 2
        b_next = mp.sqrt(a * b)
        t -= p * (a - a_next) ** 2
        p *= 2
        a = a_next
        b = b_next

    return (a + b) ** 2 / (4 * t)


def extract_mpf_details(value, digits: int) -> dict:
    """Extract decimal string, binary mantissa, precision bits, and error vs mp.pi."""
    mp.dps = digits
    _, mantissa, exponent, precision_bits = value._mpf_
    binary_str = bin(abs(mantissa))
    decimal_str = mp.nstr(value, digits)
    abs_error = abs(mp.pi - value)

    return {
        "decimal_str": decimal_str,
        "binary_str": binary_str,
        "active_bits": len(binary_str) - 2,
        "precision_bits": precision_bits,
        "exponent": exponent,
        "memory_bytes": sys.getsizeof(value),
        "abs_error_str": mp.nstr(abs_error, 20),
    }


def format_magnitude(number: int) -> str:
    """Format large counts into readable Spanish Million/Thousand labels."""
    if number >= 1_000_000:
        value = number / 1_000_000
        text = f"{value:.1f}".rstrip("0").rstrip(".")
        if text == "1":
            unit = "Millón"
        else:
            unit = "Millones"

        return f"{text} {unit}"
    
    if number >= 1_000:
        value = number / 1_000
        text = f"{value:.1f}".rstrip("0").rstrip(".")
        return f"{text} Mil"
    return str(number)
