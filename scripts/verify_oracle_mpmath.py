#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Metrological oracle for AureliaDSP: the real Rust code against mpmath at >= 169 bits.

Runs `cargo run --release -p aurelia-host --example oracle_dump`, which processes fixed signals
through the real code and prints what it computed, and checks each number against a reference
evaluated with `mpmath` at `mp.dps = 55` (186-bit significand) over the very same quantized
inputs (the LCG noise is regenerated bit for bit; other inputs are printed by the dump):

1. ITU-R BS.1770-5 K-weighting: momentary loudness of stereo noise at 44.1, 48, 96 and 192 kHz
   and of tones at 48 kHz, against the analog-prototype design and, at 48 kHz, against the
   coefficients tabulated by the standard; the 997 Hz calibration (-3.01 LKFS).
2. `FilterFamily::Matched` bells and shelves: the impulse response the bank produces and the
   magnitude it reports, against the Vicanek (2016) design in mpmath; the design against the
   analog prototype up to 20 kHz.
3. `CompressorBand` static curve with its soft knee (Giannoulis, Massberg & Reiss 2012).
4. `design_eq_linear_phase_fir` and `design_eq_minimum_phase_fir`: magnitude of the taps against
   the Audio EQ Cookbook curve, exact symmetry of the linear-phase taps, and Schur-Cohn
   certification that every zero of the minimum-phase taps lies inside the unit circle.
5. The 4x true-peak detector of the limiter (BS.1770-5 Annex 2 bank).
6. The minimum phase of `design_eq_minimum_phase_fir` by Kolmogorov's relation evaluated without
   any FFT: the cosine series of the log magnitude by composite Simpson 1/3 quadrature, its sine
   series as the phase. Against the phase of the taps themselves (they are minimum phase, so the
   two agree to the quadrature error) and against the Audio EQ Cookbook curve (the design error).
7. `resample_ir` at 44.1 -> 48 kHz and 96 -> 48 kHz: its kernel against the same formula in
   mpmath, the gain from DC through the passband, and images and aliases of Kaiser-windowed tones.
8. `Compressor3` multiband time-frequency bank: LR4 (24 dB/oct) + AP2 phase-aligned unity sum
   (< 1e-4 dB across 20 Hz..20 kHz) and 24 dB/oct stopband slope, Tight WOLA & Dual-Res unity
   reconstruction (> 120 dB SNR in f32), and fast 0.5 ms attack recurrence with time_constant = 0 ms.

Usage:
  python3 scripts/verify_oracle_mpmath.py                    # build, run, verify
  python3 scripts/verify_oracle_mpmath.py --from-json dump.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mpmath as mp

mp.mp.dps = 55  # 186-bit significand: strictly more than the 169 bits asked for.

ROOT = Path(__file__).resolve().parent.parent
MPF = mp.mpf

# Tolerances, each with what sets it.
TOL_LU = MPF("1e-4")  # momentary loudness is returned as f32 (ulp 1e-6 LU near -10 LUFS)
TOL_CALIBRATION_LU = MPF("0.1")  # BS.1770-5 / EBU Tech 3341 tolerance
TOL_TABLE_COEFF = MPF("1e-8")  # the standard prints 14 decimals of a 48 kHz design
TOL_IR_REL = MPF("1e-6")  # f32 output of an f64 biquad
TOL_MAG_DB = MPF("1e-6")  # f64 evaluation of f64 coefficients
TOL_ANALOG_DB = {"Peak": MPF("0.9"), "LowShelf": MPF("0.75"), "HighShelf": MPF("0.75")}  # README limits
TOL_CURVE_DB = MPF("2e-5")  # f32 arithmetic on levels down to -100 dB
TOL_FIR_TAPS_REL = MPF("1e-6")  # f32 taps of an f64 design
# The Kaiser window (80 dB, beta 7.86) over 511 taps smooths the curve over about 0.5 kHz: the
# +5.9 dB bell at 1 kHz reads 0.16 dB low. A property of the method, bounded here.
TOL_FIR_LINEAR_DB = MPF("0.25")
TOL_FIR_MINIMUM_DB = MPF("0.05")  # 512 taps, from 300 Hz
TOL_TRUE_PEAK_DB = MPF("1e-4")  # f32 accumulation of 12 taps
# The cepstrum of the 512 minimum-phase taps falls below 1e-15 past n = 600 (zeros within radius
# 0.95): 600 harmonics, and S = 1536 so that Simpson's coarse half aliases only c_{S - n}, n >= 936.
KOLMOGOROV_S = 1536  # Simpson subintervals on [0, pi]
KOLMOGOROV_HARMONICS = 600
TOL_KOLMOGOROV_SELF_RAD = MPF("1e-8")  # quadrature and truncation of the series
TOL_KOLMOGOROV_DESIGN_RAD = MPF("1e-6")  # f32 taps; the 512-tap cut and taper add about 4e-8
TOL_RESAMPLE_KERNEL_REL = MPF("1e-6")  # f32 output of an f64 kernel
TOL_RESAMPLE_PASS_DB = MPF("0.02")  # the specification of the resampler
TOL_LR4_SUM_DB = MPF("1e-4")  # LR4 + AP2 unity sum flatness across 20 Hz..20 kHz
TOL_LR4_RESP_REL = MPF("1e-10")  # f64 biquad condition floor at 150 Hz / 192 kHz (~1e-11) vs 186-bit mpmath
TOL_WOLA_RECON_ERR_DB = MPF("-120.0")  # noise-to-signal ratio <= -120 dB (SNR >= 120 dB)
TOL_FAST_ATTACK_DB = MPF("1e-3")  # f32 gain computer + smooth branching vs 186-bit recurrence
TOL_RESAMPLE_STOP_DB = MPF("-120")

BS1770_TABLE_48K = [
    [MPF("1.53512485958697"), MPF("-2.69169618940638"), MPF("1.19839281085285"),
     MPF("-1.69065929318241"), MPF("0.73248077421585")],
    [MPF(1), MPF(-2), MPF(1), MPF("-1.99004745483398"), MPF("0.99007225036621")],
]

BS1770_4X = [
    [0.0017089843750, 0.0109863281250, -0.0196533203125, 0.0332031250000, -0.0594482421875, 0.1373291015625,
     0.9721679687500, -0.1022949218750, 0.0476074218750, -0.0266113281250, 0.0148925781250, -0.0083007812500],
    [-0.0291748046875, 0.0292968750000, -0.0517578125000, 0.0891113281250, -0.1665039062500, 0.4650878906250,
     0.7797851562500, -0.2003173828125, 0.1015625000000, -0.0582275390625, 0.0330810546875, -0.0189208984375],
    [-0.0189208984375, 0.0330810546875, -0.0582275390625, 0.1015625000000, -0.2003173828125, 0.7797851562500,
     0.4650878906250, -0.1665039062500, 0.0891113281250, -0.0517578125000, 0.0292968750000, -0.0291748046875],
    [-0.0083007812500, 0.0148925781250, -0.0266113281250, 0.0476074218750, -0.1022949218750, 0.9721679687500,
     0.1373291015625, -0.0594482421875, 0.0332031250000, -0.0196533203125, 0.0109863281250, 0.0017089843750],
]


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, error, tolerance, unit: str) -> None:
        ok = error <= tolerance
        self.failures += 0 if ok else 1
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {mp.nstr(error, 3)} {unit} (tolerance {mp.nstr(tolerance, 3)})")


def db(x):
    return 20 * mp.log10(abs(x))


def lcg_noise(seed: int, count: int, amp) -> list:
    """The dump's noise, bit for bit: a 24-bit integer over 2^24, minus a half, times `amp`."""
    out = []
    for _ in range(count):
        seed = (seed * 1664525 + 1013904223) % (1 << 32)
        out.append((MPF(seed >> 8) / (1 << 24) - MPF("0.5")) * amp)
    return out


def biquad_cascade(stages, x: list) -> list:
    """Exact transposed direct form II, the structure the meter uses (any structure gives the
    same exact output)."""
    for b0, b1, b2, a1, a2 in stages:
        s0 = s1 = MPF(0)
        y = []
        for v in x:
            out = b0 * v + s0
            s0 = b1 * v - a1 * out + s1
            s1 = b2 * v - a2 * out
            y.append(out)
        x = y
    return x


# ------------------------------------------------------------------------- 1. K-weighting


def k_weighting(fs) -> list:
    """Bilinear design from the analog parameters of libebur128 (the ones the core uses)."""
    fs = MPF(fs)
    k = mp.tan(mp.pi * MPF("1681.974450955533") / fs)
    q = MPF("0.7071752369554196")
    vh = mp.power(10, MPF("3.999843853973347") / 20)
    vb = mp.power(vh, MPF("0.4996667741545416"))
    a0 = 1 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
             2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    k = mp.tan(mp.pi * MPF("38.13547087602444") / fs)
    q = MPF("0.5003270373238773")
    a0 = 1 + k / q + k * k
    return [shelf, [MPF(1), MPF(-2), MPF(1), 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]]


def momentary_lufs(fs: float, stages, left: list, right: list | None):
    """Mean square over the four 100 ms steps, both channels summed, as the meter takes it."""
    step = round(fs * 0.1)
    assert len(left) == 4 * step
    energy = sum(v * v for v in biquad_cascade(stages, left))
    if right is not None:
        energy += sum(v * v for v in biquad_cascade(stages, right))
    return MPF("-0.691") + 10 * mp.log10(energy / (4 * step))


def verify_k_weighting(dump: dict, report: Report) -> None:
    print("1. ITU-R BS.1770-5 K-weighting (momentary loudness, LU)")
    design48 = k_weighting(48000)
    worst = max(abs(a - b) for d, t in zip(design48, BS1770_TABLE_48K) for a, b in zip(d, t))
    report.check("48 kHz design reproduces the table of BS.1770-5", worst, TOL_TABLE_COEFF, "")
    amp = MPF(dump["noise_amp"])
    for case in dump["k_weighting"]:
        fs, rust = case["fs"], MPF(case["momentary_lufs"])
        if case["kind"] == "calibration":
            report.check("997 Hz 0 dBFS on one channel reads -3.01 LKFS", abs(rust + MPF("3.01")),
                         TOL_CALIBRATION_LU, "LU")
            continue
        frames = case["frames"]
        if case["kind"] == "noise":
            noise = lcg_noise(dump["seed"], 2 * frames, amp)
            left, right, name = noise[0::2], noise[1::2], f"stereo noise {fs / 1000:g} kHz"
        else:
            cycle = [MPF(v) for v in case["period"]]
            left = [cycle[n % len(cycle)] for n in range(frames)]
            right, name = None, f"{fs / len(cycle):g} Hz tone at {fs / 1000:g} kHz"
        reference = momentary_lufs(fs, k_weighting(fs), left, right)
        report.check(f"{name}, {mp.nstr(reference, 8)} LUFS", abs(rust - reference), TOL_LU, "LU")
        if fs == 48000:
            table = momentary_lufs(fs, BS1770_TABLE_48K, left, right)
            report.check(f"{name}, against the tabulated coefficients", abs(rust - table), TOL_LU, "LU")


# ------------------------------------------------------------------------- 2. Matched EQ


def matched_design(mode: str, w0, q, gain_db) -> list:
    """M. Vicanek, Matched Second Order Digital Filters (2016), as `dsp/eq/matched.rs` applies it."""
    magnitude = min(abs(gain_db), MPF(60))
    designed = -magnitude if mode == "HighShelf" else magnitude
    a = mp.power(10, designed / 40)
    sa = mp.sqrt(a)

    def quad(w, c2, c1, c0):
        x = w / w0
        return (c0 - c2 * x * x) ** 2 + (c1 * x) ** 2

    if mode == "Peak":
        pole_w, damping = w0, 1 / (2 * a * q)
        analog = lambda w: quad(w, 1, a / q, 1) / quad(w, 1, 1 / (a * q), 1)
    elif mode == "LowShelf":
        pole_w, damping = w0 / sa, 1 / (2 * q)
        analog = lambda w: a * a * quad(w, 1, sa / q, a) / quad(w, a, sa / q, 1)
    else:
        pole_w, damping = w0 * sa, 1 / (2 * q)
        analog = lambda w: a * a * quad(w, a, sa / q, 1) / quad(w, 1, sa / q, a)
    decay = mp.exp(-damping * pole_w)
    if damping <= 1:
        a1 = -2 * decay * mp.cos(mp.sqrt(1 - damping * damping) * pole_w)
    else:
        a1 = -2 * decay * mp.cosh(mp.sqrt(damping * damping - 1) * pole_w)
    a2 = decay * decay
    big_a0, big_a1, big_a2 = (1 + a1 + a2) ** 2, (1 - a1 + a2) ** 2, -4 * a2

    def phi(w):
        s = mp.sin(w / 2)
        return 1 - s * s, s * s

    def denominator(w):
        p0, p1 = phi(w)
        return big_a0 * p0 + big_a1 * p1 + big_a2 * 4 * p0 * p1

    big_b0 = analog(0) * big_a0
    if mode == "Peak":
        p0, p1 = phi(w0)
        power = analog(w0)
        r1 = denominator(w0) * power
        r2 = (big_a1 - big_a0 + 4 * (p0 - p1) * big_a2) * power
        big_b2 = (r1 - r2 * p1 - big_b0) / (4 * p1 * p1)
        big_b1 = r2 + big_b0 + 4 * (p1 - p0) * big_b2
    else:
        wm = min(w0, MPF("0.7") * mp.pi)
        p0, p1 = phi(wm)
        big_b1 = analog(mp.pi) * big_a1
        big_b2 = (analog(wm) * denominator(wm) - big_b0 * p0 - big_b1 * p1) / (4 * p0 * p1)
    root0, root1 = mp.sqrt(max(big_b0, 0)), mp.sqrt(max(big_b1, 0))
    w = (root0 + root1) / 2
    b0 = (w + mp.sqrt(max(w * w + big_b2, 0))) / 2
    b1 = (root0 - root1) / 2
    b2 = -big_b2 / (4 * b0)
    if designed == max(min(gain_db, MPF(60)), MPF(-60)):
        return [b0, b1, b2, a1, a2], analog
    # The cut is the inverse of the boost designed above, and so is its analog curve.
    return [1 / b0, a1 / b0, a2 / b0, b1 / b0, b2 / b0], lambda w: 1 / analog(w)


def response(coeffs, w):
    b0, b1, b2, a1, a2 = coeffs
    z1, z2 = mp.expjpi(-w / mp.pi), mp.expjpi(-2 * w / mp.pi)
    return (b0 + b1 * z1 + b2 * z2) / (1 + a1 * z1 + a2 * z2)


def verify_matched(dump: dict, report: Report) -> None:
    print("2. FilterFamily::Matched bells and shelves")
    for case in dump["matched"]:
        fs, mode = MPF(case["fs"]), case["mode"]
        w0 = 2 * mp.pi * MPF(case["freq_hz"]) / fs
        coeffs, analog = matched_design(mode, w0, MPF(case["q"]), MPF(case["gain_db"]))
        name = f"{mode} {case['freq_hz']:g} Hz Q {case['q']:g} {case['gain_db']:+g} dB at {case['fs'] / 1000:g} kHz"
        impulse = [MPF(1)] + [MPF(0)] * (len(case["ir"]) - 1)
        reference = biquad_cascade([coeffs], impulse)
        peak = max(abs(v) for v in reference)
        error = max(abs(MPF(r) - v) for r, v in zip(case["ir"], reference)) / peak
        report.check(f"{name}: impulse response", error, TOL_IR_REL, "of its peak")
        mag_error = analog_error = MPF(0)
        for f, rust in zip(case["freqs"], case["magnitude"]):
            w = 2 * mp.pi * MPF(f) / fs
            if w >= mp.pi:
                continue
            exact = db(response(coeffs, w))
            mag_error = max(mag_error, abs(db(MPF(rust)) - exact))
            analog_error = max(analog_error, abs(exact - 10 * mp.log10(analog(w))))
        report.check(f"{name}: magnitude the bank reports", mag_error, TOL_MAG_DB, "dB")
        report.check(f"{name}: design against the analog curve", analog_error, TOL_ANALOG_DB[mode], "dB")


# ------------------------------------------------------------------------- 3. Compressor


def static_gain_db(band: dict, level):
    """Giannoulis, Massberg & Reiss (2012), knee 6 dB, upward part faded in from -75 dB."""
    knee, floor = MPF(6), MPF(-75)

    def past(over):
        if over <= -knee / 2:
            return MPF(0)
        if over >= knee / 2:
            return over
        return (over + knee / 2) ** 2 / (2 * knee)

    down = (1 / MPF(band["ratio"]) - 1) * past(level - MPF(band["threshold_db"]))
    fade_in = min(max((level - floor) * MPF("0.1"), MPF(0)), MPF(1))
    up = (1 - 1 / MPF(band["lift_ratio"])) * past(MPF(band["lift_below_db"]) - level) * fade_in
    return down + up


def verify_compressor(dump: dict, report: Report) -> None:
    print("3. Compressor static curve and soft knee (dB)")
    for band in dump["compressor"]:
        error = max(abs(MPF(g) - static_gain_db(band, MPF(l))) for l, g in zip(band["levels"], band["gain_db"]))
        name = (f"threshold {band['threshold_db']:g} ratio {band['ratio']:g}, lift below "
                f"{band['lift_below_db']:g} ratio {band['lift_ratio']:g}, {len(band['levels'])} levels")
        report.check(name, error, TOL_CURVE_DB, "dB")


# ------------------------------------------------------------------------- 4. FIR design


def rbj(mode: str, fs, f0, q, gain_db) -> list:
    """Audio EQ Cookbook (R. Bristow-Johnson), normalized by a0."""
    a = mp.power(10, gain_db / 40)
    w0 = 2 * mp.pi * f0 / fs
    c, alpha = mp.cos(w0), mp.sin(w0) / (2 * q)
    if mode == "Peak":
        b, d = [1 + alpha * a, -2 * c, 1 - alpha * a], [1 + alpha / a, -2 * c, 1 - alpha / a]
    elif mode == "HighShelf":
        s = 2 * mp.sqrt(a) * alpha
        b = [a * ((a + 1) + (a - 1) * c + s), -2 * a * ((a - 1) + (a + 1) * c), a * ((a + 1) + (a - 1) * c - s)]
        d = [(a + 1) - (a - 1) * c + s, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - s]
    else:
        raise ValueError(mode)
    return [b[0] / d[0], b[1] / d[0], b[2] / d[0], d[1] / d[0], d[2] / d[0]]


def dtft(taps: list, w):
    z = mp.expjpi(-w / mp.pi)
    acc, zn = mp.mpc(0), mp.mpc(1)
    for h in taps:
        acc += h * zn
        zn *= z
    return acc


def schur_cohn_max_reflection(taps: list):
    """Largest |k| of the step-down recursion of h[0] + h[1] z^-1 + ...: all zeros lie strictly
    inside the unit circle if and only if every |k| < 1."""
    a = [v / taps[0] for v in taps]
    worst = MPF(0)
    for m in range(len(a) - 1, 0, -1):
        k = a[m]
        worst = max(worst, abs(k))
        if abs(k) >= 1:
            return worst
        scale = 1 - k * k
        a = [(a[i] - k * a[m - i]) / scale for i in range(m)]
    return worst


def kaiser(beta, gamma, u):
    """`FirWindow::eval` of `fir/eq_fir/mod.rs`."""
    base = mp.besseli(0, beta * mp.sqrt(max(1 - u * u, 0))) / mp.besseli(0, beta)
    return base if gamma == 1 else base**gamma


def linear_phase_reference(fs, sections, ir_len: int, beta, gamma) -> list:
    """The frequency-sampling design of `design_eq_linear_phase_fir`, in mpmath: the magnitude on
    `fft_len` bins, its zero-phase inverse transform, windowed and mirrored about the middle tap."""
    ir_len = min(max(ir_len, 65), 16383) | 1
    fft_len = min(max(1 << (2 * ir_len - 1).bit_length(), 256), 32768)
    half_fft, half = fft_len // 2, (ir_len - 1) // 2
    mags = [abs(mp.fprod(response(s, 2 * mp.pi * k / fft_len) for s in sections)) for k in range(half_fft + 1)]
    cosines = [mp.cos(2 * mp.pi * m / fft_len) for m in range(fft_len)]
    taps = [MPF(0)] * ir_len
    for n in range(half + 1):
        acc = mags[0] + mags[half_fft] * (-1) ** n + 2 * sum(mags[k] * cosines[k * n % fft_len] for k in range(1, half_fft))
        value = acc / fft_len * (kaiser(beta, gamma, MPF(n) / half) if n else 1)
        taps[half + n] = taps[half - n] = value
    return taps


def verify_fir(dump: dict, report: Report) -> None:
    print("4. FIR design (frequency sampling; f64 DHilbT minimum phase) against the Audio EQ Cookbook curve")
    fir = dump["fir"]
    fs = MPF(fir["fs"])
    sections = [rbj(b["mode"], fs, MPF(b["freq_hz"]), MPF(b["q"]), MPF(b["gain_db"])) for b in fir["bands"]]
    freqs = [300, 500, 1000, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 16000, 20000]
    target = {f: sum(db(response(s, 2 * mp.pi * f / fs)) for s in sections) for f in freqs}
    for kind, tolerance in (("linear", TOL_FIR_LINEAR_DB), ("minimum", TOL_FIR_MINIMUM_DB)):
        taps = [MPF(v) for v in fir[kind]]
        error = max(abs(db(dtft(taps, 2 * mp.pi * f / fs)) - target[f]) for f in freqs)
        report.check(f"{kind} phase, {len(taps)} taps, 300 Hz to 20 kHz", error, tolerance, "dB")
        if kind == "linear":
            beta, gamma = MPF(fir["window_beta"]), MPF(fir["window_gamma"])
            reference = linear_phase_reference(fs, sections, len(taps), beta, gamma)
            error = max(abs(a - b) for a, b in zip(taps, reference)) / max(abs(v) for v in reference)
            report.check("linear phase: taps against the same design in mpmath", error, TOL_FIR_TAPS_REL, "of the largest")
            asymmetry = max(abs(a - b) for a, b in zip(taps, reversed(taps)))
            report.check("linear phase: taps symmetric bit for bit", asymmetry, MPF(0), "")
        else:
            worst = schur_cohn_max_reflection(taps)
            report.check("minimum phase: largest Schur-Cohn |k| below 1 (all zeros inside)", worst, 1 - MPF("1e-12"), "")


# ------------------------------------------------------------------------- 5. True peak


def true_peak_db(signal: list):
    """The 4x detector of `dsp/limiter.rs`, exactly: the sample itself and the four phases over
    the last 12 samples, then 12 zeros to flush."""
    bank = [[MPF(c) for c in phase] for phase in BS1770_4X]
    hist, pos, peak = [MPF(0)] * 12, 0, MPF(0)
    for x in signal + [MPF(0)] * 12:
        hist[pos] = x
        peak = max(peak, abs(x))
        for phase in bank:
            acc = sum(hist[(pos - k) % 12] * c for k, c in enumerate(phase))
            peak = max(peak, abs(acc))
        pos = (pos + 1) % 12
    return 20 * mp.log10(max(peak, MPF("1e-18")))


def verify_true_peak(dump: dict, report: Report) -> None:
    print("5. True-peak detector, BS.1770-5 Annex 2 (dBTP)")
    for case in dump["true_peak"]:
        reference = true_peak_db([MPF(v) for v in case["signal"]])
        error = abs(MPF(case["true_peak_db"]) - reference)
        report.check(f"{case['name']}, {mp.nstr(reference, 8)} dBTP", error, TOL_TRUE_PEAK_DB, "dB")


# ------------------------------------------------------------- 6. Kolmogorov, zero FFT


def kolmogorov_phase(log_mag: list, omegas: list) -> list:
    """Minimum phase at `omegas` from `log_mag` = ln|H| on theta_i = i pi / S, i = 0..S: cosine
    coefficients c_n = (2/pi) int_0^pi ln|H| cos(n theta) by composite Simpson 1/3, then
    phi(w) = -sum c_n sin(n w). Every angle comes from a table of exact multiples of pi / S."""
    s = len(log_mag) - 1
    weights = [1 if i in (0, s) else (4 if i % 2 else 2) for i in range(s + 1)]
    weighted = [w * v for w, v in zip(weights, log_mag)]
    cosines = [mp.cos(mp.pi * k / s) for k in range(2 * s)]
    scale = 2 / mp.pi * (mp.pi / s) / 3
    coeffs = [scale * mp.fsum(weighted[i] * cosines[n * i % (2 * s)] for i in range(s + 1))
              for n in range(1, KOLMOGOROV_HARMONICS + 1)]
    return [-mp.fsum(c * mp.sin((n + 1) * w) for n, c in enumerate(coeffs)) for w in omegas]


def horner(taps: list, z):
    acc = mp.mpc(0)
    for h in reversed(taps):
        acc = acc * z + h
    return acc


def verify_kolmogorov(dump: dict, report: Report) -> None:
    print(f"6. Minimum phase by Kolmogorov quadrature, zero FFT (Simpson 1/3, S = {KOLMOGOROV_S}, "
          f"{KOLMOGOROV_HARMONICS} harmonics)")
    fir = dump["fir"]
    fs = MPF(fir["fs"])
    taps = [MPF(v) for v in fir["minimum"]]
    sections = [rbj(b["mode"], fs, MPF(b["freq_hz"]), MPF(b["q"]), MPF(b["gain_db"])) for b in fir["bands"]]
    thetas = [mp.pi * i / KOLMOGOROV_S for i in range(KOLMOGOROV_S + 1)]
    own = [mp.log(abs(horner(taps, mp.expj(-t)))) for t in thetas]
    target = [mp.fsum(mp.log(abs(response(s, t))) for s in sections) for t in thetas]
    freqs = [300 * (MPF(20000) / 300) ** (MPF(k) / 47) for k in range(48)]
    omegas = [2 * mp.pi * f / fs for f in freqs]
    sign = 1 if taps[0] > 0 else -1
    actual = [mp.arg(sign * horner(taps, mp.expj(-w))) for w in omegas]

    def worst(phases):
        return max(abs(mp.arg(mp.expj(a - p))) for a, p in zip(actual, phases))

    report.check("phase of the taps against their own magnitude, 300 Hz to 20 kHz",
                 worst(kolmogorov_phase(own, omegas)), TOL_KOLMOGOROV_SELF_RAD, "rad")
    report.check("phase of the taps against the minimum phase of the EQ curve, 300 Hz to 20 kHz",
                 worst(kolmogorov_phase(target, omegas)), TOL_KOLMOGOROV_DESIGN_RAD, "rad")


# ------------------------------------------------------------------- 7. IR resampler


def resample_kernel(src, dst, m: int, lead: int):
    """Tap `m` of `resample_ir([1.0], src, dst)`, the kernel of `resample/mod.rs` in mpmath."""
    slow = min(src, dst)
    nu = (MPF(20000) / 44100 + MPF("0.5")) / 2 * slow / src
    half = 96 * src / slow
    beta = MPF("0.1102") * (130 - MPF("8.7"))
    u = MPF(m - lead) * src / dst
    x = u / half
    if abs(x) >= 1:
        return MPF(0)
    sinc = 1 if u == 0 else mp.sin(2 * mp.pi * nu * u) / (2 * mp.pi * nu * u)
    return 2 * nu * src / dst * sinc * mp.besseli(0, beta * mp.sqrt(1 - x * x)) / mp.besseli(0, beta)


def fold(f, fs):
    f = f % fs
    return fs - f if f > fs / 2 else f


def verify_resampler(dump: dict, report: Report) -> None:
    print("7. Impulse-response resampler (Kaiser-windowed sinc, f64)")
    for case in dump["resample"]:
        src, dst, lead = MPF(case["src"]), MPF(case["dst"]), case["lead"]
        name = f"{mp.nstr(src / 1000, 4)} -> {mp.nstr(dst / 1000, 4)} kHz"
        taps = [MPF(v) for v in case["impulse"]]
        reference = [resample_kernel(src, dst, m, lead) for m in range(len(taps))]
        error = max(abs(a - b) for a, b in zip(taps, reference)) / max(abs(v) for v in reference)
        report.check(f"{name}: kernel against the same formula in mpmath", error, TOL_RESAMPLE_KERNEL_REL,
                     "of the largest")
        gains = [abs(db(dtft(taps, 2 * mp.pi * MPF(f) / dst))) for f in range(0, 20001, 500)]
        report.check(f"{name}: gain from DC to 20 kHz", max(gains), TOL_RESAMPLE_PASS_DB, "dB")
        levels = []
        for tone in case["tones"]:
            f = MPF(tone["f"])
            ghost = fold(src - f, dst) if dst > src else fold(f, dst)
            level = abs(dtft([MPF(v) for v in tone["x"]], 2 * mp.pi * f / src))
            levels.append(db(abs(dtft([MPF(v) for v in tone["y"]], 2 * mp.pi * ghost / dst)) / level))
        kind = "images" if dst > src else "aliases"
        tones = ", ".join(mp.nstr(MPF(t["f"]) / 1000, 4) for t in case["tones"])
        report.check(f"{name}: {kind} of tones at {tones} kHz, largest", max(levels), TOL_RESAMPLE_STOP_DB, "dB")


# ------------------------------------------------------------------------- 8. Compressor3 TF


def rbj_std(mode: str, fs, f0, q) -> list:
    """RBJ Lowpass / Highpass / Allpass biquad coefficients normalized by a0 at 186 bits."""
    w0 = 2 * mp.pi * f0 / fs
    c, alpha = mp.cos(w0), mp.sin(w0) / (2 * q)
    if mode == "Lowpass":
        b = [(1 - c) / 2, 1 - c, (1 - c) / 2]
        d = [1 + alpha, -2 * c, 1 - alpha]
    elif mode == "Highpass":
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
        d = [1 + alpha, -2 * c, 1 - alpha]
    elif mode == "Allpass":
        b = [1 - alpha, -2 * c, 1 + alpha]
        d = [1 + alpha, -2 * c, 1 - alpha]
    else:
        raise ValueError(mode)
    return [b[0] / d[0], b[1] / d[0], b[2] / d[0], d[1] / d[0], d[2] / d[0]]


def verify_compressor_tf(dump: dict, report: Report) -> None:
    print("8. Compressor3 LR4+AP2 crossover, WOLA/Dual-Res reconstruction, and fast 0.5 ms attack")
    tf = dump["compressor_tf"]
    q = 1 / mp.sqrt(2)
    for case in tf["lr4"]:
        fs = MPF(case["fs"])
        f1, f2 = MPF(case["low_hz"]), MPF(case["high_hz"])
        lp1, hp1 = rbj_std("Lowpass", fs, f1, q), rbj_std("Highpass", fs, f1, q)
        lp2, hp2, ap2 = rbj_std("Lowpass", fs, f2, q), rbj_std("Highpass", fs, f2, q), rbj_std("Allpass", fs, f2, q)
        max_sum_db = MPF(0)
        max_resp_err = MPF(0)
        low_mags = {}
        for f_val, rust_bands in zip(case["freqs"], case["responses"]):
            w = 2 * mp.pi * MPF(f_val) / fs
            h_low = (response(lp1, w) ** 2) * response(ap2, w)
            h_mh = response(hp1, w) ** 2
            h_mid = h_mh * (response(lp2, w) ** 2)
            h_high = h_mh * (response(hp2, w) ** 2)
            rust_c = [mp.mpc(MPF(b[0]), MPF(b[1])) for b in rust_bands]
            for rc, ec in zip(rust_c, (h_low, h_mid, h_high)):
                max_resp_err = max(max_resp_err, abs(rc - ec))
            rust_sum = rust_c[0] + rust_c[1] + rust_c[2]
            max_sum_db = max(max_sum_db, abs(db(abs(rust_sum))))
            low_mags[f_val] = db(abs(rust_c[0]))
        slope_err = abs((low_mags[600.0] - low_mags[1200.0]) - MPF(24))
        rate_s = f"{case['fs'] / 1000:g} kHz"
        report.check(f"LR4+AP2 {rate_s}: unity sum flatness (20 Hz..20 kHz)", max_sum_db, TOL_LR4_SUM_DB, "dB")
        report.check(f"LR4+AP2 {rate_s}: complex band responses vs 186-bit", max_resp_err, TOL_LR4_RESP_REL, "")
        report.check(f"LR4+AP2 {rate_s}: 24 dB/oct low stopband slope error (600->1200 Hz)", slope_err, MPF("1.0"), "dB/oct")

    # WOLA and Dual-Res unity reconstruction SNR (> 120 dB => noise-to-signal <= -120 dB).
    for case in tf["recon"]:
        eval_len = case["eval_len"]
        src = lcg_noise(dump["seed"], eval_len, MPF(dump["noise_amp"]))
        sig_e = sum(x * x for x in src)
        err_e = sum((MPF(y) - x) ** 2 for x, y in zip(src, case["output"]))
        nsr_db = 10 * mp.log10(max(err_e, MPF("1e-40")) / sig_e)
        report.check(f"{case['name']} reconstruction error (<= -120 dB => SNR >= 120 dB)", nsr_db, TOL_WOLA_RECON_ERR_DB, "dB")

    # Fast 0.5 ms attack ballistics with time_constant = 0 ms vs 186-bit Giannoulis recurrence.
    fa = tf["fast_attack"]
    fs = MPF(fa["fs"])
    f1, f2 = MPF(fa["low_hz"]), MPF(fa["high_hz"])
    hp1 = rbj_std("Highpass", fs, f1, q)
    hp2 = rbj_std("Highpass", fs, f2, q)
    sig = [MPF(v) for v in fa["signal"]]
    high_branch = biquad_cascade([hp1, hp1, hp2, hp2], sig)
    alpha_a = 1 - mp.exp(-MPF(1000) / (MPF(fa["attack_ms"]) * (fs / 8)))
    alpha_r = 1 - mp.exp(-MPF(1000) / (MPF(fa["release_ms"]) * (fs / 8)))
    gain = MPF(0)
    max_attack_err = MPF(0)
    for step, rust_g in enumerate(fa["gain_db"]):
        chunk = high_branch[step * 8:(step + 1) * 8]
        # Stereo identical channels: 0.5 * (bl^2 + br^2) == bl^2.
        peak_p = max(x * x for x in chunk)
        level_db = 10 * mp.log10(peak_p + MPF("1e-20"))
        target = static_gain_db(fa, level_db)
        coef = alpha_a if target < gain else alpha_r
        gain = gain + coef * (target - gain)
        max_attack_err = max(max_attack_err, abs(MPF(rust_g) - gain))
    report.check("Fast 0.5 ms attack (time_constant = 0 ms) vs 186-bit Giannoulis recurrence", max_attack_err,
                 TOL_FAST_ATTACK_DB, "dB")
    # Confirm 0.5 ms step (index 2 = 24 samples) already reached > 50% of steady -18 dB reduction (< -9 dB).
    report.check("Fast 0.5 ms attack gain at t = 0.5 ms (<= -9.0 dB)", MPF(fa["gain_db"][2]), MPF("-9.0"), "dB")


def run_dump() -> dict:
    command = ["cargo", "run", "--release", "-p", "aurelia-host", "--example", "oracle_dump"]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"{' '.join(command)} failed with {proc.returncode}")
    return json.loads(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-json", type=Path, help="verify a saved dump instead of running cargo")
    parser.add_argument("--save-json", type=Path, help="also save the dump")
    args = parser.parse_args()
    dump = json.loads(args.from_json.read_text()) if args.from_json else run_dump()
    if args.save_json:
        args.save_json.write_text(json.dumps(dump))
    print(f"mpmath {mp.__version__}, {mp.mp.prec}-bit significand ({mp.mp.dps} digits), backend {mp.libmp.BACKEND}")
    report = Report()
    checks = (verify_k_weighting, verify_matched, verify_compressor, verify_fir, verify_true_peak,
              verify_kolmogorov, verify_resampler, verify_compressor_tf)
    for verify in checks:
        verify(dump, report)
    if report.failures:
        print(f"oracle: {report.failures} check(s) FAILED")
        return 1
    print("oracle: every check PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
