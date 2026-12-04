#!/usr/bin/env python3
"""
test_gls_benchmark.py -- Porownanie GLS z alternatywnymi metodami:
  - brak filtracji (surowy szczyt)
  - matched filter (dla bialego szumu)
  - filtr trapezowy (uproszczony)
  - GLS (Twoja metoda)

Uruchomienie:  python3 test_gls_benchmark.py
Wynik:         testy/test_benchmark.png + tabela w konsoli
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

sys.path.insert(0, ".")
from gls_filter import design_filter, apply_filter, detect, P, N, L

# Folder, do ktorego trafiaja wykresy
OUTDIR = "testy"


def make_ar1_noise(n, rho, sigma, seed=0):
    rng = np.random.default_rng(seed)
    z = np.zeros(n)
    for i in range(1, n):
        z[i] = rho * z[i-1] + rng.normal(0, sigma)
    return z


def make_pulse_shape(P, N, sigma_width=5.0):
    t = np.exp(-((np.arange(P + N + 1) - P) / sigma_width) ** 2)
    return t / t.max()


def matched_filter(t):
    """Matched filter dla bialego szumu."""
    t0 = t - t.mean()
    return t0 / (t0 @ t)


def trapezoidal_filter(P, N, rise=5, flat=10):
    """Uproszczony filtr trapezowy: roznica dwoch okien."""
    w = np.zeros(P + N + 1)
    # Narastanie
    for i in range(rise):
        w[P - rise + i] = (i + 1) / rise
    # Plaskie
    for i in range(flat):
        w[P + i] = 1.0
    # Opadanie
    for i in range(rise):
        w[P + flat + i] = (rise - i - 1) / rise
    # Wyzeruj DC
    w = w - w.mean()
    # Normalizuj do w·t = 1
    t = make_pulse_shape(P, N)
    w = w / (w @ t)
    return w


def raw_amplitude(x, base, positions):
    """Surowy estymator: max z 5 probek - baza."""
    return np.array([x[p-2:p+3].max() - base for p in positions])


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    print("=" * 70)
    print("BENCHMARK: GLS vs alternatywy")
    print("=" * 70)

    # ==== Sygnal testowy ====
    n = 200000
    base = 1000
    rho = 0.7
    sigma_noise = 2.0
    noise = make_ar1_noise(n, rho, sigma_noise, seed=42) + base

    t_true = make_pulse_shape(P, N, sigma_width=5.0)
    positions = np.arange(500, n - 500, 1500)
    amplitudes = np.random.default_rng(1).uniform(100, 300, len(positions))
    x = noise.copy()
    for p, A in zip(positions, amplitudes):
        x[p - P:p + N + 1] += A * t_true

    # ==== Filtry ====
    w_mf = matched_filter(t_true)
    w_trap = trapezoidal_filter(P, N, rise=8, flat=15)

    # GLS: ucz sie na szumie bez impulsow
    noise_only = noise - base
    noise_train = noise_only[:n // 2]
    w_gls = design_filter(t_true, noise_train)

    # ==== Ewaluacja na szumie (bez impulsow) ====
    noise_te = noise_only[n // 2:]
    sigma_raw = np.array([noise_te[i-2:i+3].max() for i in range(2, len(noise_te)-2)]).std()
    sigma_mf = apply_filter(noise_te, w_mf).std()
    sigma_trap = apply_filter(noise_te, w_trap).std()
    sigma_gls = apply_filter(noise_te, w_gls).std()

    # ==== Detekcja i amplitudy ====
    results = {}
    methods = [
        ("Surowy", None, sigma_raw),
        ("Matched", w_mf, sigma_mf),
        ("Trapezowy", w_trap, sigma_trap),
        ("GLS", w_gls, sigma_gls),
    ]

    for name, w, sig in methods:
        if w is None:
            response = x - base
            amp_est = raw_amplitude(x, base, positions)
            detected, _ = find_peaks(response, height=5 * sig, distance=N)
            rejected = 0
        else:
            response = apply_filter(x - base, w)
            amp_est = response[positions - P]
            detected, rejected = detect(response, thr=5 * sig)

        errors = amp_est - amplitudes
        matched = set()
        false_count = 0
        for event in detected:
            nearest = int(np.argmin(np.abs(positions - event)))
            if abs(positions[nearest] - event) <= N:
                matched.add(nearest)
            else:
                false_count += 1

        results[name] = {
            "sigma": sig,
            "errors": errors,
            "detected": len(detected),
            "matched": len(matched),
            "false": false_count,
            "rejected": rejected,
        }

    print("\n{:<12} {:>10} {:>10} {:>12} {:>12} {:>10}".format(
        "Metoda", "sigma [ADC]", "zysk SNR", "RMSE [ADC]", "wykryte", "falszywe"))
    for name, _, _ in methods:
        result = results[name]
        print("{:<12} {:>10.3f} {:>10.2f} {:>12.2f} {:>5}/{:<6} {:>10}".format(
            name,
            result["sigma"],
            sigma_raw / result["sigma"],
            np.sqrt(np.mean(result["errors"] ** 2)),
            result["matched"],
            len(positions),
            result["false"],
        ))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = [name for name, _, _ in methods]
    axes[0].bar(labels, [results[name]["sigma"] for name in labels], color=["0.5", "C0", "C2", "C3"])
    axes[0].set_title("Szum estymatora amplitudy")
    axes[0].set_ylabel("sigma [ADC]")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot([results[name]["errors"] for name in labels], tick_labels=labels, showfliers=False)
    axes[1].axhline(0, color="0.3", linestyle="--", linewidth=1)
    axes[1].set_title("Blad estymacji amplitudy")
    axes[1].set_ylabel("amplituda zmierzona - rzeczywista [ADC]")
    axes[1].grid(axis="y", alpha=0.3)

    outpath = os.path.join(OUTDIR, "test_benchmark.png")
    fig.tight_layout()
    fig.savefig(outpath, dpi=140)
    plt.close(fig)
    print(f"\nZapisano: {outpath}")


if __name__ == "__main__":
    main()
