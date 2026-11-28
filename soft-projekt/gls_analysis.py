#!/usr/bin/env python3
"""
gls_analysis.py -- Analiza dzialania filtra GLS.
Generuje trzy obrazy:
  run1_analysis_spectra.png     -- |H(f)|, PSD przed/po, autokorelacje
  run1_analysis_amplitudes.png  -- histogramy, boxplot, FWHM
  run1_analysis_noise.png       -- przebieg szumu, histogram+Gauss, autokorelacja
"""
import argparse
import json
import numpy as np
from scipy.signal import freqz, welch, fftconvolve, find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def autocov(z, nlag, unbiased=True):
    z = z - z.mean()
    n = len(z)
    denom = (n - np.arange(nlag)) if unbiased else n
    return np.array([np.dot(z[:n - k], z[k:]) / denom[k] for k in range(nlag)])


def fwhm_from_hist(values, bins=60):
    """FWHM glownego piku z histogramu (metoda polowkowa)."""
    h, edges = np.histogram(values, bins=bins)
    centers = 0.5 * (edges[1:] + edges[:-1])
    if h.max() == 0:
        return np.nan, centers, h
    half = h.max() / 2.0
    above = np.flatnonzero(h >= half)
    if len(above) < 2:
        return np.nan, centers, h
    return centers[above[-1]] - centers[above[0]], centers, h


def plot_spectra(w, noise, f_noise, FS, outpath):
    """Obraz 1: |H(f)|, PSD przed/po, autokorelacje."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (0,0) |H(f)|
    ax = axes[0, 0]
    wf, hf = freqz(w, worN=8192, fs=FS)
    ax.semilogy(wf / 1e3, np.abs(hf), "C3", lw=1.3)
    ax.set_title("Odpowiedz czestotliwosciowa filtra |H(f)|")
    ax.set_xlabel("Czestotliwosc [kHz]"); ax.set_ylabel("|H|")
    ax.grid(alpha=0.3, which="both")

    # (0,1) PSD przed/po
    ax = axes[0, 1]
    fn, pn = welch(noise - noise.mean(), fs=FS, nperseg=4096)
    ff, pf = welch(f_noise, fs=FS, nperseg=4096)
    ax.semilogy(fn / 1e3, pn, "0.5", lw=1.0, label="szum surowy")
    ax.semilogy(ff / 1e3, pf, "C3", lw=1.2, label="po GLS")
    ax.set_title("PSD szumu: przed i po filtracji (Welch)")
    ax.set_xlabel("Czestotliwosc [kHz]"); ax.set_ylabel("PSD [ADC^2/Hz]")
    ax.legend(fontsize=9); ax.grid(alpha=0.3, which="both")

    # (1,0) Autokorelacja szumu
    ax = axes[1, 0]
    ac = autocov(noise, 80, unbiased=True)
    ax.stem(range(80), ac / ac[0], basefmt=" ")
    ax.set_title("Autokorelacja szumu wejsciowego")
    ax.set_xlabel("Opoznienie [probki]"); ax.set_ylabel("rho(k)")
    ax.grid(alpha=0.3)

    # (1,1) Autokorelacja wyjscia
    ax = axes[1, 1]
    acf = autocov(f_noise, 80, unbiased=True)
    ax.stem(range(80), acf / acf[0], basefmt=" ")
    ax.set_title("Autokorelacja wyjscia filtra GLS")
    ax.set_xlabel("Opoznienie [probki]"); ax.set_ylabel("rho(k)")
    ax.grid(alpha=0.3)

    fig.suptitle("Analiza widmowa filtra GLS", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(outpath, dpi=140)
    plt.close(fig)
    print(f"Zapisano: {outpath}")


def plot_amplitudes(amp_raw, amp_gls, outpath):
    """Obraz 2: histogramy, boxplot, FWHM."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # Automatyczne dopasowanie zakresu osi X (99.5 percentyl)
    max_val = np.percentile(np.concatenate([amp_raw, amp_gls]), 99.5)
    max_val = np.ceil(max_val / 20) * 20
    bins = np.arange(-20, max_val + 20, 4)

    # Wspolna skala Y
    counts_raw, _ = np.histogram(amp_raw, bins=bins)
    counts_gls, _ = np.histogram(amp_gls, bins=bins)
    max_y = max(counts_raw.max(), counts_gls.max()) * 1.1

    # (0) Histogram surowy
    ax = axes[0]
    ax.hist(amp_raw, bins=bins, color="0.5", alpha=0.85)
    ax.set_title(f"Amplitudy: surowy (sigma={amp_raw.std():.2f})")
    ax.set_xlabel("ADC"); ax.set_ylabel("Liczba zdarzen")
    ax.set_ylim(0, max_y)
    ax.grid(alpha=0.3)

    # (1) Histogram GLS
    ax = axes[1]
    ax.hist(amp_gls, bins=bins, color="C3", alpha=0.85)
    ax.set_title(f"Amplitudy: GLS (sigma={amp_gls.std():.2f})")
    ax.set_xlabel("ADC"); ax.set_ylabel("Liczba zdarzen")
    ax.set_ylim(0, max_y)
    ax.grid(alpha=0.3)

    # (2) Boxplot + FWHM
    ax = axes[2]
    ax.boxplot([amp_raw, amp_gls], tick_labels=["Surowy", "GLS"], widths=0.5)
    fw_r, _, _ = fwhm_from_hist(amp_raw, bins=bins)
    fw_g, _, _ = fwhm_from_hist(amp_gls, bins=bins)
    ax.set_title(f"Rozrzut amplitud\nFWHM: surowy={fw_r:.1f}, GLS={fw_g:.1f}")
    ax.set_ylabel("ADC"); ax.grid(alpha=0.3)

    fig.suptitle("Porownanie rozdzielczosci energetycznej", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano: {outpath}")


def plot_noise(noise, base, outpath):
    """Obraz 3: przebieg, histogram+Gauss, autokorelacja."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # (0) Przebieg
    ax = axes[0]
    ax.plot(noise - base, "0.4", lw=0.3)
    ax.set_title("Szum: przebieg czasowy")
    ax.set_xlabel("Indeks probki"); ax.set_ylabel("Odchylenie [ADC]")
    ax.grid(alpha=0.3)

    # (1) Histogram + Gauss
    ax = axes[1]
    ax.hist(noise - base, bins=60, color="0.4", alpha=0.85, density=True)
    mu, sd = (noise - base).mean(), (noise - base).std()
    xx = np.linspace(mu - 4 * sd, mu + 4 * sd, 200)
    ax.plot(xx, np.exp(-0.5 * ((xx - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
            "C3", lw=1.5, label=f"Gauss mu={mu:.2f}, sigma={sd:.2f}")
    ax.set_title("Histogram szumu + dopasowanie Gaussa")
    ax.set_xlabel("Odchylenie [ADC]"); ax.set_ylabel("Gestosc")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # (2) Autokorelacja
    ax = axes[2]
    ac = autocov(noise, 80, unbiased=True)
    ax.stem(range(80), ac / ac[0], basefmt=" ")
    ax.set_title("Autokorelacja szumu")
    ax.set_xlabel("Opoznienie [probki]"); ax.set_ylabel("rho(k)")
    ax.grid(alpha=0.3)

    fig.suptitle("Charakterystyka szumu wejsciowego", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano: {outpath}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="run")
    args = ap.parse_args()

    data = np.load(f"{args.prefix}_amplitudes.npz")
    with open(f"{args.prefix}_meta.json") as fh:
        meta = json.load(fh)

    amp_gls = data["amp_gls"]
    amp_raw = data["amp_raw"]
    w = data["w"]
    noise = data["noise"]
    P = int(data["P"])
    FS = float(data["FS"])
    base = float(data["base"])
    sig_opt = float(data["sigma_opt"])
    sig_raw = float(data["sigma_raw"])

    # Wyjscie filtra na szumie (do PSD/autokorelacji)
    f_noise = fftconvolve(noise, w[::-1], mode="valid")
    noise_clean = noise[np.abs(noise - base) < 100]

    print("=" * 60)
    print("PODSUMOWANIE METRYK")
    print("=" * 60)
    print(f"Zdarzen: {meta['n_events']}, odrzuconych: {meta['n_rejected']}")
    print(f"sigma_raw = {sig_raw:.4f}, sigma_opt = {sig_opt:.4f}")
    print(f"Zysk SNR = {meta['snr_gain_db']:.2f} dB")

    plot_spectra(w, noise, f_noise, FS, f"{args.prefix}_analysis_spectra.png")
    plot_amplitudes(amp_raw, amp_gls, f"{args.prefix}_analysis_amplitudes.png")
    plot_noise(noise_clean, base, f"{args.prefix}_analysis_noise.png")
    


if __name__ == "__main__":
    main()