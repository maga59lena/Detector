#!/usr/bin/env python3
"""
gls_analysis.py -- Analiza dzialania filtra GLS.
Dane wejsciowe (<prefix>_amplitudes.npz, <prefix>_meta.json) sa czytane
z katalogu, w ktorym lezy ten skrypt (tam zapisuje je gls_filter.py).

Generuje cztery obrazy w folderze "wyniki" (obok skryptu, mozna zmienic --outdir):
  <prefix>_analysis_spectra.png     -- |H(f)|, PSD przed/po, autokorelacje
  <prefix>_analysis_amplitudes.png  -- histogramy, boxplot, FWHM
  <prefix>_analysis_noise.png       -- przebieg szumu, histogram+Gauss, autokorelacja
  <prefix>_histogram_kev.png        -- histogramy amplitud z liniami pikow w keV
"""
import argparse
import json
import os

import numpy as np
from scipy.signal import freqz, welch, fftconvolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Katalog, w ktorym lezy ten skrypt
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Domyslny folder na obrazy PNG (ten sam co w gls_filter.py)
PNG_DIR = os.path.join(SCRIPT_DIR, "wyniki")


def autocov(z, nlag, unbiased=True):
    z = z - z.mean()
    n = len(z)
    if unbiased:
        denom = (n - np.arange(nlag)).astype(float)
    else:
        denom = np.full(nlag, float(n))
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


def plot_amplitudes(amp_raw, amp_gls, outpath, kev_per_adc):
    """Obraz 2: histogramy, boxplot, FWHM (w keV)."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    max_val = np.percentile(np.concatenate([amp_raw, amp_gls]), 99.5)
    max_val = np.ceil(max_val / 20) * 20
    bins = np.arange(0, max_val + 20, 2)

    counts_raw, _ = np.histogram(amp_raw, bins=bins)
    counts_gls, _ = np.histogram(amp_gls, bins=bins)
    max_y = max(counts_raw.max(), counts_gls.max()) * 1.1

    ax = axes[0]
    ax.hist(amp_raw, bins=bins, color="0.5", alpha=0.85)
    ax.set_title(f"Amplitudy: surowy (sigma={amp_raw.std():.2f})")
    ax.set_xlabel("ADC"); ax.set_ylabel("Liczba zdarzen")
    ax.set_ylim(0, max_y); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.hist(amp_gls, bins=bins, color="C3", alpha=0.85)
    ax.set_title(f"Amplitudy: GLS (sigma={amp_gls.std():.2f})")
    ax.set_xlabel("ADC"); ax.set_ylabel("Liczba zdarzen")
    ax.set_ylim(0, max_y); ax.grid(alpha=0.3)

    ax = axes[2]
    ax.boxplot([amp_raw, amp_gls], tick_labels=["Surowy", "GLS"], widths=0.5)
    fw_r, _, _ = fwhm_from_hist(amp_raw, bins=bins)
    fw_g, _, _ = fwhm_from_hist(amp_gls, bins=bins)

    # Przeliczenie FWHM na keV
    fw_r_kev = fw_r * kev_per_adc
    fw_g_kev = fw_g * kev_per_adc

    ax.set_title(f"Rozrzut amplitud\nFWHM: surowy={fw_r_kev:.1f} keV, GLS={fw_g_kev:.1f} keV")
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


def plot_histogram_kev(amp_raw, amp_gls, outpath, kev_per_adc):
    """Dwa osobne histogramy (surowy i GLS) z pionowymi liniami dla pikow keV.
       Wykres jest tylko wizualny - nie oblicza FWHM."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Automatyczne dopasowanie zakresu osi X
    max_val = np.percentile(np.concatenate([amp_raw, amp_gls]), 99.5)
    max_val = np.ceil(max_val / 20) * 20
    bins = np.arange(0, max_val + 20, 4)

    # Wspolna skala Y
    counts_raw, _ = np.histogram(amp_raw, bins=bins)
    counts_gls, _ = np.histogram(amp_gls, bins=bins)
    max_y = max(counts_raw.max(), counts_gls.max()) * 1.1

    # Pozycje pikow
    linie_kev = [(32.0, "32 keV (X-rays)", "C2")]

    def draw_peak_lines(ax):
        for kev, label, color in linie_kev:
            adc_pos = kev / kev_per_adc
            if ax.get_xlim()[0] <= adc_pos <= ax.get_xlim()[1]:
                ax.axvline(adc_pos, color=color, ls="--", lw=1.5, alpha=0.9, label=label)
        ax_kev = ax.twiny()
        ax_kev.set_xlim(ax.get_xlim()[0] * kev_per_adc, ax.get_xlim()[1] * kev_per_adc)
        ax_kev.set_xlabel("Energia [keV]", color="C0", fontsize=9)
        ax_kev.tick_params(axis="x", labelcolor="C0")

    # --- Panel 0: Surowy ---
    ax = axes[0]
    ax.hist(amp_raw, bins=bins, color="0.5", alpha=0.85)
    ax.set_title("Amplitudy: surowy")
    ax.set_xlabel("ADC"); ax.set_ylabel("Liczba zdarzen")
    ax.set_ylim(0, max_y)
    ax.grid(alpha=0.3)
    draw_peak_lines(ax)
    ax.legend(loc="upper right", fontsize=8)

    # --- Panel 1: GLS ---
    ax = axes[1]
    ax.hist(amp_gls, bins=bins, color="C3", alpha=0.85)
    ax.set_title("Amplitudy: GLS")
    ax.set_xlabel("ADC"); ax.set_ylabel("Liczba zdarzen")
    ax.set_ylim(0, max_y)
    ax.grid(alpha=0.3)
    draw_peak_lines(ax)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Histogram amplitud z zaznaczonymi pikami Cs-137", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano: {outpath}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="run")
    ap.add_argument(
        "--kev-per-adc",
        type=float,
        default=2.676,
        help="Kalibracja energii w keV/ADC (domyslnie: 2.676)",
    )
    ap.add_argument(
        "--outdir",
        default=PNG_DIR,
        help="Folder na obrazy PNG (domyslnie: folder 'wyniki' obok skryptu)",
    )
    args = ap.parse_args()
    if args.kev_per_adc <= 0:
        ap.error("--kev-per-adc musi byc liczba dodatnia")

    os.makedirs(args.outdir, exist_ok=True)

    # Dane wejsciowe leza obok skryptu (zapisuje je gls_filter.py)
    data_prefix = os.path.join(SCRIPT_DIR, args.prefix)
    # Nazwy PNG buduje z samego prefiksu, bez katalogow
    png_name = os.path.basename(args.prefix)

    data = np.load(f"{data_prefix}_amplitudes.npz")
    with open(f"{data_prefix}_meta.json") as fh:
        meta = json.load(fh)

    amp_gls = data["amp_gls"]
    amp_raw = data["amp_raw"]
    w = data["w"]
    noise = data["noise"]
    base = float(data["base"])
    sig_opt = float(data["sigma_opt"])
    sig_raw = float(data["sigma_raw"])
    FS = float(data["FS"])

    f_noise = fftconvolve(noise, w[::-1], mode="valid")
    noise_clean = noise[np.abs(noise - base) < 100]

    print("=" * 60)
    print("PODSUMOWANIE METRYK")
    print("=" * 60)
    print(f"Zdarzen: {meta['n_events']}, odrzuconych: {meta['n_rejected']}")
    print(f"sigma_raw = {sig_raw:.4f}, sigma_opt = {sig_opt:.4f}")
    print(f"Zysk SNR = {meta['snr_gain_db']:.2f} dB")

    def out(name):
        return os.path.join(args.outdir, f"{png_name}_{name}.png")

    plot_spectra(w, noise, f_noise, FS, out("analysis_spectra"))
    plot_amplitudes(amp_raw, amp_gls, out("analysis_amplitudes"), args.kev_per_adc)
    plot_noise(noise_clean, base, out("analysis_noise"))
    plot_histogram_kev(amp_raw, amp_gls, out("histogram_kev"), args.kev_per_adc)


if __name__ == "__main__":
    main()
