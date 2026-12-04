#!/usr/bin/env python3
"""
gls_filter.py -- Filtracja GLS/DPLMS + podstawowe wykresy.
Pliki danych zapisywane obok tego skryptu:
    run1_amplitudes.npz, run1_meta.json, run1_coeffs.py
Obrazy PNG zapisywane w folderze "wyniki" (obok skryptu):
    wyniki/run1_filter_basic.png (4 panele: impuls, wzorzec, histogramy)
"""
import argparse
import json
import os
import numpy as np
from scipy.linalg import toeplitz, solve
from scipy.signal import find_peaks, fftconvolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = 40
N = 40
L = P + N + 1
FS = 500e3
NSIGMA = 5.0

# Katalog, w ktorym lezy ten skrypt
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Folder na obrazy PNG
PNG_DIR = os.path.join(SCRIPT_DIR, "wyniki")


def load_samples(path, max_dev=5000):
    vals = []
    in_capture = None
    with open(path, "rb") as f:
        for line in f:
            low = line.lower()
            if b"starting capture" in low:
                in_capture = False
                continue
            if b"capture done" in low:
                in_capture = True
                continue
            if in_capture is False:
                continue
            s = line.strip()
            if s[:2] == b"p:":
                s = s[2:].strip()
            try:
                vals.append(int(s))
            except ValueError:
                pass
        a = np.array(vals, dtype=float)
    if len(a) == 0:
        raise ValueError(f"Brak probek w pliku {path}")

    # Repair isolated transmission spikes, not genuine signal transitions.
    bad = np.zeros(len(a), dtype=bool)
    if len(a) >= 3:
        left, right = a[:-2], a[2:]
        isolated = (
            (np.abs(a[1:-1] - left) > max_dev)
            & (np.abs(a[1:-1] - right) > max_dev)
            & (np.abs(left - right) <= max_dev)
        )
        bad[1:-1] = isolated

    if bad.any():
        good = np.flatnonzero(~bad)
        a[bad] = np.interp(np.flatnonzero(bad), good, a[good])
        print(f"  -> Naprawiono {np.sum(bad)} bledow transmisji (izolowane skoki).")

    return a, int(bad.sum())


def find_isolated_pulses(x, base, min_amp=35):
    idx = np.flatnonzero(x > base + 40)
    if len(idx) == 0:
        return np.array([], dtype=int)
    groups, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > 60:
            groups.append((start, prev))
            start = i
        prev = i
    groups.append((start, prev))
    peaks = []
    for a, b in groups:
        p = a + int(np.argmax(x[a:b + 1]))
        if p < 260 or p + 260 > len(x):
            continue
        before = x[p - 200:p - 60] - base
        after = x[p + 60:p + 200] - base
        if before.max() < 18 and before.min() > -18 and after.max() < 18:
            loc = x[p - 60:p - 15].mean()
            if x[p] - loc > min_amp:
                peaks.append(p)
    return np.array(peaks, dtype=int)


def build_template(x, base, margin=4, n_iter=6, tol=1e-6):
    peaks = find_isolated_pulses(x, base)
    if len(peaks) == 0:
        raise ValueError("Brak izolowanych impulsow do budowy wzorca.")
    segs = []
    for p in peaks:
        loc = x[p - 60:p - 15].mean()
        segs.append(x[p - P - margin:p + N + margin + 1] - loc)
    segs = np.array(segs)
    amp = segs[:, margin + P]
    t = (segs[:, margin:margin + L] / amp[:, None]).mean(axis=0)
    for _ in range(n_iter):
        norm = []
        for s in segs:
            best, bs = -1e18, 0
            for sh in range(-margin, margin + 1):
                c = np.dot(s[margin + sh:margin + sh + L], t)
                if c > best:
                    best, bs = c, sh
            al = s[margin + bs:margin + bs + L]
            norm.append(al / (np.dot(al, t) / np.dot(t, t)))
        t_new = np.mean(norm, axis=0)
        t_new = t_new / t_new.max()
        if np.linalg.norm(t_new - t) < tol:
            t = t_new
            break
        t = t_new
    return t, len(peaks)


def autocov(z, nlag, unbiased=True):
    z = z - z.mean()
    n = len(z)
    if unbiased:
        denom = (n - np.arange(nlag)).astype(float)
    else:
        denom = np.full(nlag, float(n))
    return np.array([np.dot(z[:n - k], z[k:]) / denom[k] for k in range(nlag)])


def design_filter(t, noise):
    C = autocov(noise, L, unbiased=True)
    Sig = toeplitz(C) + 1e-8 * C[0] * np.eye(L)
    A = np.column_stack([t, np.ones(L)])
    SiA = solve(Sig, A, assume_a="pos")
    w = np.linalg.solve(A.T @ SiA, SiA.T)[0]
    return w


def apply_filter(x, w):
    return fftconvolve(x, w[::-1], mode="valid")


def detect(f, thr):
    pk, _ = find_peaks(f, height=thr, prominence=thr, distance=1)
    keep = np.ones(len(pk), bool)
    if len(pk) > 1:
        close = np.diff(pk) < N
        keep[:-1] &= ~close
        keep[1:] &= ~close
    return pk[keep] + P, int((~keep).sum())


def plot_basic(cs, noise, f_cs, amp_gls, amp_raw, t, w, base, P, L, FS,
               sigma_raw, sigma_opt, events, outpath):
    """4-panelowy obraz: impuls, wzorzec, histogramy, porownanie."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (0,0) Przyklad impulsu
    ax = axes[0, 0]
    if len(events) > 0:
        k = int(np.argmax(amp_gls))
        n0 = events[k]
        x0, x1 = max(0, n0 - 100), min(len(cs), n0 + 140)
        xs = np.arange(x0, x1)
        us = (xs - n0) / FS * 1e6
        ax.plot(us, cs[xs] - base, "0.6", lw=0.8, label="Surowy - baza")
        fi = xs - P
        valid = (fi >= 0) & (fi < len(f_cs))
        ax.plot(us[valid], f_cs[fi[valid]], "C3", lw=1.6, label="Wyjscie GLS")
        ax.axvline(0, color="k", ls=":", lw=0.6)
    ax.set_title("Przyklad impulsu Cs-137 (najsilniejszy)")
    ax.set_xlabel("Czas [us]"); ax.set_ylabel("ADC")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # (0,1) Wzorzec i wspolczynniki
    ax = axes[0, 1]
    tt = (np.arange(L) - P) / FS * 1e6
    ax.plot(tt, t, "C0", lw=1.6, label="Wzorzec t")
    ax2 = ax.twinx()
    ax2.plot(tt, w, "C3", lw=1.2, label="Wsp. filtra w")
    ax.set_title("Wzorzec i wspolczynniki filtra GLS")
    ax.set_xlabel("Czas wzgledem szczytu [us]")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    # Automatyczne dopasowanie zakresu osi X
    max_val = np.percentile(np.concatenate([amp_raw, amp_gls]), 99.5)
    max_val = np.ceil(max_val / 20) * 20  # zaokraglenie do ladnej wielokrotnosci 20
    bins = np.arange(0, max_val + 20, 4)  # Biny co 4 ADC

    # Wspolna skala Y dla obu histogramow
    counts_raw, _ = np.histogram(amp_raw, bins=bins)
    counts_gls, _ = np.histogram(amp_gls, bins=bins)
    max_y = max(counts_raw.max(), counts_gls.max()) * 1.1

    # (1,0) Histogram: surowy
    ax = axes[1, 0]
    ax.hist(amp_raw, bins=bins, color="0.5", alpha=0.85)
    ax.set_title(f"Amplitudy: surowy (sigma={sigma_raw:.2f})")
    ax.set_xlabel("ADC"); ax.set_ylabel("Liczba zdarzen")
    ax.set_ylim(0, max_y)
    ax.grid(alpha=0.3)

    # (1,1) Histogram: GLS
    ax = axes[1, 1]
    ax.hist(amp_gls, bins=bins, color="C3", alpha=0.85)
    ax.set_title(f"Amplitudy: GLS (sigma={sigma_opt:.2f})")
    ax.set_xlabel("ADC"); ax.set_ylabel("Liczba zdarzen")
    ax.set_ylim(0, max_y)
    ax.grid(alpha=0.3)

    fig.suptitle(
        f"Filtracja GLS -- {len(events)} zdarzen, "
        f"redukcja szumu {sigma_raw/sigma_opt:.2f}x "
        f"({20*np.log10(sigma_raw/sigma_opt):.1f} dB)",
        fontsize=12, y=0.995,
    )
    fig.tight_layout()
    fig.savefig(outpath, dpi=140)
    plt.close(fig)
    print(f"Zapisano: {outpath}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cs", required=True)
    ap.add_argument("--noise", required=True, nargs="+")
    ap.add_argument("--out-prefix", default="run")
    args = ap.parse_args()

    # Pliki inne niz PNG: obok skryptu
    data_prefix = os.path.join(SCRIPT_DIR, args.out_prefix)
    # Pliki PNG: folder "wyniki" (nazwa pliku z samego prefiksu, bez katalogow)
    os.makedirs(PNG_DIR, exist_ok=True)
    png_prefix = os.path.join(PNG_DIR, os.path.basename(args.out_prefix))

    cs, nbad_cs = load_samples(args.cs)
    noise = np.concatenate([load_samples(p)[0] for p in args.noise])
    base = float(np.median(noise))

    print("=" * 60)
    print("WCZYTANIE")
    print("=" * 60)
    print(f"Cs-137: {len(cs)} probek, naprawiono {nbad_cs}")
    print(f"Szum:   {len(noise)} probek, baza = {base:.1f}")

    t, npulses = build_template(cs, base)
    print(f"Wzorzec z {npulses} impulsow, L = {L}")

    half = len(noise) // 2
    w_tr = design_filter(t, noise[:half])
    noise_te = noise[half:]

    sig_raw = np.array([noise_te[i - 2:i + 3].max() - base
                        for i in range(2, len(noise_te) - 2)]).std()
    sig_opt = apply_filter(noise_te, w_tr).std()

    print("\n" + "=" * 60)
    print("WALIDACJA (test na odlozonej polowie szumu)")
    print("=" * 60)
    print(f"sigma surowa (max5-baza): {sig_raw:.4f} ADC")
    print(f"sigma GLS:                {sig_opt:.4f} ADC")
    print(f"Redukcja szumu:           {sig_raw/sig_opt:.2f}x "
          f"({20*np.log10(sig_raw/sig_opt):.2f} dB)")

    w = design_filter(t, noise)
    print(f"Kontrola: sum(w)={w.sum():.2e}, w.t={w @ t:.6f}")
    thr = NSIGMA * sig_opt

    f_cs = apply_filter(cs, w)
    events, rejected = detect(f_cs, thr)
    amp_gls = f_cs[events - P]
    amp_raw = np.array([cs[n - 2:n + 3].max() - base for n in events])

    print("\n" + "=" * 60)
    print("DETEKCJA")
    print("=" * 60)
    print(f"Prog: {thr:.2f} ADC ({NSIGMA} sigma)")
    print(f"Zdarzen: {len(events)}, odrzucono: {rejected}")
    print(f"Mediana amplitudy: {np.median(amp_gls):.1f} ADC")

    # Zapis danych (obok skryptu)
    np.savez(f"{data_prefix}_amplitudes.npz",
             amp_gls=amp_gls, amp_raw=amp_raw, events=events,
             w=w, t=t, P=P, N=N, L=L, FS=FS, base=base,
             sigma_opt=sig_opt, sigma_raw=sig_raw, thr=thr,
             noise=noise, cs=cs)

    with open(f"{data_prefix}_meta.json", "w") as fh:
        json.dump({
            "n_cs": int(len(cs)), "n_noise": int(len(noise)),
            "n_events": int(len(events)), "n_rejected": int(rejected),
            "n_pulses_template": int(npulses),
            "base": float(base), "sigma_raw": float(sig_raw),
            "sigma_opt": float(sig_opt),
            "snr_gain_db": float(20 * np.log10(sig_raw / sig_opt)),
            "thr": float(thr), "P": P, "N": N, "L": L, "FS": FS,
        }, fh, indent=2)

    with open(f"{data_prefix}_coeffs.py", "w") as fh:
        fh.write("# Wygenerowane przez gls_filter.py\n")
        fh.write(f"P = {P}\nN = {N}\n")
        fh.write(f"SIGMA_F = {sig_opt:.4f}\nAMP_MIN = {thr:.2f}\n")
        fh.write("W = [\n")
        for i in range(0, L, 6):
            fh.write("    " + ", ".join(f"{v:.8g}" for v in w[i:i + 6]) + ",\n")
        fh.write("]\n")

    # Wykresy podstawowe (PNG -> folder "wyniki")
    plot_basic(cs, noise, f_cs, amp_gls, amp_raw, t, w, base, P, L, FS,
               sig_raw, sig_opt, events,
               f"{png_prefix}_filter_basic.png")

    print(f"\nZapisano obok skryptu: {data_prefix}_amplitudes.npz, "
          f"_meta.json, _coeffs.py")
    print(f"Zapisano PNG w: {PNG_DIR}")


if __name__ == "__main__":
    main()
