#!/usr/bin/env python3
"""
test_gls_visual.py -- Testy wizualne: generuje obrazy pokazujace,
ze filtr dziala poprawnie. Kazdy obraz = jeden test.

Uruchomienie:  python3 test_gls_visual.py
Wynik:         testy/test_*.png (6 obrazow)
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve

sys.path.insert(0, ".")
from gls_filter import design_filter, apply_filter, detect, build_template, P, N, L

# Folder, do ktorego trafiaja wykresy
OUTDIR = "testy"


def out(name):
    """Pelna sciezka pliku wyjsciowego w folderze OUTDIR."""
    return os.path.join(OUTDIR, name)


def make_pulse(amp, pos, n, shape=None):
    """Wstaw impuls o amplitudzie amp w pozycji pos do sygnalu dlugosci n."""
    x = np.zeros(n)
    if shape is None:
        shape = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
        shape /= shape.max()
    x[pos - P:pos + N + 1] = amp * shape
    return x


def make_ar1_noise(n, rho, sigma, seed=0):
    """Szum AR(1) o zadanym rho i sigma."""
    rng = np.random.default_rng(seed)
    z = np.zeros(n)
    for i in range(1, n):
        z[i] = rho * z[i-1] + rng.normal(0, sigma)
    return z


def test_1_impulse_response():
    """Test 1: odpowiedz impulsowa filtra = odwrocone w."""
    t = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
    t /= t.max()
    noise = make_ar1_noise(50000, 0.5, 1.0, seed=1)
    w = design_filter(t, noise)

    x = np.zeros(200)
    x[100] = 1.0
    f = apply_filter(x, w)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].stem(np.arange(L) - P, w, basefmt=" ")
    axes[0].set_title("Wspolczynniki filtra w")
    axes[0].set_xlabel("Indeks"); axes[0].grid(alpha=0.3)
    axes[1].stem(np.arange(len(f)) - (100 - P), f, basefmt=" ")
    axes[1].set_title("Odpowiedz na impuls jednostkowy = w odwrocone")
    axes[1].set_xlabel("Pozycja"); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path = out("test_1_impulse_response.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Zapisano {path}")


def test_2_constant_rejected():
    """Test 2: staly sygnal → wyjscie ~0 (sum(w)=0)."""
    t = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
    t /= t.max()
    noise = make_ar1_noise(50000, 0.5, 1.0, seed=2)
    w = design_filter(t, noise)

    x = np.ones(2000) * 500.0
    f = apply_filter(x, w)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(x, label="Wejscie: stala 500 ADC")
    ax.plot(f, label=f"Wyjscie: max={np.abs(f).max():.2e}")
    ax.set_title("Test: staly sygnal jest odfiltrowany (sum(w)=0)")
    ax.set_xlabel("Probka"); ax.set_ylabel("ADC")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out("test_2_constant_rejected.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Zapisano {path}")


def test_3_known_amplitude():
    """Test 3: impuls o amplitudzie A → wyjscie = A (w·t=1)."""
    t = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
    t /= t.max()
    noise = make_ar1_noise(50000, 0.5, 1.0, seed=3)
    w = design_filter(t, noise)

    n = 2000
    x = np.zeros(n)
    A = 100.0
    pos = 1000
    x += make_pulse(A, pos, n, shape=t)
    f = apply_filter(x, w)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, "0.5", label="Wejscie (impuls A=100)")
    ax.plot(np.arange(len(f)), f, "C3", label=f"Wyjscie (max={f.max():.2f})")
    ax.axhline(A, color="k", ls=":", label=f"Oczekiwane A={A}")
    ax.set_title("Test: amplituda jest odtwarzana bez znieksztalcen")
    ax.set_xlabel("Probka"); ax.set_ylabel("ADC")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out("test_3_known_amplitude.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Zapisano {path} (max={f.max():.2f})")


def test_4_snr_improvement():
    """Test 4: filtr redukuje szum (sigma_out < sigma_in)."""
    t = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
    t /= t.max()
    noise = make_ar1_noise(100000, 0.7, 2.0, seed=4)
    w = design_filter(t, noise)
    f = apply_filter(noise, w)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(noise[:2000], "0.5")
    axes[0].set_title(f"Szum wejsciowy (sigma={noise.std():.2f})")
    axes[0].set_xlabel("Probka"); axes[0].grid(alpha=0.3)
    axes[1].plot(f[:2000], "C3")
    axes[1].set_title(f"Szum wyjsciowy (sigma={f.std():.2f})")
    axes[1].set_xlabel("Probka"); axes[1].grid(alpha=0.3)
    fig.suptitle(f"Redukcja szumu: {noise.std()/f.std():.2f}x "
                 f"({20*np.log10(noise.std()/f.std()):.1f} dB)")
    fig.tight_layout()
    path = out("test_4_snr_improvement.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Zapisano {path} ({noise.std()/f.std():.2f}x)")


def test_5_detection():
    """Test 5: detekcja znanych impulsow."""
    t = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
    t /= t.max()
    noise = make_ar1_noise(100000, 0.5, 1.0, seed=5) + 1000
    positions = np.arange(500, 99500, 2000)
    x = noise.copy()
    for p in positions:
        x += make_pulse(200, p, len(x), shape=t)

    w = design_filter(t, noise - 1000)
    f = apply_filter(x, w)
    sig = apply_filter(noise - 1000, w).std()
    thr = 5 * sig
    events, rejected = detect(f, thr)

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(x - 1000, "0.7", lw=0.5, label="Sygnal surowy")
    ax.plot(np.arange(len(f)), f, "C3", lw=0.8, label="Wyjscie GLS")
    ax.axhline(thr, color="k", ls="--", label=f"Prog 5sigma={thr:.1f}")
    ax.scatter(events - P, f[events - P], color="g", s=20, zorder=5,
               label=f"Wykryto {len(events)}")
    ax.set_title(f"Test detekcji: wstawiono {len(positions)}, "
                 f"wykryto {len(events)}, odrzucono {rejected}")
    ax.set_xlabel("Probka"); ax.set_ylabel("ADC")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out("test_5_detection.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Zapisano {path} "
          f"(wstawiono {len(positions)}, wykryto {len(events)})")


def test_6_white_vs_correlated():
    """Test 6: GLS vs matched filter na szumie skorelowanym."""
    t = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
    t /= t.max()

    # Matched filter dla bialego szumu
    t0 = t - t.mean()
    w_mf = t0 / (t0 @ t)

    # GLS na szumie skorelowanym
    noise = make_ar1_noise(100000, 0.8, 1.0, seed=6)
    w_gls = design_filter(t, noise)

    f_mf = apply_filter(noise, w_mf)
    f_gls = apply_filter(noise, w_gls)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(w_mf, label="Matched filter (bialy szum)")
    axes[0].plot(w_gls, label="GLS (szum skorelowany)")
    axes[0].set_title("Wspolczynniki: MF vs GLS")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].bar(["Matched filter", "GLS"],
                [f_mf.std(), f_gls.std()], color=["0.5", "C3"])
    axes[1].set_title(f"Sigma wyjscia (mniejsza = lepiej)\n"
                      f"GLS/MF = {f_gls.std()/f_mf.std():.3f}")
    axes[1].set_ylabel("sigma")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path = out("test_6_white_vs_correlated.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Zapisano {path} "
          f"(GLS/MF = {f_gls.std()/f_mf.std():.3f})")


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)

    print("=" * 60)
    print("TESTY WIZUALNE GLS")
    print("=" * 60)
    test_1_impulse_response()
    test_2_constant_rejected()
    test_3_known_amplitude()
    test_4_snr_improvement()
    test_5_detection()
    test_6_white_vs_correlated()
    print("\nWszystkie testy wizualne zakonczone.")
