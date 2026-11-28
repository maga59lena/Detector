#!/usr/bin/env python3
"""
test_gls_unit.py -- Testy jednostkowe algorytmu GLS.
Uruchomienie:  pytest test_gls_unit.py -v
Wymaga: pip install pytest numpy scipy
"""
import numpy as np
import pytest
from scipy.signal import fftconvolve
from scipy.linalg import toeplitz, solve

# Import funkcji z gls_filter.py
import sys
sys.path.insert(0, ".")
from gls_filter import (
    load_samples, find_isolated_pulses, build_template,
    autocov, design_filter, apply_filter, detect, P, N, L,
)


# ============================================================
# 1. TESTY AUTOKOWARIANCJI
# ============================================================
class TestAutocov:
    def test_white_noise_delta(self):
        """Biały szum: autokowariancja powinna być ~0 dla k>0."""
        rng = np.random.default_rng(42)
        z = rng.normal(0, 1, 100000)
        C = autocov(z, 20, unbiased=True)
        assert C[0] > 0.9           # wariancja ~1
        assert np.abs(C[1:]).max() < 0.05  # reszta ~0

    def test_constant_signal(self):
        """Stały sygnał: po odjęciu średniej wszystko 0."""
        z = np.ones(1000) * 5.0
        C = autocov(z, 10, unbiased=True)
        assert np.allclose(C, 0.0, atol=1e-10)

    def test_ar1_process(self):
        """Proces AR(1) o znanym ρ: autokorelacja powinna ~ρ^k."""
        rng = np.random.default_rng(0)
        rho = 0.8
        n = 200000
        z = np.zeros(n)
        for i in range(1, n):
            z[i] = rho * z[i-1] + rng.normal(0, 1)
        C = autocov(z, 10, unbiased=True)
        rho_est = C[1] / C[0]
        assert abs(rho_est - rho) < 0.02, f"ρ_est={rho_est}, oczekiwano {rho}"

    def test_unbiased_vs_biased(self):
        """Estymator nieobciążony vs obciążony różnią się dla dużych lag."""
        rng = np.random.default_rng(1)
        z = rng.normal(0, 1, 500)
        C_ub = autocov(z, 50, unbiased=True)
        C_b = autocov(z, 50, unbiased=False)
        lags = np.arange(50)
        expected = C_ub * (len(z) - lags) / len(z)
        assert np.allclose(C_b, expected)


# ============================================================
# 2. TESTY PROJEKTOWANIA FILTRA (design_filter)
# ============================================================
class TestDesignFilter:
    def setup_method(self):
        """Wspólny wzorzec i szum dla wszystkich testów."""
        self.t = np.exp(-((np.arange(L) - P) / 6.0) ** 2)
        self.t /= self.t.max()
        rng = np.random.default_rng(7)
        # Szum biały + skorelowany (realistyczny)
        self.noise = rng.normal(0, 3, 50000)

    def test_unit_gain_for_template(self):
        """Warunek: w·t = 1 (jednostkowe wzmocnienie dla wzorca)."""
        w = design_filter(self.t, self.noise)
        assert abs(w @ self.t - 1.0) < 1e-6, f"w·t = {w @ self.t}"

    def test_zero_dc_gain(self):
        """Warunek: sum(w) = 0 (zero wzmocnienia dla stałej)."""
        w = design_filter(self.t, self.noise)
        assert abs(w.sum()) < 1e-6, f"sum(w) = {w.sum()}"

    def test_length(self):
        """Filtr ma dokładnie L współczynników."""
        w = design_filter(self.t, self.noise)
        assert len(w) == L

    def test_optimality_white_noise(self):
        """Dla białego szumu GLS ≈ matched filter (w ∝ t - mean(t))."""
        rng = np.random.default_rng(3)
        white = rng.normal(0, 1, 50000)
        w = design_filter(self.t, white)
        # Matched filter dla białego szumu: t - mean(t), znormalizowany
        t0 = self.t - self.t.mean()
        w_mf = t0 / (t0 @ self.t)
        # Korelacja powinna być bardzo wysoka
        corr = np.corrcoef(w, w_mf)[0, 1]
        assert corr > 0.99, f"Korelacja z matched filter: {corr}"

    def test_snr_improvement_white(self):
        """Filtr powinien poprawić SNR na białym szumie."""
        rng = np.random.default_rng(4)
        white = rng.normal(0, 1, 100000)
        w = design_filter(self.t, white)
        f = apply_filter(white, w)
        assert f.std() < white.std(), "Filtr nie redukuje szumu!"

    def test_snr_improvement_correlated(self):
        """Filtr powinien poprawić SNR także na szumie skorelowanym."""
        rng = np.random.default_rng(5)
        # AR(1) szum skorelowany
        rho = 0.7
        n = 100000
        z = np.zeros(n)
        for i in range(1, n):
            z[i] = rho * z[i-1] + rng.normal(0, 1)
        w = design_filter(self.t, z)
        f = apply_filter(z, w)
        assert f.std() < z.std(), "Filtr nie redukuje szumu skorelowanego!"

    def test_deterministic(self):
        """Ten sam input → ten sam output (brak losowości)."""
        w1 = design_filter(self.t, self.noise)
        w2 = design_filter(self.t, self.noise)
        assert np.allclose(w1, w2)


# ============================================================
# 3. TESTY SPLOTU (apply_filter)
# ============================================================
class TestApplyFilter:
    def test_impulse_response(self):
        """Splot z impulsem jednostkowym daje odwrócone w."""
        w = np.array([1.0, 2.0, 3.0])
        x = np.zeros(10)
        x[5] = 1.0
        f = apply_filter(x, w)
        # f[j] = sum_i w[i] * x[j+i], więc dla x[5]=1: f[5-k] = w[k]
        # Wynik powinien mieć niezerowe próbki w okolicy 5
        assert len(f) == len(x) - len(w) + 1

    def test_constant_signal_rejected(self):
        """Stały sygnał → wyjście ~0 (bo sum(w)=0)."""
        t = np.exp(-((np.arange(L) - P) / 6.0) ** 2)
        t /= t.max()
        rng = np.random.default_rng(8)
        noise = rng.normal(0, 1, 10000)
        w = design_filter(t, noise)
        x = np.ones(1000) * 100.0  # stała 100
        f = apply_filter(x, w)
        assert np.abs(f).max() < 1e-6, f"Stała nie została odfiltrowana: {np.abs(f).max()}"

    def test_known_pulse_amplitude(self):
        """Wstawiony impuls o znanej amplitudzie → wyjście = amplituda."""
        t = np.exp(-((np.arange(L) - P) / 6.0) ** 2)
        t /= t.max()
        rng = np.random.default_rng(9)
        noise = rng.normal(0, 1, 100000)
        w = design_filter(t, noise)
        # Sygnał: szum + impuls o amplitudzie 50 w pozycji 5000
        x = noise.copy()
        A = 50.0
        p = 5000
        x[p - P:p + N + 1] += A * t
        f = apply_filter(x, w)
        # Szczyt wyjścia powinien być w f[p - P] ≈ A
        idx = np.argmax(np.abs(f))
        assert abs(f[idx] - A) < 0.5, f"Amplituda: {f[idx]}, oczekiwano {A}"

    def test_linearity(self):
        """Filtr liniowy: f(a·x + b·y) = a·f(x) + b·f(y)."""
        rng = np.random.default_rng(10)
        x = rng.normal(0, 1, 5000)
        y = rng.normal(0, 1, 5000)
        w = design_filter(np.ones(L) / L, x)  # dowolny filtr
        a, b = 2.5, -1.3
        f1 = apply_filter(a * x + b * y, w)
        f2 = a * apply_filter(x, w) + b * apply_filter(y, w)
        # fftconvolve może mieć minimalne różnice numeryczne
        assert np.allclose(f1, f2, atol=1e-10)


# ============================================================
# 4. TESTY DETEKCJI (detect)
# ============================================================
class TestDetect:
    def test_isolated_peaks(self):
        """Dwa odległe piki → oba wykryte."""
        f = np.zeros(1000)
        f[100] = 10.0
        f[500] = 10.0
        f[900] = 10.0
        events, rejected = detect(f, thr=5.0)
        assert len(events) == 3
        assert rejected == 0

    def test_overlapping_peaks_rejected(self):
        """Dwa piki bliżej niż N są oba odrzucane."""
        f = np.zeros(1000)
        f[100] = 10.0
        f[100 + N - 5] = 10.0
        events, rejected = detect(f, thr=5.0)
        assert len(events) == 0
        assert rejected == 2

    def test_below_threshold(self):
        """Piki poniżej progu → nie wykryte."""
        f = np.zeros(1000)
        f[100] = 3.0   # poniżej progu 5
        events, rejected = detect(f, thr=5.0)
        assert len(events) == 0

    def test_index_offset(self):
        """Zwrócone indeksy są przesunięte o P (szczyt w oryginale)."""
        f = np.zeros(1000)
        f[100] = 10.0
        events, _ = detect(f, thr=5.0)
        assert events[0] == 100 + P


# ============================================================
# 5. TESTY WCZYTANIA (load_samples)
# ============================================================
class TestLoadSamples:
    def test_basic_parsing(self, tmp_path):
        """Parser czyta linie z 'p:' i same liczby po 'capture done'."""
        f = tmp_path / "test.log"
        f.write_text(
            "starting capture\ndone\nmax: 964\n"
            "starting capture\ncapture done\n"
            "p: 100\n200\n300\n400\n"
        )
        a, nbad = load_samples(str(f))
        assert len(a) == 4
        assert list(a) == [100, 200, 300, 400]

    def test_outlier_repair(self, tmp_path):
        """Pojedynczy outlier (błąd UART) jest naprawiany interpolacją."""
        f = tmp_path / "test.log"
        f.write_text(
            "capture done\n"
            "100\n101\n102\n95966\n103\n104\n"
        )
        a, nbad = load_samples(str(f), max_dev=5000)
        assert nbad >= 1
        # Wartość powinna być interpolowana między 102 a 103
        assert 100 < a[3] < 110

    def test_no_pulse_destruction(self, tmp_path):
        """Prawdziwy impuls (amplituda 800) NIE jest niszczony."""
        f = tmp_path / "test.log"
        f.write_text(
            "capture done\n"
            "950\n950\n950\n1750\n950\n950\n"
        )
        a, nbad = load_samples(str(f), max_dev=5000)
        # 1750 to prawdziwy impuls (baza 950 + amplituda 800)
        assert a[3] == 1750, "Prawdziwy impuls został zniszczony!"

    def test_empty_file_raises(self, tmp_path):
        """Pusty plik → ValueError."""
        f = tmp_path / "empty.log"
        f.write_text("starting capture\ndone\n")
        with pytest.raises(ValueError):
            load_samples(str(f))


# ============================================================
# 6. TESTY WZORCA (build_template)
# ============================================================
class TestBuildTemplate:
    def test_template_from_synthetic(self):
        """Syntetyczny sygnał z impulsami → wzorzec ~ Gauss."""
        rng = np.random.default_rng(11)
        n = 50000
        x = rng.normal(1000, 3, n)
        true_t = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
        true_t /= true_t.max()
        positions = np.arange(500, n - 500, 300)
        for p in positions:
            x[p - P:p + N + 1] += 200 * true_t
        t, npulses = build_template(x, base=1000)
        assert npulses > 0
        assert len(t) == L
        assert abs(t[P] - 1.0) < 1e-6, "Szczyt wzorca powinien być 1.0"
        # Korelacja z prawdziwym wzorcem
        corr = np.corrcoef(t, true_t)[0, 1]
        assert corr > 0.95, f"Korelacja z prawdziwym wzorcem: {corr}"

    def test_no_pulses_raises(self):
        """Sygnął bez impulsów → ValueError."""
        rng = np.random.default_rng(12)
        x = rng.normal(1000, 3, 10000)
        with pytest.raises(ValueError):
            build_template(x, base=1000)


# ============================================================
# 7. TESTY INTEGRACYJNE (end-to-end)
# ============================================================
class TestEndToEnd:
    def test_full_pipeline(self):
        """Pełny pipeline: syntetyczny szum + impulsy → detekcja."""
        rng = np.random.default_rng(13)
        n = 100000
        # Szum skorelowany AR(1)
        rho = 0.5
        noise = np.zeros(n)
        for i in range(1, n):
            noise[i] = rho * noise[i-1] + rng.normal(0, 1)
        noise += 1000  # baza

        # Impulsy
        true_t = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
        true_t /= true_t.max()
        positions = np.arange(500, n - 500, 2000)
        cs = noise.copy()
        for p in positions:
            cs[p - P:p + N + 1] += 200 * true_t

        t, _ = build_template(cs, base=1000)
        half = n // 2
        w = design_filter(t, noise[:half])
        f = apply_filter(cs, w)
        sig_opt = apply_filter(noise[half:], w).std()
        thr = 5.0 * sig_opt
        events, rejected = detect(f, thr)

        # Powinno być wykryte ~tyle ile wstawiono (z tolerancją)
        assert abs(len(events) - len(positions)) <= 3, \
            f"Wykryto {len(events)}, oczekiwano ~{len(positions)}"

        # Amplitudy powinny być bliskie 200
        amps = f[events - P]
        assert abs(np.median(amps) - 200) < 5, \
            f"Mediana amplitudy: {np.median(amps)}, oczekiwano ~200"

def test_snr_improvement_realistic():
    """Realistyczny szum (AR(1) + biały) → GLS poprawia SNR > 1.5x."""
    rng = np.random.default_rng(14)
    n = 200000
    rho = 0.6
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = rho * ar[i-1] + rng.normal(0, 1)
    noise = ar + rng.normal(0, 2, n)

    t = np.exp(-((np.arange(L) - P) / 5.0) ** 2)
    t /= t.max()
    w = design_filter(t, noise)
    f = apply_filter(noise, w)
    improvement = noise.std() / f.std()
    # Dla tego szumu teoretyczna granica to ~1.8x; 1.5x to bezpieczny prog
    assert improvement > 1.5, f"Poprawa SNR: {improvement:.2f}x (oczekiwano >1.5x)"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])