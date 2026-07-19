#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
password_security_analysis.py
=============================================================================
Parola Üretim Stratejilerinin Tahmin-Temelli Efektif Güvenlik Analizi
-----------------------------------------------------------------------------
Bu modül, dört parola üretim stratejisini (sızdırılmış, kurallı, parola
cümlesi ve kriptografik rastgele) tahmin-temelli (guessing-based) bir güvenlik
çerçevesinde karşılaştırır. Sızdırılmış kategori için tüm RockYou derlemi
(~14,3 milyon parola) işlenir; sentetik kontrol grupları ise belgelenmiş
üretim parametreleriyle örneklenir.

Metodolojik çekirdek:
  * Ham (yapısal) entropi:  H_raw = L * log2(R)          (üst sınır, saf brute-force)
  * Efektif güvenlik:       H_eff = log2(G)              (G: optimal saldırıda tahmin sayısı)
      - Sızdırılmış:  G = sıklık sıralamasındaki rank (Bonneau, 2012)
      - Kurallı:      G ~ şablon anahtar-uzayı (|sözcük| x |sayı| x |simge|)
      - Parola cümlesi: G ~ W^k  (Diceware, W sözcük havuzu, k sözcük)
      - Kriptografik: G ~ R^L    (gerçek üniform anahtar-uzayı)
  * Kırılma süresi:  T = G / S  (S: saniyedeki deneme; çoklu donanım profili)

Çıktılar: yayına hazır şekiller (figures/) ve CSV tabloları (tables/).

Kullanım:
    python password_security_analysis.py --rockyou rockyou.txt --outdir .
=============================================================================
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# 0. Sabitler ve yapılandırma
# -----------------------------------------------------------------------------

LOGGER = logging.getLogger("pwstudy")

#: Karakter sınıflarının havuz boyutuna katkısı (NIST/geleneksel model).
POOL_LOWER, POOL_UPPER, POOL_DIGIT, POOL_SYMBOL = 26, 26, 10, 32
#: Yazdırılabilir ASCII havuzu (kriptografik üretim için).
PRINTABLE_POOL = POOL_LOWER + POOL_UPPER + POOL_DIGIT + POOL_SYMBOL  # 94

#: Kategori adları (grafik/tablo etiketleri).
CAT_LEAKED = "Sızdırılmış (RockYou)"
CAT_RULE = "Kurallı (İnsan)"
CAT_PASS = "Parola Cümlesi"
CAT_CRYPTO = "Kriptografik Rastgele"
CATEGORY_ORDER = [CAT_LEAKED, CAT_RULE, CAT_PASS, CAT_CRYPTO]

#: Renk paleti — Okabe-Ito temelli, renk körlüğüne duyarlı.
PALETTE: Dict[str, str] = {
    CAT_LEAKED: "#D55E00",   # kızıl-turuncu
    CAT_RULE:   "#E69F00",   # amber
    CAT_PASS:   "#009E73",   # yeşil
    CAT_CRYPTO: "#0072B2",   # mavi
}

#: Saldırgan donanım profilleri (saniyedeki tahmin sayısı, S).
#: Değerler alanyazındaki tipik büyüklük mertebelerini yansıtır.
ATTACKER_PROFILES: Dict[str, float] = {
    "Çevrimiçi (kısıtlı)":        1e1,   # oran sınırlamalı çevrimiçi deneme
    "Çevrimiçi (kısıtsız)":       1e3,   # kısıtlamasız çevrimiçi
    "Çevrimdışı — bcrypt":        1e4,   # yavaş özet (bcrypt cost≈12)
    "Çevrimdışı — SHA-256 (GPU)": 1e10,  # tek/çoklu GPU
    "Çevrimdışı — MD5 (küme)":    1e12,  # GPU kümesi, zayıf özet
}
#: Ana metinde kullanılan referans saldırgan (tek sayı gerektiğinde).
REFERENCE_ATTACKER = "Çevrimdışı — SHA-256 (GPU)"

SECONDS_PER_YEAR = 365.25 * 24 * 3600


@dataclass(frozen=True)
class StudyConfig:
    """Deney yapılandırması. Tüm çalışma tek bir yapılandırma nesnesiyle
    tanımlanır; bu, tekrarlanabilirliği ve denetlenebilirliği güvence altına alır."""
    rockyou_path: Path
    out_dir: Path
    seed: int = 20240517
    #: RockYou uzunluk filtresi [min, maks] (karakter).
    len_min: int = 4
    len_max: int = 40
    #: Her sentetik kontrol grubu için örneklem büyüklüğü.
    synth_n: int = 500_000
    #: Görsel çizim için grup başına alt-örneklem (14M nokta çizilemez).
    plot_n: int = 25_000
    #: Çıkarımsal test için grup başına sabit örneklem (p-değerini anlamlı tutar).
    infer_n: int = 100_000
    #: Kurallı üretim: sayı aralığı ve simge kümesi.
    rule_num_lo: int = 0
    rule_num_hi: int = 2025      # 0..2025 -> 2026 olası değer
    rule_symbols: str = "!@#$%&*.?_-"   # 11 simge
    #: Parola cümlesi (Diceware) havuz boyutu ve sözcük sayıları.
    diceware_pool: int = 7776           # EFF uzun liste standardı
    passphrase_words: Tuple[int, ...] = (4, 5, 6)
    #: Kriptografik parola uzunlukları.
    crypto_lengths: Tuple[int, ...] = (8, 12, 16)
    #: Kategori bazlı bilişsel yük aralıkları (1..10, alanyazın-bilgili sezgisel).
    cognitive_load: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        CAT_LEAKED: (1.0, 2.5),
        CAT_RULE:   (3.5, 5.5),
        CAT_PASS:   (2.5, 4.0),
        CAT_CRYPTO: (8.0, 10.0),
    })

    @property
    def fig_dir(self) -> Path:
        return self.out_dir / "figures"

    @property
    def tbl_dir(self) -> Path:
        return self.out_dir / "tables"


# -----------------------------------------------------------------------------
# 1. Kurallı üretim için gerçekçi temel sözcük havuzu
# -----------------------------------------------------------------------------
# İnsanların gerçekte yeniden kullandığı, akılda kalıcı ve düşük çeşitlilikteki
# sözcükler. Havuz kasıtlı olarak küçüktür; çünkü literatürde, kullanıcıların
# dar bir "akılda kalıcı sözcük" kümesine yığıldığını göstermektedir.
RULE_BASE_WORDS: Tuple[str, ...] = (
    # Takımlar
    "Fenerbahce", "Galatasaray", "Besiktas", "Trabzonspor", "Bursaspor",
    # Şehirler
    "Istanbul", "Ankara", "Izmir", "Bursa", "Antalya", "Adana", "Konya",
    "Trabzon", "Mersin", "Kayseri", "Eskisehir", "Samsun", "Denizli",
    # Yaygın adlar
    "Mehmet", "Ahmet", "Mustafa", "Ali", "Huseyin", "Hasan", "Ibrahim",
    "Fatma", "Ayse", "Emine", "Zeynep", "Elif", "Merve", "Deniz", "Kerem",
    # Aylar / mevsimler
    "Ocak", "Subat", "Mart", "Nisan", "Mayis", "Haziran", "Temmuz", "Agustos",
    "Eylul", "Ekim", "Kasim", "Aralik", "Ilkbahar", "Yaz", "Sonbahar", "Kis",
    # Yaygın sözcükler
    "Kelebek", "Yazilim", "Sistem", "Sifre", "Parola", "Bilgisayar",
    "Sevgi", "Ozgur", "Umut", "Yildiz", "Deniz", "Gunes", "Melek", "Aslan",
    "Kartal", "Kaplan", "Ejder", "Sampiyon", "Kraliyet", "Efsane",
)


# -----------------------------------------------------------------------------
# 2. Yardımcı — vektörize entropi ve tahmin-sayısı çekirdeği
# -----------------------------------------------------------------------------

def structural_pool_and_entropy(
    has_lower: np.ndarray, has_upper: np.ndarray,
    has_digit: np.ndarray, has_symbol: np.ndarray, lengths: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Karakter sınıflarından yapısal (ham) entropiyi vektörize hesaplar.

    H_raw = L * log2(R),  R = sum(sınıf katkıları).
    Returns (pool_size, raw_entropy_bits).
    """
    pool = (has_lower.astype(np.int32) * POOL_LOWER
            + has_upper.astype(np.int32) * POOL_UPPER
            + has_digit.astype(np.int32) * POOL_DIGIT
            + has_symbol.astype(np.int32) * POOL_SYMBOL)
    pool = np.where(pool == 0, 1, pool)
    raw_entropy = lengths.astype(np.float64) * np.log2(pool.astype(np.float64))
    return pool, raw_entropy


def guess_number_to_bits(guess_numbers: np.ndarray) -> np.ndarray:
    """Tahmin sayısını (G) efektif güvenlik bitine çevirir: H_eff = log2(G)."""
    g = np.maximum(guess_numbers.astype(np.float64), 1.0)
    return np.log2(g)


def crack_time_years(effective_bits: np.ndarray, guesses_per_sec: float) -> np.ndarray:
    """Ortalama kırılma süresini yıl cinsinden döndürür.

    Ortalama tahmin sayısı = 2^(H_eff) / 2 varsayımıyla:
        T[yıl] = (2^(H_eff - 1)) / (S * saniye_başına_yıl)
    Taşmayı önlemek için log-uzayda hesaplanır.
    """
    log2_seconds = (effective_bits - 1.0) - math.log2(guesses_per_sec)
    log10_years = log2_seconds * math.log10(2) - math.log10(SECONDS_PER_YEAR)
    return log10_years  # log10(yıl) döndürür (grafiklerde doğrudan kullanılır)


# -----------------------------------------------------------------------------
# 3. RockYou derlemini yükle ve tam-derlem özniteliklerini çıkar
# -----------------------------------------------------------------------------

def load_rockyou_full(cfg: StudyConfig) -> pd.DataFrame:
    """Tüm RockYou derlemini parçalı (chunked) ve vektörize biçimde işler.

    Dosya sıklığa göre azalan sırada olduğundan, satır sırası (rank) optimal
    tahmin sırasını verir (Bonneau, 2012). Her parola için uzunluk, karakter
    sınıfı bayrakları, yapısal entropi ve rank-temelli efektif güvenlik
    hesaplanır. Bellek, parçalı okuma ile sınırlı tutulur.
    """
    if not cfg.rockyou_path.exists():
        LOGGER.error("RockYou dosyası bulunamadı: %s", cfg.rockyou_path)
        sys.exit(1)

    LOGGER.info("RockYou derlemi işleniyor (tam derlem): %s", cfg.rockyou_path)
    t0 = time.time()

    lens_parts: List[np.ndarray] = []
    lo_parts, up_parts, di_parts, sy_parts = [], [], [], []
    global_rank_offset = 0
    ranks_parts: List[np.ndarray] = []
    total_read = 0

    reader = pd.read_csv(
        cfg.rockyou_path, header=None, names=["pw"], dtype=str,
        sep="\x00", quoting=3, encoding="latin-1",
        keep_default_na=False, na_filter=False, chunksize=1_000_000,
        engine="c",
    )
    for chunk in reader:
        s = chunk["pw"]
        L = s.str.len().to_numpy()
        total_read += len(s)
        # Uzunluk filtresi — rank, filtreleme SONRASI korunan sıralamadan atanır
        keep = (L >= cfg.len_min) & (L <= cfg.len_max)
        s = s[keep]
        L = L[keep]
        n = len(s)
        ranks = np.arange(global_rank_offset + 1, global_rank_offset + n + 1)
        global_rank_offset += n

        lens_parts.append(L.astype(np.int16))
        lo_parts.append(s.str.contains(r"[a-z]", regex=True).to_numpy())
        up_parts.append(s.str.contains(r"[A-Z]", regex=True).to_numpy())
        di_parts.append(s.str.contains(r"[0-9]", regex=True).to_numpy())
        sy_parts.append(s.str.contains(r"[^A-Za-z0-9]", regex=True).to_numpy())
        ranks_parts.append(ranks.astype(np.int64))

    lengths = np.concatenate(lens_parts)
    has_lower = np.concatenate(lo_parts)
    has_upper = np.concatenate(up_parts)
    has_digit = np.concatenate(di_parts)
    has_symbol = np.concatenate(sy_parts)
    ranks = np.concatenate(ranks_parts)
    n_valid = lengths.size

    pool, raw_entropy = structural_pool_and_entropy(
        has_lower, has_upper, has_digit, has_symbol, lengths)
    # Sızdırılmış parolalar: efektif güvenlik = rank-temelli tahmin sayısı
    eff_bits = guess_number_to_bits(ranks)

    df = pd.DataFrame({
        "Kategori": pd.Categorical([CAT_LEAKED] * n_valid, categories=CATEGORY_ORDER),
        "Uzunluk": lengths,
        "HavuzR": pool.astype(np.int16),
        "Ham_Entropi": raw_entropy.astype(np.float32),
        "Efektif_Bit": eff_bits.astype(np.float32),
        "Tahmin_Sayisi": ranks,
        "has_lower": has_lower, "has_upper": has_upper,
        "has_digit": has_digit, "has_symbol": has_symbol,
    })
    LOGGER.info("  okunan satır: %s | geçerli (filtre sonrası): %s | süre: %.1fs",
                f"{total_read:,}", f"{n_valid:,}", time.time() - t0)
    return df


# -----------------------------------------------------------------------------
# 4. Sentetik kontrol gruplarının üretimi (gerçekçi, belgelenmiş parametreler)
# -----------------------------------------------------------------------------

def _make_diceware_pool(size: int, rng: np.random.Generator) -> np.ndarray:
    """Telaffuz edilebilir Türkçe hece temelli, tekrarlanabilir Diceware-eşdeğeri
    sözcük havuzu üretir. Havuz boyutu tam olarak `size` olacak şekilde ayarlanır;
    böylece üretim ile entropi hesabı tutarlı kalır."""
    cons = list("bcdfghjklmnprstvyz")
    vowels = list("aeiıouö")
    syllables = [c + v for c in cons for v in vowels]  # ~126 hece
    pool = set()
    # 2 ve 3 heceli sözcükler
    while len(pool) < size:
        k = 2 if rng.random() < 0.5 else 3
        w = "".join(syllables[i] for i in rng.integers(0, len(syllables), size=k))
        pool.add(w)
    return np.array(sorted(pool)[:size], dtype=object)


def generate_rule_based(cfg: StudyConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Kurallı insan parolaları: TemelSözcük + Sayı + Simge.

    Efektif güvenlik: şablonu bilen bir saldırganın gezmesi gereken anahtar-uzayı
    G = |sözcük| x |sayı aralığı| x |simge|. Parola başına tahmin sayısı,
    üretimde kullanılan bileşen indekslerinden türetilir (gerçekçi dağılım için).
    """
    n = cfg.synth_n
    words = np.array(RULE_BASE_WORDS, dtype=object)
    nw, nnum, nsym = len(words), (cfg.rule_num_hi - cfg.rule_num_lo + 1), len(cfg.rule_symbols)
    syms = np.array(list(cfg.rule_symbols), dtype=object)

    w_idx = rng.integers(0, nw, size=n)
    num = rng.integers(cfg.rule_num_lo, cfg.rule_num_hi + 1, size=n)
    s_idx = rng.integers(0, nsym, size=n)

    pwds = np.array([f"{words[w]}{int(nm)}{syms[s]}"
                     for w, nm, s in zip(w_idx, num, s_idx)], dtype=object)
    lengths = np.array([len(p) for p in pwds], dtype=np.int16)

    # Şablon-güdümlü saldırıda tahmin sayısı (bileşen sıralaması)
    guess = (w_idx.astype(np.int64) * (nnum * nsym)
             + (num - cfg.rule_num_lo).astype(np.int64) * nsym
             + s_idx.astype(np.int64) + 1)
    eff_bits = guess_number_to_bits(guess)
    return _assemble_synth(cfg, CAT_RULE, pwds, lengths, eff_bits, guess, rng)


def generate_passphrases(cfg: StudyConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Parola cümleleri (Diceware): k sözcük, W boyutlu havuzdan, tire ile.

    Efektif güvenlik: G = W^k (yapıyı bilen saldırgan). H_eff = k*log2(W).
    """
    n = cfg.synth_n
    pool = _make_diceware_pool(cfg.diceware_pool, rng)
    W = len(pool)
    ks = np.array(cfg.passphrase_words)
    k_of = rng.choice(ks, size=n)

    pwds, lengths, guess = [], [], np.empty(n, dtype=np.float64)
    for i in range(n):
        k = int(k_of[i])
        idx = rng.integers(0, W, size=k)
        p = "-".join(pool[j] for j in idx)
        pwds.append(p)
        lengths.append(len(p))
        guess[i] = W ** k  # anahtar-uzayı (üst sınır tahmin sayısı)
    pwds = np.array(pwds, dtype=object)
    lengths = np.array(lengths, dtype=np.int16)
    eff_bits = k_of.astype(np.float64) * math.log2(W)
    return _assemble_synth(cfg, CAT_PASS, pwds, lengths, eff_bits, guess, rng)


def generate_crypto(cfg: StudyConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Kriptografik rastgele parolalar: R=94 havuzdan üniform, L uzunluk.

    Gerçek üniform üretim; G = R^L, H_eff = L*log2(R) (ham=efektif).
    """
    n = cfg.synth_n
    charset = np.array(list(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"), dtype="<U1")
    R = charset.size  # 94
    Ls = np.array(cfg.crypto_lengths)
    L_of = rng.choice(Ls, size=n)

    pwds = np.empty(n, dtype=object)
    for L in cfg.crypto_lengths:
        mask = L_of == L
        m = int(mask.sum())
        if m == 0:
            continue
        block = charset[rng.integers(0, R, size=(m, L))]
        pwds[mask] = ["".join(row) for row in block]
    lengths = L_of.astype(np.int16)
    eff_bits = L_of.astype(np.float64) * math.log2(R)
    guess = np.power(2.0, np.minimum(eff_bits, 300))  # gösterim için sınırlı
    return _assemble_synth(cfg, CAT_CRYPTO, pwds, lengths, eff_bits, guess, rng)


def _assemble_synth(cfg, category, pwds, lengths, eff_bits, guess, rng) -> pd.DataFrame:
    """Sentetik grup için ortak DataFrame kurar (yapısal öznitelikler + efektif)."""
    s = pd.Series(pwds, dtype=str)
    has_lower = s.str.contains(r"[a-z]", regex=True).to_numpy()
    has_upper = s.str.contains(r"[A-Z]", regex=True).to_numpy()
    has_digit = s.str.contains(r"[0-9]", regex=True).to_numpy()
    has_symbol = s.str.contains(r"[^A-Za-z0-9]", regex=True).to_numpy()
    pool, raw_entropy = structural_pool_and_entropy(
        has_lower, has_upper, has_digit, has_symbol, lengths)
    return pd.DataFrame({
        "Kategori": pd.Categorical([category] * len(pwds), categories=CATEGORY_ORDER),
        "Uzunluk": lengths,
        "HavuzR": pool.astype(np.int16),
        "Ham_Entropi": raw_entropy.astype(np.float32),
        "Efektif_Bit": eff_bits.astype(np.float32),
        "Tahmin_Sayisi": np.asarray(guess, dtype=np.float64),
        "has_lower": has_lower, "has_upper": has_upper,
        "has_digit": has_digit, "has_symbol": has_symbol,
    })


# -----------------------------------------------------------------------------
# 5. Bilişsel yük ataması ve güvenlik eşiği
# -----------------------------------------------------------------------------

def assign_cognitive_load(df: pd.DataFrame, cfg: StudyConfig,
                          rng: np.random.Generator) -> pd.DataFrame:
    load = np.empty(len(df), dtype=np.float32)
    for cat, (lo, hi) in cfg.cognitive_load.items():
        mask = (df["Kategori"] == cat).to_numpy()
        load[mask] = rng.uniform(lo, hi, size=int(mask.sum()))
    df = df.copy()
    df["Bilissel_Yuk"] = load
    return df


def add_crack_time(df: pd.DataFrame, attacker: str = REFERENCE_ATTACKER) -> pd.DataFrame:
    df = df.copy()
    s = ATTACKER_PROFILES[attacker]
    df["Kirilma_Log10Yil"] = crack_time_years(
        df["Efektif_Bit"].to_numpy().astype(np.float64), s).astype(np.float32)
    return df


# -----------------------------------------------------------------------------
# 6. Betimsel istatistik ve çıkarımsal testler
# -----------------------------------------------------------------------------

def rockyou_corpus_table(df_leak: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    """RockYou tam-derlem betimsel istatistik tablosu (Tablo 1)."""
    n = len(df_leak)
    L = df_leak["Uzunluk"].to_numpy()
    comp = {
        "Yalnızca küçük harf": (df_leak["has_lower"] & ~df_leak["has_upper"]
                                 & ~df_leak["has_digit"] & ~df_leak["has_symbol"]),
        "Yalnızca rakam": (~df_leak["has_lower"] & ~df_leak["has_upper"]
                           & df_leak["has_digit"] & ~df_leak["has_symbol"]),
        "Harf + rakam": ((df_leak["has_lower"] | df_leak["has_upper"])
                         & df_leak["has_digit"] & ~df_leak["has_symbol"]),
        "Özel karakter içeren": df_leak["has_symbol"],
        "Büyük harf içeren": df_leak["has_upper"],
    }
    rows = [
        ("Geçerli parola sayısı", f"{n:,}"),
        ("Ortalama uzunluk (karakter)", f"{L.mean():.2f}"),
        ("Medyan uzunluk (karakter)", f"{int(np.median(L))}"),
        ("Uzunluk std. sapma", f"{L.std():.2f}"),
        ("En sık uzunluk (mod)", f"{int(np.bincount(L).argmax())}"),
        ("Ort. yapısal (ham) entropi (bit)", f"{df_leak['Ham_Entropi'].mean():.2f}"),
        ("Medyan efektif güvenlik (bit)", f"{np.median(df_leak['Efektif_Bit']):.2f}"),
    ]
    for name, mask in comp.items():
        rows.append((name + " (%)", f"{100*float(mask.mean()):.1f}"))
    return pd.DataFrame(rows, columns=["Ölçüt", "Değer"])


def effective_security_table(df: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    """Kategori bazlı efektif güvenlik özet tablosu (tam veri)."""
    recs = []
    for cat in CATEGORY_ORDER:
        sub = df[df["Kategori"] == cat]
        eb = sub["Efektif_Bit"].to_numpy().astype(np.float64)
        ct = sub["Kirilma_Log10Yil"].to_numpy().astype(np.float64)
        recs.append({
            "Strateji": cat,
            "n": f"{len(sub):,}",
            "Ort. uzunluk": f"{sub['Uzunluk'].mean():.1f}",
            "Ort. ham entropi (bit)": f"{sub['Ham_Entropi'].mean():.1f}",
            "Medyan efektif (bit)": f"{np.median(eb):.1f}",
            "Efektif IQR (bit)": f"{np.percentile(eb,25):.1f}–{np.percentile(eb,75):.1f}",
            "Medyan kırılma (log₁₀ yıl)": f"{np.median(ct):.1f}",
            "Eşik altı (%)": f"{100*float((ct < 0).mean()):.1f}",
        })
    return pd.DataFrame(recs)


def crack_time_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Strateji x saldırgan-donanımı medyan kırılma süresi matrisi (log10 yıl)."""
    recs = []
    for cat in CATEGORY_ORDER:
        eb = df.loc[df["Kategori"] == cat, "Efektif_Bit"].to_numpy().astype(np.float64)
        row = {"Strateji": cat}
        for prof, s in ATTACKER_PROFILES.items():
            med = float(np.median(crack_time_years(eb, s)))
            row[prof] = _humanize_log10_years(med)
        recs.append(row)
    return pd.DataFrame(recs)


def _humanize_log10_years(log10_years: float) -> str:
    """log10(yıl) değerini okunabilir süreye çevirir."""
    if log10_years < -6:
        return "anında"
    y = 10 ** log10_years
    if y < 1/365/24/3600*1e3:
        return "< 1 ms"
    if y < 1/365/24/3600:
        return f"{y*365*24*3600*1e3:.0f} ms"
    if y < 1/365/24:
        return f"{y*365*24*3600:.0f} sn"
    if y < 1/365:
        return f"{y*365*24:.0f} saat"
    if y < 1:
        return f"{y*365:.0f} gün"
    if log10_years < 6:
        return f"{y:,.0f} yıl"
    return f"10^{log10_years:.0f} yıl"


def inferential_tests(df: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    """Kruskal–Wallis + ikili Mann–Whitney U (Bonferroni) ve etki büyüklüğü.

    Çıkarımsal testler, p-değerlerini anlamlı tutmak için gruplardan sabit
    büyüklükte alt-örneklemle yürütülür; etki büyüklüğü (rank-biserial)
    vurgulanır (büyük n'de p ≈ 0 olacağından)."""
    from scipy import stats
    rng = np.random.default_rng(cfg.seed + 7)
    samples = {}
    for cat in CATEGORY_ORDER:
        eb = df.loc[df["Kategori"] == cat, "Efektif_Bit"].to_numpy()
        take = min(cfg.infer_n, eb.size)
        samples[cat] = rng.choice(eb, size=take, replace=False).astype(np.float64)

    H, p_kw = stats.kruskal(*samples.values())
    recs = [{"Karşılaştırma": "Kruskal–Wallis (tüm gruplar)",
             "İstatistik": f"H = {H:,.1f}",
             "p": _fmt_p(p_kw), "Etki (r)": "—"}]

    pairs = [(a, b) for i, a in enumerate(CATEGORY_ORDER) for b in CATEGORY_ORDER[i+1:]]
    m = len(pairs)
    for a, b in pairs:
        x, y = samples[a], samples[b]
        U, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        # rank-biserial korelasyon (etki büyüklüğü)
        r = 1 - (2 * U) / (len(x) * len(y))
        recs.append({
            "Karşılaştırma": f"{a} vs. {b}",
            "İstatistik": f"U = {U:,.0f}",
            "p": _fmt_p(min(p * m, 1.0)),   # Bonferroni
            "Etki (r)": f"{abs(r):.2f}",
        })
    return pd.DataFrame(recs)


def _fmt_p(p: float) -> str:
    return "< 1e-300" if p < 1e-300 else (f"< 0.001" if p < 1e-3 else f"{p:.3f}")


def _fmt_p(p: float) -> str:
    if p < 1e-300:
        return "< 1e-300"
    if p < 1e-3:
        return "< 0.001"
    return f"{p:.3f}"


# -----------------------------------------------------------------------------
# 7. Yayına hazır görselleştirme
# -----------------------------------------------------------------------------

def _init_style() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "figure.dpi": 120,
        "savefig.dpi": 320,
        "savefig.bbox": "tight",
    })


def _plot_sample(df: pd.DataFrame, cfg: StudyConfig, cols: Sequence[str]) -> pd.DataFrame:
    """Grup başına dengeli alt-örneklem (görsel yoğunluğu eşitlemek için)."""
    rng = np.random.default_rng(cfg.seed + 99)
    parts = []
    for cat in CATEGORY_ORDER:
        sub = df.loc[df["Kategori"] == cat, list(cols)]
        take = min(cfg.plot_n, len(sub))
        idx = rng.choice(len(sub), size=take, replace=False)
        parts.append(sub.iloc[idx])
    return pd.concat(parts, ignore_index=True)


def fig1_rockyou_corpus(df_leak: pd.DataFrame, cfg: StudyConfig) -> None:
    """Şekil 1 — RockYou tam-derlem betimlemesi (3 panel)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # (a) Uzunluk dağılımı
    L = df_leak["Uzunluk"].to_numpy()
    bins = np.arange(cfg.len_min, min(cfg.len_max, 25) + 2) - 0.5
    axes[0].hist(L[L <= 24], bins=bins, color=PALETTE[CAT_LEAKED],
                 edgecolor="white", linewidth=0.5)
    axes[0].axvline(L.mean(), color="black", ls="--", lw=1.3,
                    label=f"Ortalama = {L.mean():.1f}")
    axes[0].set(xlabel="Parola uzunluğu (karakter)", ylabel="Parola sayısı",
                title="(a) Uzunluk dağılımı")
    axes[0].legend()
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    # (b) Karakter bileşimi
    comp = {
        "Yalnızca\nküçük harf": (df_leak["has_lower"] & ~df_leak["has_upper"]
                                 & ~df_leak["has_digit"] & ~df_leak["has_symbol"]).mean(),
        "Yalnızca\nrakam": (~df_leak["has_lower"] & ~df_leak["has_upper"]
                            & df_leak["has_digit"] & ~df_leak["has_symbol"]).mean(),
        "Harf +\nrakam": ((df_leak["has_lower"] | df_leak["has_upper"])
                          & df_leak["has_digit"] & ~df_leak["has_symbol"]).mean(),
        "Büyük harf\niçeren": df_leak["has_upper"].mean(),
        "Özel karakter\niçeren": df_leak["has_symbol"].mean(),
    }
    ks = list(comp.keys()); vs = [100 * float(v) for v in comp.values()]
    bars = axes[1].bar(ks, vs, color=PALETTE[CAT_LEAKED], alpha=0.85,
                       edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vs):
        axes[1].text(b.get_x() + b.get_width()/2, v + 1, f"%{v:.0f}",
                     ha="center", va="bottom", fontsize=9)
    axes[1].set(ylabel="Derlem içindeki oran (%)", title="(b) Karakter bileşimi",
                ylim=(0, max(vs) * 1.18))
    axes[1].tick_params(axis="x", labelsize=8.5)

    # (c) Yapısal entropi dağılımı
    axes[2].hist(df_leak["Ham_Entropi"], bins=60, color=PALETTE[CAT_LEAKED],
                 alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[2].axvline(df_leak["Ham_Entropi"].mean(), color="black", ls="--", lw=1.3,
                    label=f"Ortalama = {df_leak['Ham_Entropi'].mean():.1f} bit")
    axes[2].set(xlabel="Yapısal (ham) entropi (bit)", ylabel="Parola sayısı",
                title="(c) Ham entropi dağılımı")
    axes[2].legend()
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    fig.suptitle("RockYou Derleminin Tam-Derlem Betimlemesi (n ≈ 14,3 milyon)",
                 fontsize=15, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "Fig1_RockYou_Derlem.png")
    plt.close(fig)


def fig2_effective_bits(df: pd.DataFrame, cfg: StudyConfig) -> None:
    """Şekil 2 — Stratejilere göre efektif güvenlik (bit) dağılımı (violin+box)."""
    import matplotlib.pyplot as plt
    samp = _plot_sample(df, cfg, ["Kategori", "Efektif_Bit"])
    data = [samp.loc[samp["Kategori"] == c, "Efektif_Bit"].to_numpy() for c in CATEGORY_ORDER]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    parts = ax.violinplot(data, showextrema=False, widths=0.85)
    for pc, cat in zip(parts["bodies"], CATEGORY_ORDER):
        pc.set_facecolor(PALETTE[cat]); pc.set_alpha(0.35); pc.set_edgecolor(PALETTE[cat])
    bp = ax.boxplot(data, widths=0.18, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.8))
    for patch, cat in zip(bp["boxes"], CATEGORY_ORDER):
        patch.set_facecolor(PALETTE[cat]); patch.set_alpha(0.9)

    ax.axhline(math.log2(ATTACKER_PROFILES[REFERENCE_ATTACKER] * SECONDS_PER_YEAR),
               color="black", ls=":", lw=1.6,
               label="1 yıl güvenlik eşiği (SHA-256 GPU)")
    ax.set_xticks(range(1, len(CATEGORY_ORDER) + 1))
    ax.set_xticklabels([c.replace(" (", "\n(") for c in CATEGORY_ORDER])
    ax.set(ylabel="Efektif güvenlik (bit,  log₂ tahmin sayısı)",
           title="Stratejilere Göre Efektif Güvenlik Dağılımı")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "Fig2_Efektif_Bit.png")
    plt.close(fig)


def fig3_guess_curve(df: pd.DataFrame, cfg: StudyConfig) -> None:
    """Şekil 3 — Tahmin-sayısı / kırılma kapsama eğrisi (log-x)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5.6))
    grid = np.logspace(0, 40, 400)  # 10^0 .. 10^40 tahmin
    for cat in CATEGORY_ORDER:
        eb = df.loc[df["Kategori"] == cat, "Efektif_Bit"].to_numpy().astype(np.float64)
        gvals = np.power(2.0, np.minimum(eb, 300))
        frac = np.searchsorted(np.sort(gvals), grid) / gvals.size
        ax.plot(grid, frac, color=PALETTE[cat], lw=2.4, label=cat)

    # Donanım bütçesi işaretleri (1 yıllık deneme sayısı)
    short = {"Çevrimiçi (kısıtlı)": "Çevrimiçi\n(kısıtlı)",
             "Çevrimiçi (kısıtsız)": "Çevrimiçi\n(kısıtsız)",
             "Çevrimdışı — bcrypt": "bcrypt",
             "Çevrimdışı — SHA-256 (GPU)": "SHA-256\n(GPU)",
             "Çevrimdışı — MD5 (küme)": "MD5\n(küme)"}
    for k, (prof, s) in enumerate(ATTACKER_PROFILES.items()):
        budget = s * SECONDS_PER_YEAR
        ax.axvline(budget, color="gray", ls=":", lw=1.0, alpha=0.7)
        ypos = 0.90 if k % 2 == 0 else 0.74
        ax.text(budget * 1.5, ypos, short[prof], fontsize=7.2, va="center",
                ha="left", color="dimgray",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
    ax.text(0.015, 0.90, "1 yıllık tahmin bütçeleri →", transform=ax.transAxes,
            fontsize=8, color="dimgray", style="italic")
    ax.set_xscale("log")
    ax.set(xlabel="Saldırganın tahmin bütçesi (deneme sayısı,  log ölçek)",
           ylabel="Kırılan parola oranı",
           title="Tahmin Bütçesine Göre Kümülatif Kırılma Kapsaması",
           ylim=(-0.02, 1.05), xlim=(1, 1e40))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "Fig3_Tahmin_Kapsama.png")
    plt.close(fig)


def fig4_cracktime_box(df: pd.DataFrame, cfg: StudyConfig) -> None:
    """Şekil 4 — Kırılma süresi varyansı (kutu grafiği, referans saldırgan)."""
    import matplotlib.pyplot as plt
    samp = _plot_sample(df, cfg, ["Kategori", "Kirilma_Log10Yil"])
    data = [samp.loc[samp["Kategori"] == c, "Kirilma_Log10Yil"].to_numpy()
            for c in CATEGORY_ORDER]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    bp = ax.boxplot(data, patch_artist=True, notch=True, showfliers=False,
                    medianprops=dict(color="black", lw=2))
    for patch, cat in zip(bp["boxes"], CATEGORY_ORDER):
        patch.set_facecolor(PALETTE[cat]); patch.set_alpha(0.75)
    ax.axhline(0, color="black", ls=":", lw=1.6, label="1 yıl güvenlik eşiği")
    ax.set_xticks(range(1, len(CATEGORY_ORDER) + 1))
    ax.set_xticklabels([c.replace(" (", "\n(") for c in CATEGORY_ORDER])
    ax.set(ylabel="Kırılma süresi (log₁₀ yıl)",
           title=f"Kırılma Süresi Varyansı — {REFERENCE_ATTACKER}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "Fig4_Kirilma_Kutu.png")
    plt.close(fig)


def fig5_tradeoff(df: pd.DataFrame, cfg: StudyConfig) -> None:
    """Şekil 5 — Güvenlik–kullanılabilirlik dengesi (efektif bit vs bilişsel yük)."""
    import matplotlib.pyplot as plt
    samp = _plot_sample(df, cfg, ["Kategori", "Efektif_Bit", "Bilissel_Yuk"])
    fig, ax = plt.subplots(figsize=(10, 6))
    thr = math.log2(ATTACKER_PROFILES[REFERENCE_ATTACKER] * SECONDS_PER_YEAR)
    for cat in CATEGORY_ORDER:
        sub = samp[samp["Kategori"] == cat]
        ax.scatter(sub["Bilissel_Yuk"], sub["Efektif_Bit"], s=8, alpha=0.25,
                   color=PALETTE[cat], edgecolors="none")
        ax.scatter(sub["Bilissel_Yuk"].mean(), sub["Efektif_Bit"].mean(),
                   s=260, marker="D", color=PALETTE[cat], edgecolors="black",
                   linewidths=1.4, zorder=5, label=cat)
    ax.axhspan(-5, thr, color="red", alpha=0.05)
    ax.axhline(thr, color="black", ls=":", lw=1.6)
    ax.text(9.7, thr + 1.5, "1 yıl eşiği", fontsize=9, ha="right")
    ax.annotate("İdeal bölge\n(düşük yük, yüksek güvenlik)", xy=(3.0, 70),
                fontsize=9, ha="center", color="#006644",
                bbox=dict(boxstyle="round", fc="#e6f5ee", ec="#009E73", alpha=0.8))
    ax.set(xlabel="Algılanan bilişsel yük (1: düşük — 10: yüksek)",
           ylabel="Efektif güvenlik (bit)",
           title="Güvenlik–Kullanılabilirlik Dengesi",
           xlim=(0.5, 10.5))
    ax.legend(loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "Fig5_Denge.png")
    plt.close(fig)


def fig6_heatmap(df: pd.DataFrame, cfg: StudyConfig) -> None:
    """Şekil 6 — Strateji x saldırgan medyan kırılma süresi ısı haritası."""
    import matplotlib.pyplot as plt
    mat = np.zeros((len(CATEGORY_ORDER), len(ATTACKER_PROFILES)))
    for i, cat in enumerate(CATEGORY_ORDER):
        eb = df.loc[df["Kategori"] == cat, "Efektif_Bit"].to_numpy().astype(np.float64)
        for j, (prof, s) in enumerate(ATTACKER_PROFILES.items()):
            mat[i, j] = np.median(crack_time_years(eb, s))
    disp = np.clip(mat, -6, 40)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    im = ax.imshow(disp, aspect="auto", cmap="RdYlGn", vmin=-6, vmax=40)
    ax.set_xticks(range(len(ATTACKER_PROFILES)))
    ax.set_xticklabels(list(ATTACKER_PROFILES.keys()), rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(CATEGORY_ORDER)))
    ax.set_yticklabels(CATEGORY_ORDER, fontsize=10)
    for i in range(len(CATEGORY_ORDER)):
        for j in range(len(ATTACKER_PROFILES)):
            txt = _humanize_log10_years(mat[i, j])
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="black", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Medyan kırılma süresi (log₁₀ yıl)")
    ax.set_title("Strateji × Saldırgan Donanımı: Medyan Kırılma Süresi")
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "Fig6_Isi_Haritasi.png")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 8. Orkestrasyon
# -----------------------------------------------------------------------------

def _save_table(dft: pd.DataFrame, path: Path) -> None:
    dft.to_csv(path, index=False, encoding="utf-8-sig")
    LOGGER.info("  tablo yazıldı: %s", path.name)


def run_study(cfg: StudyConfig) -> None:
    t_start = time.time()
    cfg.fig_dir.mkdir(parents=True, exist_ok=True)
    cfg.tbl_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    _init_style()

    # 1) Tam RockYou derlemi
    df_leak = load_rockyou_full(cfg)

    # 2) Sentetik kontrol grupları
    LOGGER.info("Sentetik kontrol grupları üretiliyor (n=%s/grup)...", f"{cfg.synth_n:,}")
    df_rule = generate_rule_based(cfg, rng)
    df_pass = generate_passphrases(cfg, rng)
    df_crypto = generate_crypto(cfg, rng)

    # 3) Birleştir, bilişsel yük ve kırılma süresi ekle
    df = pd.concat([df_leak, df_rule, df_pass, df_crypto], ignore_index=True)
    df = assign_cognitive_load(df, cfg, rng)
    df = add_crack_time(df, REFERENCE_ATTACKER)
    LOGGER.info("Toplam analiz veri seti: %s parola", f"{len(df):,}")

    # 4) Tablolar
    LOGGER.info("Tablolar hesaplanıyor...")
    _save_table(rockyou_corpus_table(df_leak, cfg), cfg.tbl_dir / "Tablo1_RockYou_Derlem.csv")
    _save_table(effective_security_table(df, cfg), cfg.tbl_dir / "Tablo3_Efektif_Guvenlik.csv")
    _save_table(crack_time_matrix(df), cfg.tbl_dir / "Tablo4_Kirilma_Matrisi.csv")
    _save_table(inferential_tests(df, cfg), cfg.tbl_dir / "Tablo5_Istatistik_Test.csv")

    # 5) Şekiller
    LOGGER.info("Şekiller üretiliyor...")
    fig1_rockyou_corpus(df_leak, cfg)
    fig2_effective_bits(df, cfg)
    fig3_guess_curve(df, cfg)
    fig4_cracktime_box(df, cfg)
    fig5_tradeoff(df, cfg)
    fig6_heatmap(df, cfg)

    LOGGER.info("TAMAMLANDI — toplam süre: %.1f sn", time.time() - t_start)
    LOGGER.info("Şekiller: %s | Tablolar: %s", cfg.fig_dir, cfg.tbl_dir)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Parola stratejilerinin tahmin-temelli efektif güvenlik analizi.")
    p.add_argument("--rockyou", type=Path, default=Path("rockyou.txt"),
                   help="RockYou düz metin dosyasının yolu.")
    p.add_argument("--outdir", type=Path, default=Path("."),
                   help="Şekil ve tabloların yazılacağı kök dizin.")
    p.add_argument("--synth-n", type=int, default=500_000,
                   help="Her sentetik grup için örneklem büyüklüğü.")
    p.add_argument("--seed", type=int, default=20240517, help="Rastgelelik tohumu.")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(asctime)s] %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    cfg = StudyConfig(rockyou_path=args.rockyou, out_dir=args.outdir,
                      synth_n=args.synth_n, seed=args.seed)
    run_study(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
