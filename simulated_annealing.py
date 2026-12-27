import numpy as np

# *********************************************************
# SIMULATED ANNEALING (BENZETİLMİŞ TAVLAMA) İLE 10 FİLM SEÇİMİ
# *********************************************************
# Aday havuzundan (100 film) 10 filmlik bir liste seçer.
# Hedefler: toplam puan ve benzersiz tür sayısı yüksek, toplam süre kısa olsun.
#
#   amaç = w_puan * puan + w_tur * tür - w_sure * süre


# *********************************************************
# 1. AMAÇ FONKSİYONU
# *********************************************************

def verileri_hazirla(aday_havuzu, film_sayisi):
    """Havuzdaki puan, süre ve tür bilgilerini hızlı hesap için diziye çevirir."""
    puanlar = aday_havuzu["hybrid_score"].to_numpy(dtype=float)
    sureler = aday_havuzu["runtime"].to_numpy(dtype=float)
    turler = aday_havuzu["genres"].str.get_dummies(sep="|").to_numpy()   # satır: film, sütun: tür (0/1)

    # 10 filmin toplam puanı ve toplam süresi en az ve en çok kaç olabilir?
    # Toplamları 0-1 arasına getirmek için kullanılır.
    puan_sirali = np.sort(puanlar)
    sure_sirali = np.sort(sureler)

    return {
        "puanlar": puanlar,
        "sureler": sureler,
        "turler": turler,
        "puan_min": puan_sirali[:film_sayisi].sum(),
        "puan_max": puan_sirali[-film_sayisi:].sum(),
        "sure_min": sure_sirali[:film_sayisi].sum(),
        "sure_max": sure_sirali[-film_sayisi:].sum()
    }


def min_max(toplam, en_kucuk, en_buyuk):
    """Toplamı 0-1 arasına getirir."""
    if en_buyuk == en_kucuk:
        return 0
    return (toplam - en_kucuk) / (en_buyuk - en_kucuk)


def amac_hesapla(liste, veri, w_puan, w_tur, w_sure):
    """Bir listenin ne kadar iyi olduğunu tek sayıyla verir (büyük olan daha iyi)."""
    puan = min_max(veri["puanlar"][liste].sum(), veri["puan_min"], veri["puan_max"])
    sure = min_max(veri["sureler"][liste].sum(), veri["sure_min"], veri["sure_max"])
    tur = veri["turler"][liste].any(axis=0).sum() / veri["turler"].shape[1]

    return w_puan * puan + w_tur * tur - w_sure * sure


# *********************************************************
# 2. SIMULATED ANNEALING
# *********************************************************

def simulated_annealing(aday_havuzu, film_sayisi=10,
                        w_puan=0.5, w_tur=0.3, w_sure=0.2,
                        baslangic_sicakligi=0.1, bitis_sicakligi=0.0005,
                        adim_sayisi=20000, seed=42):
    """
    Aday havuzundan amaç değeri en yüksek film_sayisi kadar filmi arar.
    Havuz, hybrid_score'a göre büyükten küçüğe sıralı olmalıdır.
    Döndürdükleri: seçilen filmler, listenin amaç değeri
    """
    rng = np.random.default_rng(seed)
    veri = verileri_hazirla(aday_havuzu, film_sayisi)

    # Başlangıç çözümü: havuzun ilk 10 filmi
    liste = np.arange(film_sayisi)
    disaridakiler = np.arange(film_sayisi, len(aday_havuzu))
    amac = amac_hesapla(liste, veri, w_puan, w_tur, w_sure)
    en_iyi_liste, en_iyi_amac = liste.copy(), amac

    # Sıcaklık her adımda bu oranla çarpılır ve sonunda bitis_sicakligi'na iner
    sicaklik = baslangic_sicakligi
    sogutma_orani = (bitis_sicakligi / baslangic_sicakligi) ** (1 / adim_sayisi)

    for _ in range(adim_sayisi):
        # Komşu çözüm: listeden rastgele bir film çıkar, yerine havuzdan bir film girer
        cikan = rng.integers(len(liste))
        giren = rng.integers(len(disaridakiler))
        liste[cikan], disaridakiler[giren] = disaridakiler[giren], liste[cikan]
        yeni_amac = amac_hesapla(liste, veri, w_puan, w_tur, w_sure)

        # Yeni liste daha iyiyse kabul edilir, kötüyse exp(fark / sıcaklık) olasılıkla kabul edilir
        fark = yeni_amac - amac
        if fark >= 0 or rng.random() < np.exp(fark / sicaklik):
            amac = yeni_amac
            if amac > en_iyi_amac:
                en_iyi_liste, en_iyi_amac = liste.copy(), amac
        else:
            # Kabul edilmedi: değişiklik geri alınır
            liste[cikan], disaridakiler[giren] = disaridakiler[giren], liste[cikan]

        # Sıcaklık düşürülür
        sicaklik *= sogutma_orani

    secilenler = aday_havuzu.iloc[np.sort(en_iyi_liste)].reset_index(drop=True)
    return secilenler, en_iyi_amac
