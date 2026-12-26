#*********************************************************
# KORELASYON EŞİĞİ ANALİZİ
#
# user_based_recommender_v2 modelinde komşu olmak için korelasyonun
# 0'dan büyük olması yeterlidir. Bu dosya, eşik yükseltilirse kapsamın,
# komşu sayısının ve hatanın (RMSE) nasıl değiştiğini ölçer.
#*********************************************************

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from evaluation_metrics import rmse_hesapla
from user_based_recommender_v2 import veriyi_oku, kullanici_bazli_train_test_ayir
from user_based_recommender_v2 import normalize_populerlik

#*********************************************************
# 1. AYARLAR
#*********************************************************
# Denenecek eşikler. 
esikler = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

# Rastgele seçilecek kullanıcı sayısı (azaltılırsa daha hızlı biter)
kullanici_sayisi = 1000

# user_based_recommender_v2 ile aynı değerler
bias = 0.4
komsu_sayisi = 40
min_oy = 5
oy_siniri = 50
min_degerlendirme = 100
aday_sayisi = 100


#*********************************************************
# 2. VERİNİN HAZIRLANMASI
#*********************************************************
def veriyi_hazirla(train_puanlar):
    """
    Hesapların hızlı olması için TRAIN puanlarını numpy matrisine çevirir.
    Satırlar kullanıcı, sütunlar film; 0 = puan verilmemiş.
    """
    tablo = train_puanlar.pivot(index="userId", columns="movieId", values="rating")

    populerlik = normalize_populerlik(
        train_puanlar.groupby("movieId").size().reset_index(name="popularite")
    ).set_index("movieId")["normalized_pop"]

    return {
        "matris": tablo.fillna(0).to_numpy(),
        "kullanicilar": tablo.index,
        "filmler": tablo.columns,
        "ortalamalar": tablo.mean(axis=1).to_numpy(),
        "film_oylari": tablo.notna().sum().to_numpy(),
        "populerlik": populerlik.reindex(tablo.columns).to_numpy()
    }


#*********************************************************
# 3. KORELASYON HESABI
#*********************************************************
def korelasyon_hesapla(veri, hedef):
    """
    Hedefin diğer bütün kullanıcılarla Pearson korelasyonunu ve ortak film sayısını
    hesaplar. Yalnızca iki kullanıcının da puanladığı ortak filmler kullanılır.
    """
    matris = veri["matris"]
    filmler = (matris[hedef] > 0) & (veri["film_oylari"] >= min_degerlendirme)

    x = matris[:, filmler]          # diğer kullanıcıların puanları
    y = matris[hedef, filmler]      # hedefin puanları
    ortak = x > 0
    n = ortak.sum(axis=1)

    toplam_x, toplam_y = x.sum(axis=1), ortak @ y

    with np.errstate(invalid="ignore", divide="ignore"):
        kovaryans = x @ y - toplam_x * toplam_y / n
        varyans_x = (x ** 2).sum(axis=1) - toplam_x ** 2 / n
        varyans_y = ortak @ (y ** 2) - toplam_y ** 2 / n
        korelasyon = kovaryans / np.sqrt(varyans_x * varyans_y)

    # Ortak filmlerin hepsine aynı puan verilmişse korelasyon tanımsızdır
    korelasyon[(n < 2) | (varyans_x < 1e-9) | (varyans_y < 1e-9)] = np.nan
    korelasyon[hedef] = np.nan      # kullanıcı kendisinin komşusu olamaz

    return korelasyon, n


#*********************************************************
# 4. VERİLEN EŞİKLE PUAN TAHMİNİ
#*********************************************************
def esikle_tahmin_et(veri, hedef, korelasyon, ortak_film, esik):
    """
    user_based_recommender_v2 ile aynı tahmini yapar; tek fark korelasyon eşiğidir.
    Döndürdükleri: her film için tahmin (yapılamıyorsa NaN) ve kullanılan komşu sayısı
    """
    matris = veri["matris"]
    yeterli = korelasyon > 0 if esik == 0 else korelasyon >= esik

    for en_az_ortak_film in [10, 5]:
        havuz = np.where(yeterli & (ortak_film > en_az_ortak_film))[0]
        havuz = havuz[np.argsort(-korelasyon[havuz], kind="stable")]

        # Her filmde, filmi puanlayanların en benzer ilk 40'ı
        puanlar = matris[havuz]
        secili = puanlar > 0
        secili &= np.cumsum(secili, axis=0) <= komsu_sayisi

        agirlik = korelasyon[havuz][:, None] * secili
        sapma = puanlar - veri["ortalamalar"][havuz][:, None]

        with np.errstate(invalid="ignore", divide="ignore"):
            tahmin = veri["ortalamalar"][hedef] + (
                (agirlik * sapma).sum(axis=0) / agirlik.sum(axis=0))

        komsular = secili.sum(axis=0)
        tahmin[(komsular < min_oy) | (veri["film_oylari"] <= oy_siniri)] = np.nan

        if (~np.isnan(tahmin) & (matris[hedef] == 0)).sum() >= aday_sayisi:
            break

    # Popülerlik cezası (v2'deki gibi)
    tahmin = np.clip(tahmin - veri["populerlik"] * bias, 0.5, 5.0)
    return tahmin, komsular


#*********************************************************
# 5. EŞİK TABLOSUNUN OLUŞTURULMASI
#*********************************************************
def esik_tablosu_olustur(train_puanlar, test_puanlar, secilen_kullanicilar):
    """
    Her eşik için kapsam, film başına ortalama komşu ve RMSE hesaplar.

    Eşik yükseldikçe tahmin yapılabilen filmler azalır. RMSE'lerin adil
    karşılaştırılması için "rmse_esik_0" sütunu, o satırdaki eşiğin tahmin
    edebildiği AYNI filmlerde eşik 0'ın yaptığı hatayı gösterir.
    """
    veri = veriyi_hazirla(train_puanlar)
    test_gruplari = test_puanlar.groupby("userId")

    gercek = []
    tahminler = {esik: [] for esik in esikler}
    komsular = {esik: [] for esik in esikler}

    for sira, user_id in enumerate(secilen_kullanicilar, start=1):
        if sira % 100 == 0:
            print(f"{sira}/{len(secilen_kullanicilar)} kullanıcı tamamlandı")

        if user_id not in test_gruplari.groups:
            continue

        test = test_gruplari.get_group(user_id)
        hedef = veri["kullanicilar"].get_loc(user_id)
        sutunlar = veri["filmler"].get_indexer(test["movieId"])   # TRAIN'de yoksa -1
        korelasyon, ortak_film = korelasyon_hesapla(veri, hedef)

        gercek.append(test["rating"].to_numpy())
        for esik in esikler:
            tahmin, komsu = esikle_tahmin_et(veri, hedef, korelasyon, ortak_film, esik)
            tahminler[esik].append(np.where(sutunlar >= 0, tahmin[sutunlar], np.nan))
            komsular[esik].append(np.where(sutunlar >= 0, komsu[sutunlar], 0))

    gercek = np.concatenate(gercek)
    temel = np.concatenate(tahminler[esikler[0]])

    satirlar = []
    for esik in esikler:
        tahmin = np.concatenate(tahminler[esik])
        komsu = np.concatenate(komsular[esik])
        var = ~np.isnan(tahmin)
        ortak = var & ~np.isnan(temel)      # iki eşiğin de tahmin edebildiği filmler

        satirlar.append({
            "esik": esik,
            "kapsam_%": round(var.mean() * 100, 1),
            "ort_komsu": round(komsu[var].mean(), 1) if var.any() else 0.0,
            "rmse": round(rmse_hesapla(gercek[ortak], tahmin[ortak]), 4) if ortak.any() else np.nan,
            "rmse_esik_0": round(rmse_hesapla(gercek[ortak], temel[ortak]), 4) if ortak.any() else np.nan
        })

    return pd.DataFrame(satirlar)


#*********************************************************
# 6. GRAFİKLERİN ÇİZİLMESİ
#*********************************************************
def esik_grafigi_ciz(tablo, dosya_adi="korelasyon_esigi.png"):
    """
    Şekil, IEEE formatındaki tek sütunun genişliğinde (3.5 inç) çizilir.
    Rapora %100 boyutta eklenmelidir; küçültülmezse yazılar 8 punto kalır.
    """
    mavi, turuncu, gri = "#257de0", "#f47230", "#52514e"

    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8}):
        fig, (ust, alt) = plt.subplots(2, 1, figsize=(3.5, 3.3), sharex=True,
                                       gridspec_kw={"height_ratios": [1.25, 1]})

        # (a) Hata: eşikli model ile eşik 0, aynı filmler üzerinde
        ust.plot(tablo["esik"], tablo["rmse"], marker="o", markersize=4,
                 linewidth=1.5, color=mavi, label="Bu eşik kullanılırsa")
        ust.plot(tablo["esik"], tablo["rmse_esik_0"], marker="s", markersize=4,
                 linewidth=1.5, color=turuncu, label="Aynı filmlerde eşik 0")
        ust.set_title("(a) Hata", loc="left")
        ust.set_ylabel("RMSE")
        ust.legend(loc="upper left", facecolor="white", edgecolor="none", framealpha=1)

        # (b) Kapsam
        alt.plot(tablo["esik"], tablo["kapsam_%"], marker="o", markersize=4,
                 linewidth=1.5, color=mavi)
        for _, satir in tablo.iterrows():
            alt.annotate(f"{satir['kapsam_%']:.0f}", (satir["esik"], satir["kapsam_%"]),
                         textcoords="offset points", xytext=(2, 5),
                         ha="left", color=gri)
        alt.set_title("(b) Tahmin kapsamı", loc="left")
        alt.set_ylabel("Kapsam (%)")
        alt.set_ylim(0, 120)
        alt.set_yticks([0, 50, 100])
        alt.set_xlabel("Korelasyon eşiği")
        alt.set_xticks(esikler)

        for ax in (ust, alt):
            ax.grid(True, axis="y", linewidth=0.5, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)

        fig.align_ylabels()
        plt.tight_layout(pad=0.3, h_pad=0.8)
        plt.savefig(dosya_adi, dpi=600)     # baskı kalitesi
        print(f"\nGrafik kaydedildi: {dosya_adi}")
        plt.show()


#*********************************************************
# 7. KOŞMA
#*********************************************************
if __name__ == "__main__":
    _, puanlar = veriyi_oku("dataset1m/movies.dat", "dataset1m/ratings.dat")
    train_puanlar, test_puanlar = kullanici_bazli_train_test_ayir(
        puanlar, train_orani=0.70, seed=42)

    # Tek bir kullanıcı için: secilen_kullanicilar = [25]
    secilen_kullanicilar = np.random.default_rng(0).choice(
        puanlar["userId"].unique(), size=kullanici_sayisi, replace=False)

    tablo = esik_tablosu_olustur(train_puanlar, test_puanlar, secilen_kullanicilar)

    print("\n******************************************************")
    print(f" KORELASYON EŞİĞİ KARŞILAŞTIRMASI ({len(secilen_kullanicilar)} kullanıcı)")
    print("******************************************************")
    print(tablo.to_string(index=False))

    esik_grafigi_ciz(tablo)
