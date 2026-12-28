#*********************************************************
# KORELASYON EŞİĞİ ANALİZİ (USER-BASED V2 VE ITEM-BASED V3)
#
# Modellerde komşu olmak için korelasyonun 0'dan büyük olması yetiyor. Burada "daha yüksek
# bir eşik koysak daha iyi olur mu?" sorusuna bakıyoruz.
#
# Sonuç: eşik yükseldikçe tahmin yapılabilen film azalıyor, hatada kayda değer bir düşüş
# olmuyor. Bu yüzden iki modelde de eşik kullanmadık.
#*********************************************************

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from evaluation_metrics import rmse_hesapla
from user_based_recommender_v2 import veriyi_oku, kullanici_bazli_train_test_ayir
from model_comparison import veriyi_hazirla, kullanici_benzerligi_hesapla

#*********************************************************
# 1. AYARLAR
#*********************************************************
# Denenecek eşikler. 0.7'de kapsam zaten çok düştüğü için daha yukarısına çıkmadık
esikler = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

# Diğer analizlerle aynı 1000 kullanıcı
kullanici_sayisi = 1000

# Modellerle aynı değerler
bias = 0.4
komsu_sayisi = 40
min_oy = 5              # user-based: tahmin için en az komşu oyu
aday_sayisi = 100       # user-based: bundan az film çıkarsa ortak film sınırı 10'dan 5'e iner


def cezayi_uygula(tahmin, veri):
    """Tahminden popülerlik cezasını düşer, iki modelde de aynı."""
    return np.clip(tahmin - bias * veri["populerlik"][veri["yeterli"]], 0.5, 5.0)


#*********************************************************
# 2. USER-BASED V2: HER EŞİK İÇİN TAHMİN
#*********************************************************
def user_based_tahminleri(veri, hedef):
    """
    Her eşik için film tahminlerini ve kaç komşu kullanıldığını döndürür.
    """
    # Komşular korelasyona göre sıralı olduğu için bir eşiği geçenler hep listenin başındaki
    # k kişi oluyor. Ağırlıkları bir kere hesaplayıp her eşikte ilk k satırı topluyoruz
    filmler = veri["yeterli"]
    izlenmemis = veri["matris"][hedef, filmler] == 0
    korelasyon, ortak_film = kullanici_benzerligi_hesapla(veri, hedef)
    sonuclar = {}

    for en_az_ortak_film in [10, 5]:
        havuz = np.where((korelasyon > 0) & (ortak_film > en_az_ortak_film))[0]
        havuz = havuz[np.argsort(-korelasyon[havuz], kind="stable")]

        # Her filmi puanlayanlar arasından en benzer 40 kişi
        puanlar = veri["matris"][np.ix_(havuz, filmler)].astype(float)
        secili = puanlar > 0
        secili &= np.cumsum(secili, axis=0) <= komsu_sayisi
        agirlik = korelasyon[havuz][:, None] * secili
        agirlikli_sapma = agirlik * (puanlar - veri["kullanici_ort"][havuz][:, None])

        for esik in esikler:
            if esik in sonuclar:
                continue

            k = (korelasyon[havuz] >= esik).sum()       # eşiği geçen komşu sayısı
            komsular = secili[:k].sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                tahmin = veri["kullanici_ort"][hedef] + (
                    agirlikli_sapma[:k].sum(axis=0) / agirlik[:k].sum(axis=0))
            # 5'ten az komşu kalan filme tahmin veremiyoruz, eşik yükselince kapsam bu yüzden düşüyor
            tahmin[komsular < min_oy] = np.nan

            # 100 aday film çıkmadıysa bu eşiği ortak film şartı 5 iken tekrar deniyoruz
            yeterli_aday = (~np.isnan(tahmin) & izlenmemis).sum() >= aday_sayisi
            if yeterli_aday or en_az_ortak_film == 5:
                sonuclar[esik] = (cezayi_uygula(tahmin, veri), komsular)

        if len(sonuclar) == len(esikler):
            break

    return sonuclar


#*********************************************************
# 3. ITEM-BASED V3: HER EŞİK İÇİN TAHMİN
#*********************************************************
def item_based_tahminleri(veri, hedef):
    """Her eşik için film tahminlerini ve kaç benzer film kullanıldığını döndürür."""
    filmler = veri["yeterli"]
    puanlar = veri["matris"][hedef, filmler]
    izlenen = puanlar > 0
    film_ort = veri["film_ort"][filmler]
    sapma = puanlar[izlenen] - film_ort[izlenen]

    # Kullanıcının puanladığı filmlerden, korelasyonu pozitif olan en benzer 40 tanesi
    benzerlik = np.maximum(veri["film_benzerligi"][:, izlenen], 0)
    if izlenen.sum() > komsu_sayisi:
        sinir = -np.partition(-benzerlik, komsu_sayisi - 1, axis=1)[:, [komsu_sayisi - 1]]
        benzerlik = np.where(benzerlik >= sinir, benzerlik, 0)

    sonuclar = {}
    for esik in esikler:
        # Eşiğin altında kalan benzerlikleri 0 yapınca hesaba katılmıyorlar
        agirlik = np.where(benzerlik >= esik, benzerlik, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            tahmin = film_ort + agirlik @ sapma / agirlik.sum(axis=1)
        sonuclar[esik] = (cezayi_uygula(tahmin, veri), (agirlik > 0).sum(axis=1))

    return sonuclar


#*********************************************************
# 4. EŞİK TABLOLARININ OLUŞTURULMASI
#*********************************************************
def esik_tablosu_olustur(gercek, tahminler, komsular):
    """
    Her eşik için kapsamı, film başına ortalama komşu sayısını ve RMSE'yi hesaplar.
    Kapsam, test filmlerinin yüzde kaçına tahmin yapılabildiğidir.
    """
    # Eşik yükselince geriye farklı ve daha az film kalıyor, RMSE'leri doğrudan kıyaslamak
    # doğru olmaz. rmse_esik_0 sütunu, aynı filmlerde eşik koymasaydık çıkacak hatayı veriyor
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


def modelleri_degerlendir(veri, test_puanlar, secilen_kullanicilar):
    """İki modeli aynı kullanıcılarda deneyip eşik tablolarını çıkarır."""
    modeller = {"User-based V2": user_based_tahminleri, "Item-based V3": item_based_tahminleri}
    test_gruplari = test_puanlar.groupby("userId")
    film_sirasi = veri["filmler"][veri["yeterli"]]

    gercek = []
    tahminler = {model: {esik: [] for esik in esikler} for model in modeller}
    komsular = {model: {esik: [] for esik in esikler} for model in modeller}

    for sira, user_id in enumerate(secilen_kullanicilar, start=1):
        if sira % 100 == 0:
            print(f"{sira}/{len(secilen_kullanicilar)} kullanıcı tamamlandı")

        if user_id not in test_gruplari.groups:
            continue

        test = test_gruplari.get_group(user_id)
        hedef = veri["kullanicilar"].get_loc(user_id)
        sutunlar = film_sirasi.get_indexer(test["movieId"])   # yeterli oyu yoksa -1
        gercek.append(test["rating"].to_numpy())

        for model, tahmin_fonksiyonu in modeller.items():
            for esik, (tahmin, komsu) in tahmin_fonksiyonu(veri, hedef).items():
                tahminler[model][esik].append(np.where(sutunlar >= 0, tahmin[sutunlar], np.nan))
                komsular[model][esik].append(np.where(sutunlar >= 0, komsu[sutunlar], 0))

    return {model: esik_tablosu_olustur(gercek, tahminler[model], komsular[model]) for model in modeller}


#*********************************************************
# 5. GRAFİĞİN ÇİZİLMESİ
#*********************************************************
def esik_grafigi_ciz(tablolar, dosya_adi="korelasyon_esigi.png"):
    """İki modelin hata ve kapsam grafiklerini çizer."""
    # IEEE şablonuna göre: tek sütun genişliği 3.5 inç, Times New Roman, 8 punto
    mavi, turuncu, yesil, mor = "#257de0", "#f47230", "#1b8a5a", "#7b3fb5"

    hatalar = pd.concat(tablolar.values())[["rmse", "rmse_esik_0"]]

    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8}):
        fig, eksenler = plt.subplots(3, 1, figsize=(3.5, 4.8), sharex=True)

        # (a) ve (b): eşikli modelin hatası ile aynı filmlerde eşik 0'ın hatası
        for ax, harf, (model, tablo) in zip(eksenler, "ab", tablolar.items()):
            ax.plot(tablo["esik"], tablo["rmse"], marker="o", markersize=4,
                    linewidth=1.5, color=mavi, label="Bu eşik kullanılırsa")
            ax.plot(tablo["esik"], tablo["rmse_esik_0"], marker="s", markersize=4,
                    linewidth=1.5, color=turuncu, label="Aynı filmlerde eşik 0")
            ax.set_title(f"({harf}) {model}: hata", loc="left")
            ax.set_ylabel("RMSE")
            ax.set_ylim(hatalar.min().min() - 0.03, hatalar.max().max() + 0.03)   # iki panel aynı ölçekte
            ax.legend(loc="upper left", facecolor="white", edgecolor="none", framealpha=1)

        # (c) Kapsam
        alt = eksenler[2]
        for (model, tablo), renk, isaret in zip(tablolar.items(), [yesil, mor], ["o", "s"]):
            alt.plot(tablo["esik"], tablo["kapsam_%"], marker=isaret, markersize=4,
                     linewidth=1.5, color=renk, label=model)
        alt.set_title("(c) Tahmin kapsamı", loc="left")
        alt.set_ylabel("Kapsam (%)")
        alt.set_ylim(0, 100)
        alt.set_xlabel("Korelasyon eşiği")
        alt.set_xticks(esikler)
        alt.legend(loc="lower left", facecolor="white", edgecolor="none", framealpha=1)

        for ax in eksenler:
            ax.grid(True, axis="y", linewidth=0.5, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)

        fig.align_ylabels()
        plt.tight_layout(pad=0.3, h_pad=0.8)
        plt.savefig(dosya_adi, dpi=600)     # baskı kalitesi
        print(f"\nGrafik kaydedildi: {dosya_adi}")


#*********************************************************
# 6. KOŞMA
#*********************************************************
if __name__ == "__main__":
    baslangic = time.time()
    print("Veri hazırlanıyor...")
    _, puanlar = veriyi_oku("dataset1m/movies.dat", "dataset1m/ratings.dat")
    train_puanlar, test_puanlar = kullanici_bazli_train_test_ayir(
        puanlar, train_orani=0.70, seed=42)
    veri = veriyi_hazirla(train_puanlar)

    # Tohum sabit, her çalıştırmada aynı kullanıcılar seçiliyor
    secilen_kullanicilar = np.random.default_rng(0).choice(
        puanlar["userId"].unique(), size=kullanici_sayisi, replace=False)

    tablolar = modelleri_degerlendir(veri, test_puanlar, secilen_kullanicilar)

    for model, tablo in tablolar.items():
        print("\n******************************************************")
        print(f" {model}: KORELASYON EŞİĞİ ({len(secilen_kullanicilar)} kullanıcı)")
        print("******************************************************")
        print(tablo.to_string(index=False))

    esik_grafigi_ciz(tablolar)
    print(f"Toplam süre: {time.time() - baslangic:.0f} saniye")
    plt.show()
