#*********************************************************
# POPÜLERLİK CEZASI (BIAS) ANALİZİ
#
# Popülerlik cezasının katsayısını (bias) değiştirince ne olduğunu ölçer:
#
#   cezalı tahmin = tahmin - bias * popülerlik
#
# Katsayı büyüdükçe daha az bilinen filmler önerilir ama tahmin hatası artabilir.
# User-based v2 ve item-based v3'ü 1000 kullanıcıda deniyoruz.
#*********************************************************

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from evaluation_metrics import rmse_hesapla, ndcg_hesapla
from model_comparison import (veriyi_oku, kullanici_bazli_train_test_ayir, veriyi_hazirla,
                              kullanici_benzerligi_hesapla, resnick_tahmini,
                              item_based_tahmini, en_iyiler)

# Ara raporda planladığımız değerler. 0.0 cezasız durum, diğerlerini onunla kıyaslıyoruz
bias_degerleri = [0.0, 0.2, 0.4, 0.6, 0.8]
kullanici_sayisi = 1000

#*********************************************************
# 1. VERİNİN HAZIRLANMASI
#*********************************************************
# Modellerle aynı train-test ayrımı
print("Veri hazırlanıyor...")
_, puanlar = veriyi_oku("dataset1m/movies.dat", "dataset1m/ratings.dat")
train_puanlar, test_puanlar = kullanici_bazli_train_test_ayir(puanlar, train_orani=0.70, seed=42)
veri = veriyi_hazirla(train_puanlar)
test_gruplari = test_puanlar.groupby("userId")

# Tohum sabit, model_comparison.py ile aynı 1000 kullanıcı seçiliyor
secilen_kullanicilar = np.random.default_rng(0).choice(
    puanlar["userId"].unique(), size=kullanici_sayisi, replace=False)

#*********************************************************
# 2. HER BIAS DEĞERİNİN DENENMESİ
#*********************************************************
# Her model ve bias değeri için gerçek puanları, tahminleri, NDCG'yi ve önerilen
# filmlerin ortalama oyunu burada biriktiriyoruz
modeller = ["UB v2", "IB v3"]
kayitlar = {(m, b): {"gercek": [], "tahmin": [], "ndcg": [], "oy": []}
            for m in modeller for b in bias_degerleri}

for sira, user_id in enumerate(secilen_kullanicilar, start=1):
    if sira % 200 == 0:
        print(f"{sira}/{len(secilen_kullanicilar)} kullanıcı tamamlandı")

    hedef = veri["kullanicilar"].get_loc(user_id)
    if user_id not in test_gruplari.groups or \
            (veri["matris"][hedef, veri["yeterli"]] > 0).sum() == 0:
        continue

    # Tahminleri cezasız olarak bir kere hesaplamak yetiyor, bias değerlerini sonra uyguluyoruz
    korelasyon, ortak_film = kullanici_benzerligi_hesapla(veri, hedef)
    ub, _ = resnick_tahmini(veri, hedef, korelasyon, ortak_film)
    ib = item_based_tahmini(veri, hedef)

    # İki modelin de tahmin edebildiği test filmleri, karşılaştırma adil olsun diye
    test = test_gruplari.get_group(user_id)
    sutun = veri["filmler"].get_indexer(test["movieId"])
    gercek = test["rating"].to_numpy(dtype=float)[sutun >= 0]
    sutun = sutun[sutun >= 0]
    var = ~np.isnan(ub[sutun]) & ~np.isnan(ib[sutun])
    gercek, test_filmleri = gercek[var], sutun[var]
    izlenmemis = veri["matris"][hedef] == 0

    for model_adi, cezasiz in [("UB v2", ub), ("IB v3", ib)]:
        for b in bias_degerleri:
            kayit = kayitlar[(model_adi, b)]
            cezali = cezasiz - b * veri["populerlik"]
            tahmin = np.clip(cezali[test_filmleri], 0.5, 5.0)

            kayit["gercek"].append(gercek)
            kayit["tahmin"].append(tahmin)
            if len(gercek) >= 10:       # sıralama ölçütü için en az 10 film
                kayit["ndcg"].append(ndcg_hesapla(gercek, tahmin, k=10))

            # User-based önce kırpıp sonra sıralıyor, item-based önce sıralıyor. Modellerdeki gibi bıraktık
            skor = np.clip(cezali, 0.5, 5.0) if model_adi == "UB v2" else cezali
            oneriler = en_iyiler(skor, izlenmemis)
            if len(oneriler) > 0:
                kayit["oy"].append(veri["film_oylari"][oneriler].mean())

# RMSE bütün test puanları üzerinden, NDCG ve ortalama oy kullanıcıların ortalaması
sonuc_df = pd.DataFrame([{
    "model": model_adi,
    "bias": b,
    "rmse": round(rmse_hesapla(np.concatenate(k["gercek"]), np.concatenate(k["tahmin"])), 4),
    "ndcg@10": round(float(np.mean(k["ndcg"])), 4),
    "ort_oy_sayisi": round(float(np.mean(k["oy"])), 1)
} for (model_adi, b), k in kayitlar.items()])

print("\n******************************************************")
print(f" POPÜLERLİK CEZASI (BIAS) ANALİZİ ({len(secilen_kullanicilar)} kullanıcı)")
print("******************************************************")
print(sonuc_df.to_string(index=False))

#*********************************************************
# 3. GRAFİK (RMSE, NDCG@10 ve popülerlik)
#*********************************************************
# Grafik IEEE şablonuna göre: tek sütun genişliği 3.5 inç, Times New Roman, 8 punto
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})

fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.4), sharex=True)

cizgiler = {"UB v2": ("#257de0", "o"), "IB v3": ("#f47230", "^")}
paneller = [
    ("rmse", "(a) Hata (düşük olan iyi)", "RMSE"),
    ("ndcg@10", "(b) Sıralama başarısı (yüksek olan iyi)", "NDCG@10"),
    ("ort_oy_sayisi", "(c) Önerilen filmlerin popülerliği", "Ortalama oy")
]

for ax, (sutun, baslik, eksen) in zip(axes, paneller):
    for model_adi, (renk, isaret) in cizgiler.items():
        veri = sonuc_df[sonuc_df["model"] == model_adi]
        ax.plot(veri["bias"], veri[sutun], marker=isaret, markersize=4,
                linewidth=1.5, color=renk, label=model_adi)
    ax.set_title(baslik, loc="left")
    ax.set_ylabel(eksen)
    ax.margins(y=0.15)
    ax.grid(True, axis="y", linewidth=0.5, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

axes[2].set_ylim(bottom=0)
axes[2].set_xlabel("Popülerlik ceza katsayısı (bias)")
axes[2].set_xticks(bias_degerleri)

fig.align_ylabels()
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
plt.tight_layout(pad=0.3, h_pad=0.8, rect=(0, 0, 1, 0.95))
plt.savefig("bias.png", dpi=600)
print("\nGrafik kaydedildi: bias.png")
plt.show()
