import contextlib
import io
import pandas as pd
import matplotlib.pyplot as plt
import user_based_recommender as v1
import user_based_recommender_v2 as v2
# Item-based modelde bias kullanılmadı, çünkü model ceza olmadan da az popüler filmler öneriyor; 


# Denenecek popülerlik ceza katsayıları (ara rapordaki liste)
bias_degerleri = [0.0, 0.2, 0.4, 0.6, 0.8]
hedef_kullanici = 25

modeller = {"v1": v1.user_based_modelini_calistir, "v2": v2.user_based_modelini_calistir_v2}

#*********************************************************
# 1. FİLMLERİN POPÜLERLİĞİ (TRAIN verisinde aldıkları oy sayısı)
#*********************************************************
# Modellerle aynı ayrım kullanılır (train_orani=0.70, seed=42)
_, puanlar = v2.veriyi_oku("dataset1m/movies.dat", "dataset1m/ratings.dat")
train_puanlar, _ = v2.kullanici_bazli_train_test_ayir(puanlar, train_orani=0.70, seed=42)
film_oy_sayilari = train_puanlar.groupby("movieId").size()

#*********************************************************
# 2. İKİ MODELİN HER BIAS DEĞERİYLE ÇALIŞTIRILMASI
#*********************************************************
sonuclar = []

for model_adi, model in modeller.items():
    for b in bias_degerleri:
        print(f">>> {model_adi}, bias = {b} çalıştırılıyor...")

        # Modellerin kendi uzun çıktıları gizlenir
        with contextlib.redirect_stdout(io.StringIO()):
                oneri_listesi, rmse, ndcg = model(
                rasgele_kullanici=hedef_kullanici,
                bias=b
        )

        # Popülerlik: önerilen filmlerin ortalama oy sayısı (düşük = daha az bilinen filmler)
        sonuclar.append({
            "model": model_adi,
            "bias": b,
            "rmse": round(float(rmse), 4),
            "ndcg@10": round(float(ndcg), 4),
            "ort_oy_sayisi": round(oneri_listesi["movieId"].map(film_oy_sayilari).mean(), 1),
            "oneri_sayisi": len(oneri_listesi)
        })

sonuc_df = pd.DataFrame(sonuclar)

print("\n******************************************************")
print(f" POPÜLERLİK CEZASI (BIAS) - V1 & V2 KARŞILAŞTIRMA (userId={hedef_kullanici})")
print("******************************************************")
print(sonuc_df.to_string(index=False))

#*********************************************************
# 3. GRAFİK (RMSE, NDCG@10 ve popülerlik)
#*********************************************************
# Şekil IEEE'nin tek sütun genişliğindedir (3.5 inç), rapora %100 boyutta eklenmelidir.
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})

fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.4), sharex=True)

cizgiler = {"v1": ("#f47230", "s"), "v2": ("#257de0", "o")}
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
