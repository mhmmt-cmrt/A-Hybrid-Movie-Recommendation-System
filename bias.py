import pandas as pd
import matplotlib.pyplot as plt
from user_based_recommender import user_based_modelini_calistir, veriyi_oku

# Denenecek popülerlik ceza katsayıları (ara rapordaki liste)
bias_degerleri = [0.0, 0.2, 0.4, 0.6, 0.8]
hedef_kullanici = 25

sonuclar = []

for b in bias_degerleri:
    print(f"\n>>> bias = {b} için model çalıştırılıyor...")
    oneri_listesi, rmse, ndcg = user_based_modelini_calistir(
        rasgele_kullanici=hedef_kullanici,
        bias=b
    )
    
    # Listede önerilen filmlerin ortalama tahmin puanı ve metrikler
    sonuclar.append({
        "bias": b,
        "rmse": round(float(rmse), 4),
        "ndcg@10": round(float(ndcg), 4),
        "oneri_sayisi": len(oneri_listesi),
        "ort_tahmin_puani": round(oneri_listesi["normalized_weighted_rating"].mean(), 4)
        if not oneri_listesi.empty else 0.0
    })

sonuc_df = pd.DataFrame(sonuclar)

print("\n******************************************************")
print(" POPÜLERLİK CEZASI (BIAS) - RMSE & NDCG@10 KARŞILAŞTIRMA")
print("******************************************************")
print(sonuc_df.to_string(index=False))

# Yan yana 2 grafik (RMSE ve NDCG@10)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(sonuc_df["bias"], sonuc_df["rmse"], marker="o", linewidth=2, color="royalblue")
for _, row in sonuc_df.iterrows():
    axes[0].text(row["bias"], row["rmse"] + 0.005, f"{row['rmse']:.4f}", ha="center", fontsize=9)
axes[0].set_title(f"Bias (λ) Değerine Göre RMSE (userId={hedef_kullanici})")
axes[0].set_xlabel("Popülerlik Ceza Katsayısı (λ / bias)")
axes[0].set_ylabel("RMSE")
axes[0].set_xticks(bias_degerleri)
axes[0].grid(True, linestyle="--", alpha=0.6)

axes[1].plot(sonuc_df["bias"], sonuc_df["ndcg@10"], marker="s", linewidth=2, color="seagreen")
for _, row in sonuc_df.iterrows():
    axes[1].text(row["bias"], row["ndcg@10"] + 0.005, f"{row['ndcg@10']:.4f}", ha="center", fontsize=9)
axes[1].set_title(f"Bias (λ) Değerine Göre NDCG@10 (userId={hedef_kullanici})")
axes[1].set_xlabel("Popülerlik Ceza Katsayısı (λ / bias)")
axes[1].set_ylabel("NDCG@10")
axes[1].set_xticks(bias_degerleri)
axes[1].grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.show()
