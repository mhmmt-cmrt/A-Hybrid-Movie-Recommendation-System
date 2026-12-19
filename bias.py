import pandas as pd
import matplotlib.pyplot as plt
from user_based_recommender import user_based_modelini_calistir, veriyi_oku

# Denenecek popülerlik ceza katsayıları (ara rapordaki liste)
bias_degerleri = [0.0, 0.2, 0.4, 0.6, 0.8]
hedef_kullanici = 25

sonuclar = []

for b in bias_degerleri:
    print(f"\n>>> bias = {b} için model çalıştırılıyor...")
    oneri_listesi, rmse = user_based_modelini_calistir(
        rasgele_kullanici=hedef_kullanici,
        bias=b
    )
    
    # Listede önerilen filmlerin ortalama tahmin puanı ve benzersiz film id'leri
    sonuclar.append({
        "bias": b,
        "rmse": round(float(rmse), 4),
        "oneri_sayisi": len(oneri_listesi),
        "ort_tahmin_puani": round(oneri_listesi["normalized_weighted_rating"].mean(), 4)
        if not oneri_listesi.empty else 0.0
    })

sonuc_df = pd.DataFrame(sonuclar)

print("\n*********************************************")
print(" POPÜLERLİK CEZASI (BIAS) - RMSE KARŞILAŞTIRMA")
print("***********************************************")
print(sonuc_df.to_string(index=False))

# Grafik çizimi
plt.figure(figsize=(8, 5))
plt.plot(sonuc_df["bias"], sonuc_df["rmse"], marker="o", linewidth=2, color="royalblue")
for _, row in sonuc_df.iterrows():
    plt.text(row["bias"], row["rmse"] + 0.005, f"{row['rmse']:.4f}", ha="center", fontsize=9)

plt.title(f"Popülerlik Ceza Katsayısına (λ) Göre RMSE Değişimi (userId={hedef_kullanici})")
plt.xlabel("Popülerlik Ceza Katsayısı (λ / bias)")
plt.ylabel("RMSE")
plt.xticks(bias_degerleri)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()
