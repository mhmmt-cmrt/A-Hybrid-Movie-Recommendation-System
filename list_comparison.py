# *********************************************************
# LİSTE KARŞILAŞTIRMASI (TEK KULLANICI)
#
# Dört yöntemin aynı kullanıcıya önerdiği 10 filmi toplam puan, tür sayısı, toplam süre
# ve amaç değeri açısından karşılaştırır. 1000 kullanıcılık genel sonuç
# model_comparison.py'de, burası örnek bir kullanıcı için.
# *********************************************************

import io
import contextlib
import pandas as pd

print("Modeller çalıştırılıyor...")

# import edince hybrid_recommender.py baştan sona çalışıyor ve dört liste de oluşuyor.
# Onun yazdırdıklarını gizliyoruz, ekranda yalnızca karşılaştırma tablosu kalsın
with contextlib.redirect_stdout(io.StringIO()):
    from hybrid_recommender import (user_based_liste, item_based_liste, hybrid_list, hybrid_list_v2,
                              user_based_rmse, item_based_rmse, aday_havuzu, filmler,
                              rasgele_kullanici_id, sure_yolu, aday_havuzu_olustur)
from simulated_annealing import verileri_hazirla, min_max

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 500)

# *********************************************************
# DÖRT YÖNTEMİN 10 FİLMLİK LİSTELERİNİN KARŞILAŞTIRILMASI
# *********************************************************

film_sayisi = 10

# Amaç değerinin ağırlıkları. hybrid_recommender_v2 içinde değişirse burada da değişmeli
w_puan = 0.5
w_tur = 0.3
w_sure = 0.2

listeler = {
    "User-based V2": user_based_liste.head(film_sayisi),
    "Item-based V3": item_based_liste.head(film_sayisi),
    "Hibrit V1": hybrid_list,
    "Hibrit V2 (SA)": hybrid_list_v2
}

# V1 kendi içinde 0-1 arası puan kullanıyor, diğerleri 1-5 ölçeğinde. Olduğu gibi toplasaydık
# V1 haksız yere çok düşük çıkardı. Bu yüzden dört listeyi de aynı hibrit puanla ölçüyoruz.
# Havuz boyutunu liste kadar verince bütün ortak filmlerin hibrit puanı geliyor
hibrit_puanlar = aday_havuzu_olustur(
    user_df=user_based_liste,
    item_df=item_based_liste,
    rmse_user=user_based_rmse,
    rmse_item=item_based_rmse,
    havuz_boyutu=len(user_based_liste)
).set_index("movieId")["hybrid_score"]

# User-based'in puan veremediği filmlerde item-based puanını kullanıyoruz
item_puanlari = item_based_liste.set_index("movieId")["penalized_rating"]
film_puanlari = hibrit_puanlar.combine_first(item_puanlari)

# Süreler user-based, item-based ve V1 listelerinde yok, dosyadan movieId ile buluyoruz
film_turleri = filmler.set_index("movieId")["genres"]
film_sureleri = pd.read_csv(
    sure_yolu, sep="::", engine="python", encoding="utf-8").set_index("movieId")["runtime"]

# Min-max sınırlarını SA'nın kullandığı 100 filmlik havuzdan alıyoruz, amaç değerleri aynı ölçekte olsun
veri = verileri_hazirla(aday_havuzu, film_sayisi)
havuzdaki_tur_sayisi = veri["turler"].shape[1]


def listeyi_degerlendir(liste):
    """Bir listenin toplam puanını, tür sayısını, süresini ve amaç değerini hesaplar."""
    film_idleri = liste["movieId"].astype(int)
    toplam_puan = film_puanlari.loc[film_idleri].sum()
    benzersiz_tur = len(set("|".join(film_turleri.loc[film_idleri]).split("|")))
    toplam_sure = film_sureleri.loc[film_idleri].sum()

    # simulated_annealing.py'deki formülün aynısı. SA bu değeri büyütmeye çalıştığı için
    # V2'nin burada en yüksek çıkması beklenen bir sonuç
    amac_degeri = (
        w_puan * min_max(toplam_puan, veri["puan_min"], veri["puan_max"]) +
        w_tur * benzersiz_tur / havuzdaki_tur_sayisi -
        w_sure * min_max(toplam_sure, veri["sure_min"], veri["sure_max"])
    )

    return {
        "Toplam Puan": round(toplam_puan, 2),
        "Benzersiz Tür": benzersiz_tur,
        "Toplam Süre (dk)": int(toplam_sure),
        "Amaç Değeri": round(amac_degeri, 4)
    }


karsilastirma = pd.DataFrame([
    {"Yöntem": yontem, **listeyi_degerlendir(liste)} for yontem, liste in listeler.items()
])

print("\n***************************************************************")
print(f" KULLANICI {rasgele_kullanici_id}: 10 FİLMLİK LİSTELERİN KARŞILAŞTIRILMASI ")
print("***************************************************************\n")
print(karsilastirma.to_string(index=False))

# Yalnızca item-based puanı olan film varsa tablonun altında belirtiyoruz
for yontem, liste in listeler.items():
    eksik = (~liste["movieId"].isin(hibrit_puanlar.index)).sum()
    if eksik > 0:
        print(f"\nNot: {yontem} listesindeki {eksik} filmin user-based puanı yok, item-based puanı kullanıldı.")
