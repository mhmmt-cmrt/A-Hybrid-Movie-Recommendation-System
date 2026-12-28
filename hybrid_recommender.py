# *********************************************************
# HİBRİT MODEL
#
# User-based ve item-based modellerin sonuçlarını birleştirir. İki sürümü var:
#   V1: iki modelin ilk 10 filmini birleştirir, sonuna 2 niş film ekler
#   V2: iki modelin ortak filmlerinden 100 filmlik havuz kurar, SA bu havuzdan 10 film seçer
# *********************************************************

import pandas as pd
import numpy as np
import io
import contextlib
from collections import defaultdict
from sklearn.preprocessing import MinMaxScaler
from item_based_recommender_v3 import item_based_modelini_calistir_v3
from user_based_recommender_v2 import user_based_modelini_calistir_v2, veriyi_oku
from niche_recommender import nis_filmleri_bul
from simulated_annealing import simulated_annealing


pd.set_option('display.max_columns', None)
pd.set_option('display.width', 500)

film_yolu="dataset1m/movies.dat"
puan_yolu="dataset1m/ratings.dat"
sure_yolu="dataset1m/durations.dat"

filmler, puanlar = veriyi_oku(film_yolu, puan_yolu)
rasgele_kullanici_id = 25

# *********************************************************
# User Based ve Item Based modellerini Çalıştır
# *********************************************************
print(" User-Based ve Item-Based modellerden listeler alınıyor\n")

# Modeller çalışırken yüzlerce satır yazdırıyor, burada o çıktıları gizliyoruz.
# Modeller bütün film tahminlerini puana göre sıralı olarak döndürüyor
with contextlib.redirect_stdout(io.StringIO()):
    user_based_liste, user_based_rmse, user_based_ndcg, user_based_mae, user_based_ap  = user_based_modelini_calistir_v2(hedef_kullanici = rasgele_kullanici_id )
    item_based_liste, item_based_rmse,item_based_ndcg,item_based_mae, item_based_ap = item_based_modelini_calistir_v3(hedef_kullanici= rasgele_kullanici_id)


# V1 yalnızca bu ilk 10 filmleri kullanıyor. V2 ise listelerin tamamını kullanacak
user_based_liste_10 = user_based_liste.head(10)
item_based_liste_10 = item_based_liste.head(10)

print("**************************************")
print(" ITEM-BASED ÖNERİLER ")
print("************************************")
print(item_based_liste.head(10))
print("\n************************************")
print("ITEM-BASED RMSE: ", round(item_based_rmse, 4))
print("ITEM-BASED NDCG: ", round(item_based_ndcg,4))
print("ITEM-BASED MAE:",   round(item_based_mae,4))
print("ITEM-BASED AP@10:", round(item_based_ap,4))
print("************************************")


print("************************************")
print(" USER-BASED ÖNERİLER ")
print("************************************")
print(user_based_liste.head(10))
print("\n************************************")
print("USER-BASED RMSE: ", round(user_based_rmse, 4))
print("USER-BASED NDCG: ", round(user_based_ndcg, 4))
print("USER-BASED MAE: ",  round(user_based_mae, 4))
print("USER-BASED AP@10: ",round(user_based_ap, 4))
print("************************************")



# *********************************************************
# HYBRİD MODELLER
# *********************************************************

def hybrid_recommender(user_df, item_df, 
                     rmse_user, rmse_item,
                     user_id_col='movieId',
                     user_score_col='penalized_rating',
                     item_id_col='movieId',
                     item_score_col='penalized_rating',
                     top_n=10):
    """
    V1: iki modelin ilk 10 filmini birleştirip en yüksek puanlı 10 filmi döndürür.

      hibrit puan = w_u * user-based puanı + w_i * item-based puanı

    Puanlar önce 0-1 arasına getirilir. Film bir listede yoksa o modelden 0 alır.
    """
    # 1. Ağırlıklar RMSE'nin tersiyle orantılı, yani hatası düşük olan modelin sözü daha çok geçiyor.
    # Toplama bölünce ikisinin toplamı 1 oluyor. RMSE'ler hedef kullanıcının test verisinden geliyor
    w_u = 1 / rmse_user
    w_i = 1 / rmse_item
    total = w_u + w_i
    w_u /= total
    w_i /= total

    print("w_u : ",w_u)
    print("w_i : ",w_i)
    
    scores = defaultdict(float)
    
    # 2. User-based puanlarını 0-1 arasına getir (listenin en yükseği 1, en düşüğü 0)
    # ve ağırlığıyla çarpıp filmin toplam puanına ekle
    user_scores = user_df[[user_id_col, user_score_col]].copy()
    user_scores[user_score_col] = MinMaxScaler().fit_transform(
        user_scores[[user_score_col]]
    )
    
    for _, row in user_scores.iterrows():
        movie = row[user_id_col]
        score = row[user_score_col]
        scores[movie] += w_u * score
    
    # 3. Aynısını item-based için yap. Film iki listede de varsa puanları toplanmış oluyor,
    # bu yüzden ortak filmler öne geçiyor
    item_scores = item_df[[item_id_col, item_score_col]].copy()
    item_scores[item_score_col] = MinMaxScaler().fit_transform(
        item_scores[[item_score_col]]
    )
    
    for _, row in item_scores.iterrows():
        movie = row[item_id_col]
        score = row[item_score_col]
        scores[movie] += w_i * score
    
    # 4. Toplam puana göre yüksekten düşüğe sırala
    sorted_movies = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    hybrid_df = pd.DataFrame(
        sorted_movies,
        columns=["movieId", "hybrid_score"]
    )

    # Film bilgilerini ekle
    hybrid_df = hybrid_df.merge(filmler, on="movieId", how="left")

    # Modellerin kendi tahminlerini de tabloya ekliyoruz. Bunlar yalnızca bilgi için,
    # hibrit puanı yukarıda hesaplandı ve buradan etkilenmiyor
    item_sutunlari = ["movieId", "ortalama_korelasyon", "benzedigi_film_sayisi", "penalized_rating"]

    hybrid_df = hybrid_df.merge(
        user_based_liste[["movieId", "penalized_rating"]].rename(columns={"penalized_rating": "user_penalized_rating"}),on="movieId",how="outer"
        ).merge(item_based_liste[item_sutunlari].rename(columns={"penalized_rating": "item_penalized_rating"}),on="movieId",how="outer")

    # Filmin hangi modelden geldiği: UB (user-based), IB (item-based) veya ikisi birden
    ub_var = hybrid_df["movieId"].isin(user_df["movieId"])
    ib_var = hybrid_df["movieId"].isin(item_df["movieId"])
    hybrid_df.insert(2, "kaynak", np.select([ub_var & ib_var, ub_var], ["UB+IB", "UB"], default="IB"))

    # Outer merge sırayı bozduğu için tekrar sıralıyoruz
    hybrid_df.sort_values(
        by="hybrid_score",
        ascending=False,
        inplace=True
    )
    
    hybrid_df.reset_index(drop=True, inplace=True)

    return hybrid_df.head(top_n)

# *********************************************************
# ADAY HAVUZUNUN OLUŞTURULMASI (SA veya başka bir optimizasyon algoritması için)
# *********************************************************

def aday_havuzu_olustur(user_df, item_df, rmse_user, rmse_item, havuz_boyutu=100):
    """
    V2 için aday film havuzunu hazırlar. İki modelin de puan verdiği filmlere hibrit puan
    hesaplar, en yüksek puanlı 100 filmi süreleriyle birlikte döndürür.
    """
    # 1. Ağırlıklar V1 ile aynı
    w_u = 1 / rmse_user
    w_i = 1 / rmse_item
    total = w_u + w_i
    w_u /= total
    w_i /= total

    # 2. Inner merge ile yalnızca iki modelin de puan verdiği filmler kalıyor.
    # User-based yeterli komşu bulamadığı filmlere puan veremediği için liste bazen kısalıyor
    ortak_filmler = user_df[["movieId", "title", "genres", "penalized_rating"]].rename(columns={"penalized_rating": "user_penalized_rating"}).merge(
        item_df[["movieId", "penalized_rating"]].rename(columns={"penalized_rating": "item_penalized_rating"}),
        on="movieId",
        how="inner"
    )

    # 3. Burada V1'deki gibi 0-1'e çevirmiyoruz. İki puan da aynı ölçekte ve her filmin
    # iki puanı da var, o yüzden doğrudan ağırlıklı ortalamalarını alıyoruz
    ortak_filmler["hybrid_score"] = (
        w_u * ortak_filmler["user_penalized_rating"] +
        w_i * ortak_filmler["item_penalized_rating"]
    )

    # 4. En yüksek puanlı 100 filmi al. SA yalnızca bunların arasından seçim yapacak
    aday_havuzu = ortak_filmler.sort_values("hybrid_score", ascending=False).head(havuz_boyutu)

    # 5. SA'nın hedeflerinden biri toplam süre olduğu için film sürelerini (dakika) ekliyoruz
    sureler = pd.read_csv(sure_yolu, sep="::", engine="python", encoding="utf-8")
    aday_havuzu = aday_havuzu.merge(sureler[["movieId", "runtime"]], on="movieId", how="left")

    return aday_havuzu

# *********************************************************
# HİBRİT MODEL V2: SIMULATED ANNEALING
# *********************************************************

def hybrid_recommender_v2(aday_havuzu, top_n=10):
    """
    V2: 100 filmlik havuzdan SA ile 10 film seçer.
    SA toplam puanı ve tür sayısını artırmaya, toplam süreyi kısaltmaya çalışır.
    """
    # En önemli hedef puan, sonra tür çeşitliliği, en son süre
    sa_listesi, _ = simulated_annealing(
        aday_havuzu,
        film_sayisi=top_n,
        w_puan=0.5,
        w_tur=0.3,
        w_sure=0.2
    )

    return sa_listesi

# *********************************************************
# NİŞ FİLMLERİN LİSTEYE EKLENMESİ
# *********************************************************

def nis_filmleri_ekle(hybrid_df, nis_filmler):
    """
    niche_recommender.py'nin bulduğu niş filmleri V1 listesinin sonuna ekler.
    """
    if nis_filmler.empty:
        print("Uygun niş film bulunamadı.")
        return hybrid_df

    # Niş filmlerin hibrit puanı yok. Yerine tahmin puanını ve kaç kişinin 5 verdiğini yazıyoruz,
    # diğer sütunlara "-" koyuyoruz
    nis_satirlar = []
    for _, film in nis_filmler.iterrows():
        nis_satir = {col: "-" for col in hybrid_df.columns}
        nis_satir["movieId"] = film["movieId"]
        nis_satir["title"] = film["title"]
        nis_satir["kaynak"] = "Niş"
        nis_satir["genres"] = film["genres"]
        nis_satir["hybrid_score"] = f"{film['predicted_rating']:.2f} (5 Puan: {film['bes_puan_sayisi']})"
        nis_satirlar.append(nis_satir)

    return pd.concat([hybrid_df, pd.DataFrame(nis_satirlar)], ignore_index=True)

# *********************************************************
# HİBRİT MODEL V1
# *********************************************************

hybrid_list = hybrid_recommender(
    user_df=user_based_liste_10,
    item_df=item_based_liste_10,
    rmse_user=user_based_rmse,
    rmse_item=item_based_rmse,
    top_n=10
)

# Train'de 20-99 oy almış filmlerden, bu kullanıcının en çok beğeneceği tahmin edilen 2 film
nis_filmler = nis_filmleri_bul(
    puanlar=puanlar,
    filmler=filmler,
    hedef_kullanici=rasgele_kullanici_id,
    haric_filmler=hybrid_list["movieId"],
    train_orani=0.70,
    seed=42,
    min_degerlendirme=100,
    min_nis_oy=20,
    nis_sayisi=2
)

hybrid_list_nisli = nis_filmleri_ekle(hybrid_list, nis_filmler)

print("\n************************************")
print(" HİBRİT MODEL v1 + 2 NİŞ FİLM ÖNERİSİ ")
print("************************************\n")
print(hybrid_list_nisli.astype(object).fillna("-"))

# *********************************************************
# HİBRİT MODEL V2
# *********************************************************

# Havuza ilk 10 değil, modellerin bütün film listesi gidiyor
aday_havuzu = aday_havuzu_olustur(
    user_df=user_based_liste,
    item_df=item_based_liste,
    rmse_user=user_based_rmse,
    rmse_item=item_based_rmse,
    havuz_boyutu=100
)

hybrid_list_v2 = hybrid_recommender_v2(aday_havuzu, top_n=10)

print("\n************************************")
print(" HİBRİT MODEL V2 (SA) ÖNERİLERİ ")
print("************************************\n")
print(hybrid_list_v2)
print("\nToplam puan  :", round(hybrid_list_v2["hybrid_score"].sum(), 2))
print("Benzersiz tür:", len(set("|".join(hybrid_list_v2["genres"]).split("|"))))
print("Toplam süre  :", hybrid_list_v2["runtime"].sum(), "dk")
