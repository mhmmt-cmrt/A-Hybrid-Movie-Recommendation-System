
import pandas as pd
import numpy as np
from collections import defaultdict
from sklearn.preprocessing import MinMaxScaler
#from item_based_recommender    import item_based_modelini_calistir
#from item_based_recommender_v2 import item_based_modelini_calistir_v2
from item_based_recommender_v3 import item_based_modelini_calistir_v3
#from user_based_recommender    import user_based_modelini_calistir, veriyi_oku,kullanici_bazli_train_test_ayir
from user_based_recommender_v2 import user_based_modelini_calistir_v2, veriyi_oku, kullanici_bazli_train_test_ayir


pd.set_option('display.max_columns', None)
pd.set_option('display.width', 500)

film_yolu="dataset1m/movies.dat"
puan_yolu="dataset1m/ratings.dat"

filmler, puanlar = veriyi_oku(film_yolu, puan_yolu)

# korelasyona göre liste gelir
# item_based_liste, item_based_rmse = item_based_modelini_calistir(hedef_kullanici=25)

# *********************************************************
# User Based ve Item Based modellerini Çalıştır
# *********************************************************

user_based_liste, user_based_rmse,user_based_ndcg  = user_based_modelini_calistir_v2(rasgele_kullanici=25)

#item_based_liste, item_based_rmse,item_based_ndcg = item_based_modelini_calistir_v2(hedef_kullanici=25)
item_based_liste, item_based_rmse,item_based_ndcg = item_based_modelini_calistir_v3(hedef_kullanici=25)



print("**************************************")
print(" ITEM-BASED ÖNERİLER ")
print("************************************")
print(item_based_liste)
print("\n************************************")
print("ITEM-BASED RMSE: ", round(item_based_rmse, 4))
print("ITEM-BASED NDCG: ", round(item_based_ndcg,4))
print("************************************")


print("************************************")
print(" USER-BASED ÖNERİLER ")
print("************************************")
print(user_based_liste)
print("\n************************************")
print("USER-BASED RMSE: ",round(user_based_rmse, 4))
print("USER-BASED NDCG: ",round(user_based_ndcg, 4))
print("************************************")



# *********************************************************
# HYBRİD MODEL 
# *********************************************************

def hybrid_recommend(user_df, item_df, 
                     rmse_user, rmse_item,
                     user_id_col='movieId',
                     user_score_col='normalized_weighted_rating',
                     item_id_col='movieId',
                     item_score_col='predicted_rating',
                     top_n=10):
    
    # 1. Ağırlıkları hesapla
    w_u = 1 / rmse_user
    w_i = 1 / rmse_item
    total = w_u + w_i
    w_u /= total
    w_i /= total

    print("w_u : ",w_u)
    print("w_i : ",w_i)
    
    scores = defaultdict(float)
    
    # User-based skorları(ağırlıklı ortalama) normalize et (0-1 arası)
    user_scores = user_df[[user_id_col, user_score_col]].copy()
    user_scores[user_score_col] = MinMaxScaler().fit_transform(
        user_scores[[user_score_col]]
    )
    
    for _, row in user_scores.iterrows():
        movie = row[user_id_col]
        score = row[user_score_col]
        scores[movie] += w_u * score
    
    # Item-based skorları(korelasyon) normalize et (0-1 arası)
    item_scores = item_df[[item_id_col, item_score_col]].copy()
    item_scores[item_score_col] = MinMaxScaler().fit_transform(
        item_scores[[item_score_col]]
    )
    
    for _, row in item_scores.iterrows():
        movie = row[item_id_col]
        score = row[item_score_col]
        scores[movie] += w_i * score
    
    # En iyi top_n film
    sorted_movies = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    hybrid_df = pd.DataFrame(
        sorted_movies,
        columns=["movieId", "hybrid_score"]
    )

    # Film bilgilerini ekle
    hybrid_df = hybrid_df.merge(filmler, on="movieId", how="left")

    # item based versiyonuna göre kolonları kontrol ediyoruz
    # çünkü versiyon 2 de predicted_rating, final_score sutunlarıda mevcut

    item_sutunlari = ["movieId","ortalama_korelasyon", "benzedigi_film_sayisi"]

    if "predicted_rating" in item_based_liste.columns:
        item_sutunlari.append("predicted_rating")

    if "final_score" in item_based_liste.columns:
        item_sutunlari.append("final_score")

    hybrid_df = hybrid_df.merge(
    user_based_liste[["movieId", "normalized_weighted_rating"]],
    on="movieId",how="outer"
    ).merge(
    item_based_liste[item_sutunlari],on="movieId",how="outer")

    # Filmin hangi modelden geldiği: UB (user-based), IB (item-based) veya ikisi birden
    ub_var = hybrid_df["movieId"].isin(user_df["movieId"])
    ib_var = hybrid_df["movieId"].isin(item_df["movieId"])
    hybrid_df.insert(2, "kaynak", np.select([ub_var & ib_var, ub_var], ["UB+IB", "UB"], default="IB"))

    # Hybrid score'a göre büyükten küçüğe sırala
    hybrid_df.sort_values(
        by="hybrid_score",
        ascending=False,
        inplace=True
    )
    
    hybrid_df.reset_index(drop=True, inplace=True)

    return hybrid_df.head(top_n)

def nis_film_ekle(
    hybrid_df,
    puanlar,
    filmler,
    hedef_kullanici=25,
    train_orani=0.70,
    seed=42,
    min_degerlendirme=100,
    nis_sayisi=2
):
    train_puanlar, _ = kullanici_bazli_train_test_ayir(
        puanlar,
        train_orani=train_orani,
        seed=seed
    )

    film_sayilari = train_puanlar.groupby("movieId").size().reset_index(name="count")
    az_populer_idler = film_sayilari[film_sayilari["count"] < min_degerlendirme]["movieId"]

    # Hedef kullanıcının zaten izlediği ve zaten öneri listesinde olan filmler hariç
    izlenen_idler = puanlar[puanlar["userId"] == hedef_kullanici]["movieId"].unique()
    listede_olan_idler = hybrid_df["movieId"].unique()

    # Az popüler olup 5 puan alan kayıtları filtrele
    nis_adaylar = train_puanlar[
        (train_puanlar["movieId"].isin(az_populer_idler)) &
        (train_puanlar["rating"] == 5) &
        (~train_puanlar["movieId"].isin(izlenen_idler)) &
        (~train_puanlar["movieId"].isin(listede_olan_idler))
    ]

    if nis_adaylar.empty:
        print("Uygun niş film bulunamadı.")
        return hybrid_df

    # En çok 5 puan alan ilk 'nis_sayisi' kadar filmi seç
    secilen_filmler_df = (
        nis_adaylar.groupby("movieId")
        .size()
        .reset_index(name="bes_puan_sayisi")
        .sort_values("bes_puan_sayisi", ascending=False)
        .head(nis_sayisi)
        .merge(filmler, on="movieId", how="left")
    )

    # 6. Hibrit tablo ile aynı sütunlara sahip yeni satırları oluştur
    nis_satirlar = []
    for _, secilen in secilen_filmler_df.iterrows():
        nis_satir = {col: "-" for col in hybrid_df.columns}
        nis_satir["movieId"] = secilen["movieId"]
        nis_satir["title"] = secilen["title"]
        nis_satir["kaynak"] = "Niş"
        nis_satir["genres"] = secilen["genres"]
        nis_satir["hybrid_score"] = f"Niş Öneri(5 Puan: {secilen['bes_puan_sayisi']})"
        nis_satirlar.append(nis_satir)

    yeni_liste = pd.concat([hybrid_df, pd.DataFrame(nis_satirlar)], ignore_index=True)
    return yeni_liste

hybrid_list = hybrid_recommend(
    user_df=user_based_liste,
    item_df=item_based_liste,
    rmse_user=user_based_rmse,
    rmse_item=item_based_rmse,
    top_n=10
)

hybrid_list_nisli = nis_film_ekle(
    hybrid_df=hybrid_list,
    puanlar=puanlar,
    filmler=filmler,
    hedef_kullanici=25,
    train_orani=0.70,
    seed=42,
    min_degerlendirme=100,
    nis_sayisi=2
)



print("\n************************************")
print(" HİBRİT MODELİN ÖNERİLERİ ")
print("************************************\n")
print(hybrid_list.astype(object).fillna("-"))

print("\n************************************")
print(" HİBRİT MODEL + 2 NİŞ FİLM ÖNERİSİ ")
print("************************************\n")
print(hybrid_list_nisli.astype(object).fillna("-"))
