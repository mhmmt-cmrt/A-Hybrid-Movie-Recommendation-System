# *********************************************************
# ITEM-BASED ÖNERİ MODELİ
# *********************************************************

# item based modelin öneri kısmı içinde puan hesabı yapılıyor
# predicted_rating= (∑(korelasyon × referans_puan)) /∑∣korelasyon∣
# final_score=α⋅normalized(predicted_rating)+(1−α)⋅normalized(ortalama_korelasyon)
# alpha büyükse → kullanıcı tercihine daha çok ağırlık
# alpha küçükse → film benzerliğine daha çok ağırlık
# final scoruna göre sıralama yapar.

import pandas as pd
import numpy as np
from evaluation_metrics import ndcg_hesapla
from evaluation_metrics import rmse_hesapla

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 500)


# *********************************************************
# 1. VERİNİN OKUNMASI
# *********************************************************

def veriyi_oku(film_yolu, puan_yolu):
    filmler = pd.read_csv(
        film_yolu,
        sep="::",
        engine="python",
        encoding="ISO-8859-1"
    )

    puanlar = pd.read_csv(
        puan_yolu,
        sep="::",
        engine="python",
        encoding="ISO-8859-1"
    )

    return filmler, puanlar


# *********************************************************
# 2. KULLANICI BAZLI TRAIN - TEST AYIRMA
# *********************************************************

def kullanici_bazli_train_test_ayir(puanlar, train_orani=0.70, seed=42):
    rastgelelik = np.random.default_rng(seed)

    train_indeksleri = []
    test_indeksleri = []

    for user_id, kullanici_verisi in puanlar.groupby("userId"):
        indeksler = kullanici_verisi.index.to_numpy().copy()
        rastgelelik.shuffle(indeksler)

        toplam = len(indeksler)

        if toplam < 2:
            train_indeksleri.extend(indeksler)
            continue

        train_sayisi = max(1, int(toplam * train_orani))

        train_indeksleri.extend(indeksler[:train_sayisi])
        test_indeksleri.extend(indeksler[train_sayisi:])

    train_puanlar = puanlar.loc[train_indeksleri].copy()
    test_puanlar = puanlar.loc[test_indeksleri].copy()

    return train_puanlar, test_puanlar


# *********************************************************
# 3. KULLANICININ SON YÜKSEK PUANLI 5 FİLMİNİ ALMA
# *********************************************************

def son_yuksek_puanli_5_filmi_getir(puanlar, filmler, hedef_kullanici, min_puan=4, film_sayisi=5):
    kullanici_puanlari = puanlar[
        puanlar["userId"] == hedef_kullanici
    ].copy()

    if "timestamp" not in kullanici_puanlari.columns:
        raise ValueError("Veri setinde timestamp kolonu bulunamadı.")

    secilen_filmler = (
        kullanici_puanlari[kullanici_puanlari["rating"] >= min_puan]
        .sort_values("timestamp", ascending=False)
        .head(film_sayisi)
    )

    secilen_filmler = secilen_filmler.merge(
        filmler[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )

    return secilen_filmler


# *********************************************************
# 4. KULLANICI-FİLM MATRİSİ OLUŞTURMA
# *********************************************************

def film_degerlendirme_sayilarini_hazirla(train_puanlar, filmler):
    filmlerin_degerlendirme_sayilari = (
        train_puanlar.groupby("movieId")
        .size()
        .reset_index(name="count")
    )

    filmlerin_degerlendirme_sayilari = filmlerin_degerlendirme_sayilari.merge(
        filmler[["movieId", "title"]],
        on="movieId",
        how="left"
    )

    return filmlerin_degerlendirme_sayilari


def kullanici_film_matrisi_olustur(train_puanlar, filmler, min_degerlendirme=100):

    filmlerin_degerlendirme_sayilari = film_degerlendirme_sayilarini_hazirla(train_puanlar, filmler)

    # 100'den az değerlendirilen filmler

    yetersiz_degerlendirilmis_filmler = filmlerin_degerlendirme_sayilari[
        filmlerin_degerlendirme_sayilari["count"] < min_degerlendirme]["movieId"]
    
    # Film metadata ile train puanlarını birleştir

    birlesik_tablo = filmler.merge(train_puanlar, how="left", on="movieId")

    # Yeterli değerlendirilen filmleri bırak

    yeterli_degerlendirilmis_filmler = birlesik_tablo[
        ~birlesik_tablo["movieId"].isin(yetersiz_degerlendirilmis_filmler)
    ]

    kullanici_film_matrisi = yeterli_degerlendirilmis_filmler.pivot_table(
        index="userId",
        columns="title",
        values="rating"
    )

    return (
        kullanici_film_matrisi,
        filmlerin_degerlendirme_sayilari,
        yetersiz_degerlendirilmis_filmler,
        birlesik_tablo,
        yeterli_degerlendirilmis_filmler
    )


# *********************************************************
# 5. REFERANS FİLMLERE GÖRE BENZERLİK HESAPLAMA
# *********************************************************

def referans_filmlerden_benzerlik_hesapla(kullanici_film_matrisi, referans_film_isimleri):
    tum_film_benzerlikleri = []

    for referans_film in referans_film_isimleri:

        if referans_film not in kullanici_film_matrisi.columns:
            continue

        benzerlikler = kullanici_film_matrisi.corrwith(
            kullanici_film_matrisi[referans_film]
        )

        benzerlik_df = benzerlikler.reset_index()
        benzerlik_df.columns = ["title", "korelasyon"]
        benzerlik_df["referans_film"] = referans_film

        benzerlik_df = benzerlik_df.dropna(subset=["korelasyon"])

        tum_film_benzerlikleri.append(benzerlik_df)

    if not tum_film_benzerlikleri:
        return pd.DataFrame(columns=["title", "korelasyon", "referans_film"])

    film_benzerlikleri_df = pd.concat(tum_film_benzerlikleri, ignore_index=True)
    return film_benzerlikleri_df


# *********************************************************
# 6. KULLANICININ İZLEDİĞİ FİLMLERİ BULMA
# *********************************************************

def kullanicinin_izledigi_filmleri_getir(kullanici_film_matrisi, hedef_kullanici):
    if hedef_kullanici not in kullanici_film_matrisi.index:
        return []

    kullanicinin_izledigi_filmler = kullanici_film_matrisi.loc[hedef_kullanici]
    kullanicinin_izledigi_filmler = kullanicinin_izledigi_filmler[
        kullanicinin_izledigi_filmler.notna()
    ].index.tolist()

    return kullanicinin_izledigi_filmler


# *********************************************************
# 7. ADAY FİLMLERİ FİLTRELEME
# *********************************************************

def item_based_adaylari_filtrele(film_benzerlikleri_df, referans_film_isimleri, kullanicinin_izledigi_filmler):
    item_based_adaylar = film_benzerlikleri_df.copy()

    item_based_adaylar = item_based_adaylar[
        ~item_based_adaylar["title"].isin(referans_film_isimleri)
    ]

    item_based_adaylar = item_based_adaylar[
        ~item_based_adaylar["title"].isin(kullanicinin_izledigi_filmler)
    ]

    return item_based_adaylar


# *********************************************************
# 8. AYNI FİLME GELEN BENZERLİKLERİ BİRLEŞTİRME
# *********************************************************

def item_based_skorlari_hesapla(item_based_adaylar, referans_filmler, alpha=0.7):
    """
    Her aday film için:
    - predicted_rating
    - ortalama_korelasyon
    - final_score
    hesaplar.
    """

    ref_rating_dict = dict(zip(referans_filmler["title"], referans_filmler["rating"]))

    skor_listesi = []

    for aday_film, grup in item_based_adaylar.groupby("title"):
        agirlikli_toplam = 0
        benzerlik_toplami = 0

        for _, satir in grup.iterrows():
            ref_film = satir["referans_film"]
            sim = satir["korelasyon"]

            if ref_film not in ref_rating_dict:
                continue
            if pd.isna(sim):
                continue

            ref_puan = ref_rating_dict[ref_film]

            agirlikli_toplam += sim * ref_puan
            benzerlik_toplami += abs(sim)

        if benzerlik_toplami == 0:
            predicted_rating = np.nan
        else:
            predicted_rating = agirlikli_toplam / benzerlik_toplami

        skor_listesi.append({
            "title": aday_film,
            "predicted_rating": predicted_rating,
            "ortalama_korelasyon": grup["korelasyon"].mean(),
            "benzedigi_film_sayisi": grup["referans_film"].count()
        })

    item_based_skorlar = pd.DataFrame(skor_listesi)

    # Geçersizleri at
    item_based_skorlar = item_based_skorlar.dropna(subset=["predicted_rating"]).copy()

    # normalize
    item_based_skorlar["pred_norm"] = (
        (item_based_skorlar["predicted_rating"] - item_based_skorlar["predicted_rating"].min()) /
        (item_based_skorlar["predicted_rating"].max() - item_based_skorlar["predicted_rating"].min() + 1e-9)
    )

    item_based_skorlar["corr_norm"] = (
        (item_based_skorlar["ortalama_korelasyon"] - item_based_skorlar["ortalama_korelasyon"].min()) /
        (item_based_skorlar["ortalama_korelasyon"].max() - item_based_skorlar["ortalama_korelasyon"].min() + 1e-9)
    )

    item_based_skorlar["final_score"] = (
        alpha * item_based_skorlar["pred_norm"] +
        (1 - alpha) * item_based_skorlar["corr_norm"]
    )

    item_based_skorlar = item_based_skorlar.sort_values(
        by="final_score",
        ascending=False
    )

    return item_based_skorlar

# *********************************************************
# 9. FİNAL ÖNERİ LİSTESİ
# *********************************************************
"""
def item_based_oneri_listesi_olustur(item_based_skorlar, filmler, top_n=10):
    item_based_liste = item_based_skorlar.merge(
        filmler[["movieId", "title", "genres"]],
        on="title",
        how="left"
    )[["movieId","title", "ortalama_korelasyon", "benzedigi_film_sayisi", "genres"]].head(top_n)

    return item_based_liste
"""

def item_based_oneri_listesi_olustur(item_based_skorlar, filmler, top_n=10):
    item_based_liste = item_based_skorlar.merge(
        filmler[["movieId", "title", "genres"]],
        on="title",
        how="left"
    )[["movieId", "title", "predicted_rating", "ortalama_korelasyon", "final_score", "benzedigi_film_sayisi", "genres"]].head(top_n)

    return item_based_liste

# *********************************************************
# 10. TESTTE TAHMİN ÜRETME
# *********************************************************

def item_based_test_tahminleri_uret(
    hedef_kullanici,
    test_puanlar,
    filmler,
    kullanici_film_matrisi,
    referans_filmler
):
    hedef_test_puanlari = test_puanlar[test_puanlar["userId"] == hedef_kullanici].copy()

    print("\n********************************************")
    print(" ITEM-BASED TEST DEĞERLENDİRME ")
    print("********************************************")
    print("Hedef kullanıcı:", hedef_kullanici)
    print("Kullanıcının testteki kayıt sayısı:", len(hedef_test_puanlari))

    if hedef_test_puanlari.empty:
        raise ValueError(
            f"Kullanıcı {hedef_kullanici} için test verisi bulunamadı."
        )
    
    # Test filmlerine title bilgisini ekle
    hedef_test_puanlari = hedef_test_puanlari.merge(
        filmler[["movieId", "title"]],
        on="movieId",
        how="left"
    )
    # Referans filmlerin kullanıcı tarafından verilen train puanları
    referans_film_puanlari = referans_filmler[["title", "movieId", "rating"]].copy()

    print("\nReferans film puanları:")
    print("********************************************")
    print(referans_film_puanlari)

    item_based_test_tahminleri = []

    for _, test_satiri in hedef_test_puanlari.iterrows():
        test_film_adi = test_satiri["title"]
        actual_rating = test_satiri["rating"]
        test_movieId = test_satiri["movieId"]

        if test_film_adi not in kullanici_film_matrisi.columns:
            continue

        agirlikli_toplam = 0
        benzerlik_toplami = 0

        for _, ref_satiri in referans_film_puanlari.iterrows():
            referans_film = ref_satiri["title"]
            referans_puan = ref_satiri["rating"]
            # Referans film matriste yoksa geç
            if referans_film not in kullanici_film_matrisi.columns:
                continue

            # Test filmi ile referans film arasındaki korelasyonu hesapla
            benzerlik_matrisi = kullanici_film_matrisi[[test_film_adi, referans_film]].corr()
            sim = benzerlik_matrisi.iloc[0, 1]

            if pd.isna(sim):
                continue

            agirlikli_toplam += sim * referans_puan
            benzerlik_toplami += abs(sim)

        if benzerlik_toplami == 0:
            continue

        predicted_rating = agirlikli_toplam / benzerlik_toplami

        item_based_test_tahminleri.append({
            "userId": hedef_kullanici,
            "movieId": test_movieId,
            "title": test_film_adi,
            "actual_rating": actual_rating,
            "predicted_rating": predicted_rating
        })

    item_based_test_tahminleri = pd.DataFrame(item_based_test_tahminleri)

    if item_based_test_tahminleri.empty:
        raise ValueError(
            f"Kullanıcı {hedef_kullanici} için item-based test tahmini üretilemedi."
        )
    
    # Tahminleri MovieLens puan aralığında tut
    item_based_test_tahminleri["predicted_rating"] = np.clip(
        item_based_test_tahminleri["predicted_rating"],
        0.5,
        5.0
    )

    print("\nItem-based test tahminleri:")
    print("********************************************")
    print(item_based_test_tahminleri.head(10))
    print("\nTahmin yapılabilen test film sayısı:", len(item_based_test_tahminleri))

    return hedef_test_puanlari, referans_film_puanlari, item_based_test_tahminleri


# *********************************************************
# 11. ANA FONKSİYON
# *********************************************************

def item_based_modelini_calistir_v2(
    film_yolu="dataset1m/movies.dat",
    puan_yolu="dataset1m/ratings.dat",
    hedef_kullanici=25,
    train_orani=0.70,
    seed=42,
    min_puan=4,
    film_sayisi=5,
    min_degerlendirme=100,
    top_n=10
):
    print("\nITEM BASED MODEL ÇALIŞIYOR...")
    filmler, puanlar = veriyi_oku(film_yolu, puan_yolu)

    train_puanlar, test_puanlar = kullanici_bazli_train_test_ayir(
        puanlar,train_orani=train_orani,seed=seed)

    referans_filmler = son_yuksek_puanli_5_filmi_getir(
        puanlar=train_puanlar,
        filmler=filmler,
        hedef_kullanici=hedef_kullanici,
        min_puan=min_puan,
        film_sayisi=film_sayisi
    )

    print("\nReferans alınan son yüksek puanlı 5 film:")
    print("********************************************")
    print(referans_filmler[["userId", "movieId", "title", "genres", "rating", "timestamp"]])

    (
        kullanici_film_matrisi,
        filmlerin_degerlendirme_sayilari,
        yetersiz_degerlendirilmis_filmler,
        birlesik_tablo,
        yeterli_degerlendirilmis_filmler
    ) = kullanici_film_matrisi_olustur(
        train_puanlar,
        filmler,
        min_degerlendirme=min_degerlendirme)

    print("\nEn çok değerlendirilen filmler:")
    print("********************************************")
    print(filmlerin_degerlendirme_sayilari.sort_values("count", ascending=False).head(10))

    print(
        "\nYetersiz değerlendirilen kayıt sayısı:",
        len(birlesik_tablo[birlesik_tablo["movieId"].isin(yetersiz_degerlendirilmis_filmler)])
    )

    print("Yeterli değerlendirilen kayıt sayısı:", len(yeterli_degerlendirilmis_filmler))

# *********************************************************
# REFERANS FİLM İSİMLERİNİN ALINMASI
# *********************************************************
    referans_film_isimleri = referans_filmler["title"].tolist()

    print("\nReferans film isimleri:")
    print("********************************************")
    print(referans_film_isimleri)

# *********************************************************
#  HER REFERANS FİLM İÇİN FİLM-FİLM BENZERLİĞİ HESAPLAMA
# *********************************************************
    film_benzerlikleri_df = referans_filmlerden_benzerlik_hesapla(
        kullanici_film_matrisi,
        referans_film_isimleri
    )

    print("\nHam film benzerlikleri:")
    print("********************************************")
    print(film_benzerlikleri_df.head(20))

# *********************************************************
# KULLANICININ ZATEN İZLEDİĞİ FİLMLERİ BULMA
# *********************************************************

    kullanicinin_izledigi_filmler = kullanicinin_izledigi_filmleri_getir(
        kullanici_film_matrisi,hedef_kullanici)
    
# *********************************************************
# REFERANS FİLMLERİ VE ZATEN İZLENENLERİ ÇIKARMA
# *********************************************************

    item_based_adaylar = item_based_adaylari_filtrele(
        film_benzerlikleri_df,
        referans_film_isimleri,
        kullanicinin_izledigi_filmler
    )

    print("\nFiltrelenmiş item-based adaylar:")
    print("********************************************")
    print(item_based_adaylar.head(20))
    print("Kalan aday sayısı:", len(item_based_adaylar))

# *********************************************************
# AYNI FİLME GELEN BENZERLİK SKORLARINI BİRLEŞTİRME
# *********************************************************

    #item_based_skorlar = item_based_skorlari_hesapla(item_based_adaylar)

    item_based_skorlar = item_based_skorlari_hesapla(item_based_adaylar, referans_filmler, alpha=0.7)

    print("\nBirleştirilmiş item-based skorlar:")
    print("********************************************")
    print(item_based_skorlar.head(10))

# *********************************************************
# FİLM BİLGİLERİNİ EKLEYİP FİNAL ITEM-BASED LİSTEYİ OLUŞTURMA
# *********************************************************

    item_based_liste = item_based_oneri_listesi_olustur(
        item_based_skorlar,
        filmler,
        top_n=top_n
    )

    print("\nItem-based önerilen filmler:")
    print("********************************************")
    print(item_based_liste)
# *********************************************************
# ITEM-BASED MODEL İÇİN TESTTE TAHMİN VE DEĞERLENDİRME HESABI
# *********************************************************

    hedef_test_puanlari, referans_film_puanlari, item_based_test_tahminleri = item_based_test_tahminleri_uret(
        hedef_kullanici=hedef_kullanici,
        test_puanlar=test_puanlar,
        filmler=filmler,
        kullanici_film_matrisi=kullanici_film_matrisi,
        referans_filmler=referans_filmler
    )

    item_based_rmse = rmse_hesapla(
        item_based_test_tahminleri["actual_rating"].to_numpy(),
        item_based_test_tahminleri["predicted_rating"].to_numpy()
    )
    item_based_ndcg = ndcg_hesapla(
        item_based_test_tahminleri["actual_rating"].to_numpy(),
        item_based_test_tahminleri["predicted_rating"].to_numpy(),
        k=10
    )
    print("Item-based NDCG@10:", round(item_based_ndcg, 4))

    print("\n**********************************")
    print(" ITEM-BASED TEST SONUCU ")
    print("**********************************")
    print("Hedef kullanıcı:", hedef_kullanici)
    print("Kullanıcıya ait test kayıt sayısı:", len(hedef_test_puanlari))
    print("Tahmin yapılabilen test kayıt sayısı:", len(item_based_test_tahminleri))
    print(
        "Tahmin kapsamı (%):",
        round(len(item_based_test_tahminleri) / len(hedef_test_puanlari) * 100, 2)
        if len(hedef_test_puanlari) > 0 else 0
    )
    print("-------------------------------")
    print("Item-based RMSE:", item_based_rmse)
    print("Item-based NDCG@10:", item_based_ndcg)
    print("-------------------------------")

    return item_based_liste, item_based_rmse, item_based_ndcg


# *********************************************************
# 12. ÇALIŞTIRILIRSA
# *********************************************************

if __name__ == "__main__":
    item_based_liste, item_based_rmse, item_based_ndcg = item_based_modelini_calistir_v2()
