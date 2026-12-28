# *********************************************************
# ITEM-BASED ÖNERİ MODELİ - VERSİYON 3
# *********************************************************

# Kullanıcının daha önce puanladığı filmlere benzeyen filmleri bulur ve
# bu filmlere kaç puan vereceğini tahmin eder.
#
# v2'de yalnızca son 5 beğenilen filme bakılıyordu. v3 kullanıcının puanladığı bütün
# filmlere bakar ve her aday için bunların en benzer 40 tanesini kullanır.
#
# Tahmin formülü: Nikolakopoulos vd., "Trust Your Neighbors", arXiv:2109.04584, 2021, Denklem 15
# tahmin = filmin ort. + ∑(korelasyon × (kullanıcının puanı − benzer filmin ort.)) / ∑∣korelasyon∣
# Filmler cezalı tahmin puanına (penalized_rating) göre sıralanır.

import pandas as pd
import numpy as np
from evaluation_metrics import rmse_hesapla,ndcg_hesapla
from evaluation_metrics import mae_hesapla, ap_hesapla
from user_based_recommender_v2 import normalize_populerlik

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 500)


# *********************************************************
# 1. VERİNİN OKUNMASI
# *********************************************************

def veriyi_oku(film_yolu, puan_yolu):
    """Film ve puan dosyalarını okur."""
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
    """
    Her kullanıcının puanlarını %70 train, %30 test olarak ayırır.
    seed user-based ile aynı, iki model aynı veriyle çalışıyor.
    """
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
# 3. KULLANICININ PUANLADIĞI FİLMLERİ ALMA
# *********************************************************

def kullanicinin_puanladigi_filmleri_getir(kullanici_film_matrisi, hedef_kullanici):
    """
    Kullanıcının train'de puanladığı filmleri (referans filmler) getirir.
    ortalama_puan, filmin bütün kullanıcılardan aldığı ortalamadır.
    """
    # Yalnızca sevdiği filmleri değil, sevmediklerini de alıyoruz. Düşük puan verdiği
    # filmler, onlara benzeyen filmlerin tahminini aşağı çekiyor
    if hedef_kullanici not in kullanici_film_matrisi.index:
        raise ValueError(f"Kullanıcı {hedef_kullanici} için train tarafında yeterli film bulunamadı.")

    referans_filmler = (
        kullanici_film_matrisi.loc[hedef_kullanici]
        .dropna()
        .rename_axis("title")
        .reset_index(name="rating")
    )
    referans_filmler["ortalama_puan"] = referans_filmler["title"].map(kullanici_film_matrisi.mean())

    return referans_filmler


# *********************************************************
# 4. KULLANICI-FİLM MATRİSİ OLUŞTURMA
# *********************************************************

def film_degerlendirme_sayilarini_hazirla(train_puanlar, filmler):
    """Her filmin train'de kaç oy aldığını sayar."""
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
    """
    En az 100 oy alan filmlerle kullanıcı-film matrisini kurar.
    Satırlar kullanıcı, sütunlar film. Puan yoksa NaN.
    """
    filmlerin_degerlendirme_sayilari = film_degerlendirme_sayilarini_hazirla(train_puanlar, filmler)

    # Az oy alan filmlerde korelasyon güvenilir olmadığı için çıkarıyoruz
    yetersiz_degerlendirilmis_filmler = filmlerin_degerlendirme_sayilari[
        filmlerin_degerlendirme_sayilari["count"] < min_degerlendirme]["movieId"]
    
    birlesik_tablo = filmler.merge(train_puanlar, how="left", on="movieId")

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
    """Referans filmlerle diğer bütün filmler arasındaki korelasyonu hesaplar."""
    # Sütunlar film olduğu için corr() film çiftlerinin Pearson korelasyonunu veriyor.
    # Her çiftte yalnızca iki filmi de puanlayan kullanıcılar hesaba katılıyor
    benzerlik_matrisi = kullanici_film_matrisi.corr()

    # Matrisi listeye çeviriyoruz: film, referans film, korelasyon
    film_benzerlikleri_df = (
        benzerlik_matrisi[referans_film_isimleri]
        .rename_axis(index="title", columns="referans_film")
        .stack()
        .dropna()
        .reset_index(name="korelasyon")
    )

    return film_benzerlikleri_df


# *********************************************************
# 6. KULLANICININ İZLEDİĞİ FİLMLERİ BULMA
# *********************************************************

def kullanicinin_izledigi_filmleri_getir(kullanici_film_matrisi, hedef_kullanici):
    """Kullanıcının izlediği filmlerin isimlerini döndürür."""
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
    """İzlenen filmleri adaylardan çıkarır, aynı filmi tekrar önermemek için."""
    item_based_adaylar = film_benzerlikleri_df.copy()

    item_based_adaylar = item_based_adaylar[
        ~item_based_adaylar["title"].isin(referans_film_isimleri)
    ]

    item_based_adaylar = item_based_adaylar[
        ~item_based_adaylar["title"].isin(kullanicinin_izledigi_filmler)
    ]

    return item_based_adaylar


# *********************************************************
# 8. PUAN TAHMİNİ
# *********************************************************

def film_puanlarini_tahmin_et(film_benzerlikleri_df, referans_filmler, film_ortalamalari, komsu_sayisi=40):
    """
    Her film için en benzer 40 referans filmi seçip puanı tahmin eder (Denklem 15):

      tahmin = filmin ort. + toplam(korelasyon * (puan - benzer filmin ort.)) / toplam(korelasyon)
    """
    # Korelasyonu negatif olan filmler benzer sayılmadığı için hesaba katmıyoruz
    komsular = film_benzerlikleri_df[film_benzerlikleri_df["korelasyon"] > 0]
    komsular = komsular.sort_values("korelasyon", ascending=False, kind="stable")
    komsular = komsular.groupby("title").head(komsu_sayisi)

    komsular = komsular.merge(
        referans_filmler[["title", "rating", "ortalama_puan"]].rename(columns={"title": "referans_film"}),
        on="referans_film",
        how="inner"
    )

    # Kullanıcı bu filmi herkesten daha mı çok sevmiş, daha mı az? (puan - filmin ortalaması)
    komsular["agirlikli_sapma"] = komsular["korelasyon"] * (
        komsular["rating"] - komsular["ortalama_puan"])

    tahminler = komsular.groupby("title").agg(
        agirlikli_toplam=("agirlikli_sapma", "sum"),
        benzerlik_toplami=("korelasyon", "sum"),
        ortalama_korelasyon=("korelasyon", "mean"),
        benzedigi_film_sayisi=("referans_film", "count")
    ).reset_index()

    # Bu farkların ağırlıklı ortalaması tahmin edilen filmin ortalamasına ekleniyor
    tahminler["predicted_rating"] = (
        tahminler["title"].map(film_ortalamalari) +
        tahminler["agirlikli_toplam"] / tahminler["benzerlik_toplami"]
    )

    return tahminler


def item_based_skorlari_hesapla(item_based_adaylar, referans_filmler, film_ortalamalari,
                                komsu_sayisi=40):
    """Aday filmlerin puanını tahmin eder ve yüksekten düşüğe sıralar."""
    # film_ortalamalari cezalı geldiği için çıkan puan da cezalı, sütun adını ona göre değiştirdik
    item_based_skorlar = film_puanlarini_tahmin_et(
        item_based_adaylar, referans_filmler, film_ortalamalari, komsu_sayisi
        ).rename(columns={"predicted_rating": "penalized_rating"})

    item_based_skorlar = item_based_skorlar.sort_values(
        by="penalized_rating",
        ascending=False
    )

    # Tahminler 5'i geçebiliyor. Önce sıralayıp sonra kırpıyoruz, çünkü önce kırpsaydık
    # 5'i geçen filmlerin hepsi 5 olur ve aralarındaki sıra kaybolurdu
    item_based_skorlar["penalized_rating"] = item_based_skorlar["penalized_rating"].clip(0.5, 5.0)

    return item_based_skorlar

# *********************************************************
# 9. FİNAL ÖNERİ LİSTESİ
# *********************************************************

def item_based_oneri_listesi_olustur(item_based_skorlar, filmler):
    """Skorlara movieId ve tür bilgisini ekler, sütunları düzenler."""
    item_based_liste = item_based_skorlar.merge(
        filmler[["movieId", "title", "genres"]],
        on="title",
        how="left"
    )[["movieId", "title", "penalized_rating", "ortalama_korelasyon", "benzedigi_film_sayisi", "genres"]]

    return item_based_liste

# *********************************************************
# 10. TESTTE TAHMİN ÜRETME
# *********************************************************

def item_based_test_tahminleri_uret(
    hedef_kullanici,
    test_puanlar,
    filmler,
    film_benzerlikleri_df,
    referans_filmler,
    film_ortalamalari,
    komsu_sayisi=40
):
    """
    Kullanıcının test'teki filmlerine tahmin üretir ve gerçek puanlarla yan yana koyar.
    Tahmin yapılamayan filmler tabloya girmez.
    """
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
    
    # Benzerlik tablosunda filmler isimle tutuluyor, o yüzden title lazım
    hedef_test_puanlari = hedef_test_puanlari.merge(
        filmler[["movieId", "title"]],
        on="movieId",
        how="left"
    )

    # Öneri kısmındaki fonksiyonun aynısını test filmleri için çalıştırıyoruz
    test_benzerlikleri = film_benzerlikleri_df[
        film_benzerlikleri_df["title"].isin(hedef_test_puanlari["title"])]

    tahminler = film_puanlarini_tahmin_et(
        test_benzerlikleri, referans_filmler, film_ortalamalari, komsu_sayisi)

    item_based_test_tahminleri = (
        hedef_test_puanlari[["userId", "movieId", "title", "rating"]]
        .rename(columns={"rating": "actual_rating"})
        .merge(tahminler[["title", "predicted_rating"]], on="title", how="inner")
    )

    if item_based_test_tahminleri.empty:
        raise ValueError(
            f"Kullanıcı {hedef_kullanici} için item-based test tahmini üretilemedi."
        )
    
    # Tahminler ölçeğin dışına çıkabiliyor, 0.5-5 arasına çekiyoruz
    item_based_test_tahminleri["predicted_rating"] = np.clip(
        item_based_test_tahminleri["predicted_rating"],
        0.5,
        5.0
    )

    print("\nItem-based test tahminleri:")
    print("********************************************")
    print(item_based_test_tahminleri.head(10))
    print("\nTahmin yapılabilen test film sayısı:", len(item_based_test_tahminleri))

    return hedef_test_puanlari, item_based_test_tahminleri


# *********************************************************
# 11. ANA FONKSİYON
# *********************************************************

def item_based_modelini_calistir_v3(
    film_yolu="dataset1m/movies.dat",
    puan_yolu="dataset1m/ratings.dat",
    hedef_kullanici=25,
    train_orani=0.70,
    seed=42,
    min_degerlendirme=100,
    komsu_sayisi=40,   # tahminde kullanılan en fazla benzer film
    bias=0.4,          # popülerlik ceza katsayısı (user-based v2 ile aynı)
):
    """
    Modeli baştan sona çalıştırır: öneri listesini çıkarır, sonra test verisiyle ölçer.
    Döndürdükleri: film listesi, RMSE, NDCG@10, MAE, AP@10
    """
    print("\nITEM BASED MODEL V3 ÇALIŞIYOR...")
    filmler, puanlar = veriyi_oku(film_yolu, puan_yolu)

    train_puanlar, test_puanlar = kullanici_bazli_train_test_ayir(
        puanlar,train_orani=train_orani,seed=seed)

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
# REFERANS FİLMLERİN ALINMASI (kullanıcının puanladığı bütün filmler)
# *********************************************************
    film_ortalamalari = kullanici_film_matrisi.mean()

    # Popülerlik cezası, user-based ile aynı: ceza = 0.4 * popülerlik
    # Formül filmin ortalamasıyla başladığı için cezayı buradan düşüyoruz. Tahminden
    # düşmekle aynı sonucu verir, hem önerilere hem teste bir kerede uygulanmış olur
    populerlik = normalize_populerlik(
        filmlerin_degerlendirme_sayilari.rename(columns={"count": "popularite"})
    ).set_index("title")["normalized_pop"]

    film_ortalamalari = film_ortalamalari - bias * populerlik.reindex(film_ortalamalari.index)

    # Referans filmlerin ortalamasını cezasız bırakıyoruz. Onu da düşürseydik formüldeki
    # (puan - ortalama) farkı büyür, düştüğümüz cezanın bir kısmı geri eklenmiş olurdu
    referans_filmler = kullanicinin_puanladigi_filmleri_getir(
        kullanici_film_matrisi, hedef_kullanici)

    referans_film_isimleri = referans_filmler["title"].tolist()

    print("\nReferans film sayısı:", len(referans_filmler))
    print("********************************************")
    print(referans_filmler.head(10))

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
# ADAY FİLMLERİN PUAN TAHMİNİ
# *********************************************************

    item_based_skorlar = item_based_skorlari_hesapla(
        item_based_adaylar, referans_filmler, film_ortalamalari,
        komsu_sayisi=komsu_sayisi)

    print("\nItem-based skorlar:")
    print("********************************************")
    print(item_based_skorlar.head(10))

# *********************************************************
# FİLM BİLGİLERİNİ EKLEYİP FİNAL ITEM-BASED LİSTEYİ OLUŞTURMA
# *********************************************************

    item_based_liste = item_based_oneri_listesi_olustur(
        item_based_skorlar,
        filmler
    )

    print("\nItem-based önerilen filmler:")
    print("********************************************")
    print(item_based_liste.head(10))
# *********************************************************
# ITEM-BASED MODEL İÇİN TESTTE TAHMİN VE DEĞERLENDİRME HESABI
# *********************************************************

    hedef_test_puanlari, item_based_test_tahminleri = item_based_test_tahminleri_uret(
        hedef_kullanici=hedef_kullanici,
        test_puanlar=test_puanlar,
        filmler=filmler,
        film_benzerlikleri_df=film_benzerlikleri_df,
        referans_filmler=referans_filmler,
        film_ortalamalari=film_ortalamalari,
        komsu_sayisi=komsu_sayisi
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

    item_based_mae = mae_hesapla(
            item_based_test_tahminleri["actual_rating"], 
            item_based_test_tahminleri["predicted_rating"])
        
    item_based_ap= ap_hesapla(
            item_based_test_tahminleri["actual_rating"], 
            item_based_test_tahminleri["predicted_rating"])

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
    print("Item-based MAE:", item_based_mae)
    print("Item-based AP@10:", item_based_ap)
    print("-------------------------------")

    return item_based_liste, item_based_rmse, item_based_ndcg, item_based_mae, item_based_ap


# *********************************************************
# 12. KOŞMA
# *********************************************************

if __name__ == "__main__":
    item_based_liste, item_based_rmse, item_based_ndcg, item_based_mae, item_based_ap = item_based_modelini_calistir_v3()
