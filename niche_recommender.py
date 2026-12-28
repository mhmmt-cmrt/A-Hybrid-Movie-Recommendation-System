#*********************************************************
# NİŞ FİLM ÖNERİSİ
#
# Train'de 20-99 oy almış filmlere niş film dedik. User-based ve item-based modeller
# 100'den az oy alan filmleri önermediği için bu filmler listelere hiç giremiyordu.
#
# Burada user-based v2'deki tahmin yöntemini kullanıp kullanıcının en çok beğeneceği
# 2 niş filmi buluyoruz. Listeye ekleme işini hybrid_recommender.py yapıyor.
#*********************************************************

import numpy as np
import pandas as pd
from user_based_recommender_v2 import veriyi_oku, kullanici_bazli_train_test_ayir
from user_based_recommender_v2 import komsulari_sec_ve_tahmin_et


#*********************************************************
# 1. BENZER KULLANICILARIN KORELASYONLARI
#*********************************************************
def hedefin_korelasyonlarini_hesapla(train_puanlar, hedef_kullanici, min_degerlendirme=100):
    """
    Hedef kullanıcının diğer kullanıcılarla korelasyonunu ve ortak film sayısını hesaplar.
    """
    # Benzer kullanıcıları yine en az 100 oy alan filmlerle buluyoruz. Niş filmleri az kişi
    # izlediği için onlarla hesaplanan korelasyon güvenilir olmazdı
    film_sayilari = train_puanlar.groupby("movieId").size()
    yeterli_idler = film_sayilari[film_sayilari >= min_degerlendirme].index

    matris = train_puanlar[train_puanlar["movieId"].isin(yeterli_idler)].pivot_table(
        index="userId", columns="movieId", values="rating")

    # Matriste yalnızca hedef kullanıcının puanladığı filmleri bırakıyoruz
    hedef_puanlari = matris.loc[hedef_kullanici].dropna()
    ortak_matris = matris[hedef_puanlari.index].drop(index=hedef_kullanici)

    ortak_film_sayisi = ortak_matris.notna().sum(axis=1)
    # Ortak film sayısı 5 veya daha az olanlar komşu olamıyor
    ortak_film_sayisi = ortak_film_sayisi[ortak_film_sayisi > 5]

    # Pearson korelasyonu, ikisinin de puanladığı filmler üzerinden
    with np.errstate(invalid="ignore", divide="ignore"):
        korelasyon = ortak_matris.loc[ortak_film_sayisi.index].T.corrwith(hedef_puanlari)

    return pd.DataFrame({
        "film_sayisi": ortak_film_sayisi,
        "korelasyon": korelasyon
    }).rename_axis("userId").reset_index()


#*********************************************************
# 2. NİŞ FİLMLERİN BULUNMASI
#*********************************************************
def nis_filmleri_bul(
    puanlar,
    filmler,
    hedef_kullanici=25,
    haric_filmler=(),
    train_orani=0.70,
    seed=42,
    min_degerlendirme=100,
    min_nis_oy=20,
    nis_sayisi=2
):
    """
    Kullanıcının en çok beğeneceği tahmin edilen niş filmleri döndürür.
    haric_filmler: önerilmemesi gereken filmler, yani zaten hibrit listede olanlar
    """
    train_puanlar, _ = kullanici_bazli_train_test_ayir(
        puanlar, train_orani=train_orani, seed=seed)

    # 20'den az oy alan filmleri almıyoruz, birkaç kişinin puanıyla sağlıklı tahmin çıkmaz
    film_sayilari = train_puanlar.groupby("movieId").size()
    nis_idler = film_sayilari[
        (film_sayilari >= min_nis_oy) & (film_sayilari < min_degerlendirme)].index

    # User-based v2'deki Resnick formülüyle aynı tahmin. Tek fark oy sınırının 100 yerine 20 olması.
    # Popülerlik cezası uygulamıyoruz, bu filmlerin oyu zaten az olduğu için ceza sıfıra yakın çıkardı
    print("\nNiş filmler için puan tahmini yapılıyor...")
    korelasyonlar = hedefin_korelasyonlarini_hesapla(
        train_puanlar, hedef_kullanici, min_degerlendirme)

    _, tahminler = komsulari_sec_ve_tahmin_et(
        korelasyonlar, train_puanlar, hedef_kullanici, oy_siniri=min_nis_oy)

    # Kullanıcının train'de veya test'te izlediği filmleri çıkarıyoruz, ona yeni film önermek istiyoruz
    izlenen_idler = puanlar[puanlar["userId"] == hedef_kullanici]["movieId"].unique()

    nis_adaylar = tahminler[
        (tahminler["movieId"].isin(nis_idler)) &
        (~tahminler["movieId"].isin(izlenen_idler)) &
        (~tahminler["movieId"].isin(haric_filmler))
    ]

    # Tahmini en yüksek 2 film. Eskiden en çok 5 puan alan filmleri seçiyorduk ve herkese aynı
    # filmler çıkıyordu, şimdi öneri kişiye göre değişiyor
    nis_filmler = (
        nis_adaylar.sort_values("predicted_rating", ascending=False)
        .head(nis_sayisi)
        .merge(filmler, on="movieId", how="left")
    )
    nis_filmler["predicted_rating"] = nis_filmler["predicted_rating"].clip(0.5, 5.0)

    # Bilgi olarak, filme train'de kaç kişinin 5 puan verdiğini de ekliyoruz. Seçimi etkilemiyor
    bes_puan_sayilari = train_puanlar[train_puanlar["rating"] == 5].groupby("movieId").size()
    nis_filmler["bes_puan_sayisi"] = (
        nis_filmler["movieId"].map(bes_puan_sayilari).fillna(0).astype(int))

    return nis_filmler[["movieId", "title", "genres", "predicted_rating", "bes_puan_sayisi"]]


#*********************************************************
# 3. KOŞMA
#*********************************************************
if __name__ == "__main__":
    filmler, puanlar = veriyi_oku("dataset1m/movies.dat", "dataset1m/ratings.dat")
    nis_filmler = nis_filmleri_bul(puanlar, filmler, hedef_kullanici=25)

    print("\n************************************")
    print(" NİŞ FİLM ÖNERİLERİ ")
    print("************************************")
    print(nis_filmler)
