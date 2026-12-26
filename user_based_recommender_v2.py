#*********************************************************
# USER-BASED MODEL
#*********************************************************

import pandas as pd
import numpy as np
from evaluation_metrics import rmse_hesapla,ndcg_hesapla
from evaluation_metrics import mae_hesapla, ap_hesapla

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 500)


#*********************************************************
# 1. VERİ OKUMA
#*********************************************************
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


#*********************************************************
# 2. TRAIN-TEST AYIRMA
#*********************************************************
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


#*********************************************************
# 3. VERİ ÖZETİ
#*********************************************************
def veri_ozeti_yazdir(df, baslik=None):
    if baslik:
        print(f"\n{baslik}")
    print("----------------------------")
    print("Kayıt sayısı:", len(df))
    print("Kullanıcı sayısı:", df["userId"].nunique())
    print("Film sayısı:", df["movieId"].nunique())


#*********************************************************
# 4. POPÜLERLİK NORMALİZASYONU
#*********************************************************
def normalize_populerlik(popularite_tablosu):
    popularite_tablosu = popularite_tablosu.copy()

    min_deger = popularite_tablosu["popularite"].min()
    max_deger = popularite_tablosu["popularite"].max()

    if max_deger == min_deger:
        popularite_tablosu["normalized_pop"] = 0
    else:
        popularite_tablosu["normalized_pop"] = (
            (popularite_tablosu["popularite"] - min_deger) / (max_deger - min_deger)
        ).round(3)

    return popularite_tablosu


#*********************************************************
# 5. KOMŞU HAVUZUNUN OLUŞTURULMASI
#*********************************************************
def komsu_havuzu_olustur(korelasyonlar_df, en_az_ortak_film):
    """
    Hedef kullanıcıya benzeyen kullanıcıların havuzunu oluşturur.
    korelasyonlar_df : userId, korelasyon, film_sayisi (hedefle ortak film sayısı)
    en_az_ortak_film : havuza girmek için bundan FAZLA ortak film gerekir

    Sabit bir korelasyon eşiği yoktur, korelasyonun 0'dan büyük olması yeterlidir.
    En benzerleri seçme işi her film için ayrı yapılır (film_puanlarini_tahmin_et).
    Korelasyonu hesaplanamayan (NaN) kullanıcılar da burada elenir.
    """
    havuz = korelasyonlar_df[
        (korelasyonlar_df["film_sayisi"] > en_az_ortak_film) &
        (korelasyonlar_df["korelasyon"] > 0)
    ]

    return havuz.sort_values(
        "korelasyon", ascending=False, kind="stable"
    ).reset_index(drop=True)


#*********************************************************
# 6. KOMŞU SEÇİMİ VE PUAN TAHMİNİ (V6 yöntemi)
#*********************************************************
def film_puanlarini_tahmin_et(havuz, train_puanlar, kullanici_ortalamalari,
                              hedef_kullanici, komsu_sayisi, min_oy, oy_siniri):
    """
    Her film için, o filmi puanlayanlar arasından hedefe en çok benzeyen
    komsu_sayisi kişiyi seçer ve puanı tahmin eder (Resnick vd., 1994):

      tahmin = hedefin ort. + toplam(korelasyon x (puan - kişinin ort.)) / toplam(korelasyon)

    En az min_oy komşu oyu ve TRAIN'de toplam oy_siniri'ndan fazla oy almamış
    filmler için tahmin üretilmez.
    """
    komsu_puanlari = havuz[["userId", "korelasyon"]].merge(
        train_puanlar[["userId", "movieId", "rating"]], on="userId", how="inner")

    # Tablo korelasyona göre sıralı olduğundan ilk komsu_sayisi satır en benzer kişilerdir
    komsu_puanlari = komsu_puanlari.sort_values("korelasyon", ascending=False, kind="stable")
    komsu_puanlari = komsu_puanlari.groupby("movieId").head(komsu_sayisi).copy()

    # Kişinin filme verdiği puan, kendi ortalamasının ne kadar üstünde veya altında?
    komsu_puanlari["agirlikli_sapma"] = komsu_puanlari["korelasyon"] * (
        komsu_puanlari["rating"] - komsu_puanlari["userId"].map(kullanici_ortalamalari))

    tahminler = komsu_puanlari.groupby("movieId").agg(
        weighted_sum=("agirlikli_sapma", "sum"),
        similarity_sum=("korelasyon", "sum"),
        oy_sayisi=("rating", "size")
    ).reset_index()

    tahminler["predicted_rating"] = (
        kullanici_ortalamalari[hedef_kullanici] +
        tahminler["weighted_sum"] / tahminler["similarity_sum"]
    )

    toplam_oylar = tahminler["movieId"].map(train_puanlar.groupby("movieId").size())

    return tahminler[
        (tahminler["oy_sayisi"] >= min_oy) & (toplam_oylar >= oy_siniri)
    ].reset_index(drop=True)


def komsulari_sec_ve_tahmin_et(korelasyonlar_df, train_puanlar, hedef_kullanici,
                               komsu_sayisi=40, min_oy=5, oy_siniri=50, aday_sayisi=100):
    """
    Önce 10'dan fazla ortak filmi olan kullanıcılarla denenir. Hedefin izlemediği
    en az aday_sayisi film için tahmin çıkmazsa ortak film sınırı 5'e indirilir.
    """
    kullanici_ortalamalari = train_puanlar.groupby("userId")["rating"].mean()
    izlenen_idler = train_puanlar.loc[train_puanlar["userId"] == hedef_kullanici, "movieId"]

    for en_az_ortak_film in [10, 5]:
        havuz = komsu_havuzu_olustur(korelasyonlar_df, en_az_ortak_film)
        tahminler = film_puanlarini_tahmin_et(
            havuz, train_puanlar, kullanici_ortalamalari,
            hedef_kullanici, komsu_sayisi, min_oy, oy_siniri)

        if (~tahminler["movieId"].isin(izlenen_idler)).sum() >= aday_sayisi:
            break

    if tahminler.empty:
        raise ValueError(f"Kullanıcı {hedef_kullanici} için benzer kullanıcı bulunamadı.")

    print("\nOrtak film şartı (bundan fazla):", en_az_ortak_film)
    print("Benzer kullanıcı havuzu:", len(havuz))
    print("Film başına en fazla komşu sayısı:", komsu_sayisi)
    print("Tahmin yapılabilen film sayısı:", len(tahminler))
    print(havuz.head(10))

    return havuz, tahminler


#*********************************************************
# 7. ANA FONKSİYON
#*********************************************************
def user_based_modelini_calistir_v2(
    film_yolu="dataset1m/movies.dat",
    puan_yolu="dataset1m/ratings.dat",
    train_orani=0.70,
    seed=42,
    rasgele_kullanici=25,
    min_degerlendirme=100,
    bias=0.4,
    komsu_sayisi=40,   # film başına en fazla komşu
    min_oy=5,          # tahmin için gereken en az komşu oyu
    oy_siniri=100       # film toplamda bundan fazla oy almış olmalı
):
    print("\nUSER BASED MODEL V2 ÇALIŞIYOR...")
    filmler, puanlar = veriyi_oku(film_yolu, puan_yolu)
    train_puanlar, test_puanlar = kullanici_bazli_train_test_ayir(
        puanlar,
        train_orani=train_orani,
        seed=seed
    )

    print("\nTOPLAM VERİ SAYISI:", len(puanlar))
    print("********************************************************")
    veri_ozeti_yazdir(train_puanlar, "TRAIN VERİSİ")
    veri_ozeti_yazdir(test_puanlar, "TEST VERİSİ")

    #*********************************************************
    # 8. TRAIN VERİSİNİN MODEL İÇİN HAZIRLANMASI
    #*********************************************************

    egitim = train_puanlar[["userId", "movieId", "rating"]]
    print("EĞİTİM VERİSİ İÇİN:")
    print('\n{} tane kullanicidan {} satir verisi vardir'.format(
        egitim["userId"].nunique(), len(egitim)))

    print("Toplam yapılan puanlama sayısı:", egitim.shape[0])
    print("Benzersiz kullanıcı sayısı:", egitim["userId"].nunique())
    print("Benzersiz film sayısı:", egitim["movieId"].nunique())
    print("Maksimum oy değeri:", egitim["rating"].max())
    print("Minimum oy değeri:", egitim["rating"].min())

    # Filmler ile yalnızca TRAIN puanlarını birleştirme
    birlesik_tablo = filmler.merge(train_puanlar, how="left", on="movieId")
    birlesik_tablo.info()

    #*********************************************************
    # 9. FİLM DEĞERLENDİRME SAYILARININ HESAPLANMASI
    #*********************************************************

    filmlerin_degerlendirme_sayilari = (
        train_puanlar.groupby("movieId").size().reset_index(name="count"))
    
    filmlerin_degerlendirme_sayilari = filmlerin_degerlendirme_sayilari.merge(
        filmler[["movieId", "title"]], on="movieId", how="left")

    print("\nEn çok değerlendirilen filmler:")
    print("-----------------------------------")
    print(filmlerin_degerlendirme_sayilari.sort_values("count", ascending=False).head(10))

    # 100'den az değerlendirme alan filmler

    yetersiz_degerlendirilmis_filmler = filmlerin_degerlendirme_sayilari[
        filmlerin_degerlendirme_sayilari["count"] < min_degerlendirme]["movieId"]

    # En az 100 değerlendirme alan filmler
    yeterli_degerlendirilmis_filmler = birlesik_tablo[
        ~birlesik_tablo["movieId"].isin(yetersiz_degerlendirilmis_filmler)]

    print("\nYetersiz değerlendirilen kayıt sayısı:",
          len(birlesik_tablo[birlesik_tablo["movieId"].isin(yetersiz_degerlendirilmis_filmler)]))

    print("Yeterli değerlendirilen kayıt sayısı:",
          len(yeterli_degerlendirilmis_filmler))

    #*********************************************************
    # 10. KULLANICI-FİLM MATRİSİ
    #*********************************************************

    kullanici_film_matrisi = yeterli_degerlendirilmis_filmler.pivot_table(
        index="userId", columns="title", values="rating"
    )

    #print("\nKullanıcı-film matrisi:")
    #print(kullanici_film_matrisi.sample())
    #print(kullanici_film_matrisi.columns[kullanici_film_matrisi.notna().any()])
    #print(kullanici_film_matrisi.shape)

    #*********************************************************
    # 11. AZ POPÜLER FİLMLERİN İNCELENMESİ
    #*********************************************************

    az_populer_filmler = birlesik_tablo[
        birlesik_tablo["movieId"].isin(yetersiz_degerlendirilmis_filmler)]

    print("\nAz popüler film kayıt sayısı:", len(az_populer_filmler))

    bes_puan_alan_filmler = az_populer_filmler[
        az_populer_filmler["rating"] == 5]

    print("5 puan alan az popüler film kayıt sayısı:", len(bes_puan_alan_filmler))

    bes_puan_alan_film_sayilari = (
        bes_puan_alan_filmler.groupby("title")
        .size()
        .sort_values(ascending=False)
        .reset_index(name="bes_puan_alma_sayisi"))

    print("5 Puan Alan Filmler:")
    print("------------------------------\n")
    print(bes_puan_alan_film_sayilari)

    kullanici_film_df_yetersiz = az_populer_filmler.pivot_table(
        index="userId",
        columns="title",
        values="rating")

    #*********************************************************
    # 12. POPÜLERLİK KATSAYILARI
    #*********************************************************

    popularite_tablosu = (
        train_puanlar.groupby("movieId").size().reset_index(name="popularite"))

    popularite_tablosu = popularite_tablosu.merge(
        filmler[["movieId", "title"]],
        on="movieId", how="left").sort_values("popularite", ascending=False)
    
    print("\nPopülerlik tablosu:")
    print(popularite_tablosu.head(10))
    popularite_tablosu.info()

    normalize_popularite_tablosu = normalize_populerlik(popularite_tablosu)
    normalize_popularite_tablosu = normalize_popularite_tablosu.reset_index(drop=True)

    print("\nNormalize Popülerlik tablosu:")
    print(normalize_popularite_tablosu.head(10))

    #*********************************************************
    # 13. TAVSİYE YAPILACAK KULLANICININ BELİRLENMESİ
    #*********************************************************

    if rasgele_kullanici not in kullanici_film_matrisi.index:
        raise ValueError("Hedef kullanıcı Train verisinde yeterli değerlendirmeye sahip değil.")

    rasgele_kullanici_film_matrisi = kullanici_film_matrisi.loc[[rasgele_kullanici]]

    izlenen_filmler = (
        rasgele_kullanici_film_matrisi.columns[
            rasgele_kullanici_film_matrisi.notna().any()].to_list())

    #*********************************************************
    # 14. ORTAK FİLM İZLEYEN KULLANICILARIN BULUNMASI
    #*********************************************************

    izlenen_filmler_df = kullanici_film_matrisi[izlenen_filmler]

    # sutunlarda ki benzersiz film sayisi = rasgele kullanıcının izlediği film sayisi

    kullanici_film_sayisi = izlenen_filmler_df.T.notnull().sum().reset_index()
    kullanici_film_sayisi.columns = ["userId", "film_sayisi"]

    print("\nOrtak film sayıları:")
    print("Rasgele kullanıcının izlediği film sayısı:", len(izlenen_filmler))

    #herhangi bir kullanıcının hedef kullanıcıyla değerlendirdiği maksimum ortak film sayısı

    max_ortak_film_sayilari = kullanici_film_sayisi[
        kullanici_film_sayisi["userId"] != rasgele_kullanici].sort_values("film_sayisi", ascending=False)

    print("Rasgele kullanıcıyla en fazla ortak izlenen film sayısı:",
          max(max_ortak_film_sayilari["film_sayisi"]))

    #*********************************************************
    # 15. KORELASYON HESABI
    #*********************************************************

    # Hedef kullanıcının kendisi hariç diğer kullanıcıların ortak film sayıları
    diger_kullanici_sayilari = kullanici_film_sayisi[
        kullanici_film_sayisi["userId"] != rasgele_kullanici].copy()

    # Her kullanıcının hedef kullanıcı ile Pearson korelasyonu
    # Yalnızca ikisinin de puanladığı ortak filmler üzerinden hesaplanır.
    # 5 veya daha az ortak filmi olanlar havuza hiç giremeyeceği için hesaplanmaz.
    aday_idler = diger_kullanici_sayilari.loc[
        diger_kullanici_sayilari["film_sayisi"] > 5, "userId"]

    # Ortak filmlerin hepsine aynı puanı verenlerin korelasyonu NaN çıkar (havuzda elenir)
    with np.errstate(invalid="ignore", divide="ignore"):
        korelasyonlar = izlenen_filmler_df.loc[aday_idler].T.corrwith(
            izlenen_filmler_df.loc[rasgele_kullanici])

    hedef_korelasyonlar = diger_kullanici_sayilari.merge(
        korelasyonlar.rename_axis("userId").reset_index(name="korelasyon"),
        on="userId", how="inner")

    print("\nRasgele Kullanıcının diğer kullanıcılar ile korelasyonları:")
    print("***************************************************************\n")
    print(hedef_korelasyonlar.sort_values("korelasyon", ascending=False).head(10))

    #*********************************************************
    # 16. KOMŞULARIN SEÇİLMESİ VE PUAN TAHMİNİ (V6 yöntemi)
    #*********************************************************

    benzer_kullanicilar, tahminler = komsulari_sec_ve_tahmin_et(
        hedef_korelasyonlar, train_puanlar, rasgele_kullanici,
        komsu_sayisi=komsu_sayisi, min_oy=min_oy, oy_siniri=oy_siniri)

    #*********************************************************
    # 17. POPÜLERLİK CEZASININ UYGULANMASI
    #*********************************************************

    tavsiyeler = tahminler.merge(
        normalize_popularite_tablosu[["movieId", "normalized_pop"]],
        on="movieId", how="inner")

    tavsiyeler["normalized_weighted_rating"] = (
        tavsiyeler["predicted_rating"] -
        tavsiyeler["normalized_pop"] * bias
    )

    #Popülerlik cezası uygulandıktan sonra tahmin puanın 0.5'in altına düşebilir.

    tavsiyeler["normalized_weighted_rating"] = tavsiyeler[
        "normalized_weighted_rating"].clip(0.5, 5.0)

    print("\nTahmin sonuçları:")
    print("***************************************************************\n")
    print(tavsiyeler.head(10))

    #*********************************************************
    # 18. ÖNERİLECEK FİLMLER
    #*********************************************************

    tavsiye_edilecek_filmler = tavsiyeler[
        tavsiyeler["normalized_weighted_rating"] > 3.5
    ].sort_values("normalized_weighted_rating", ascending=False)

    #*********************************************************
    # 19. FİLM İSİMLERİNİN ALINMASI
    #*********************************************************

    user_based_liste = tavsiye_edilecek_filmler.merge(
        filmler[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )[["movieId", "title","normalized_weighted_rating", "genres"]]

    #kullanıcının zaten izlediği filmleri tavsiye listesinden çıkarıyoruz

    user_based_liste = user_based_liste[
        # Kullanıcının eğitim verisinde puanladığı tüm filmler listeden çıkarılır
        ~user_based_liste["movieId"].isin(train_puanlar.loc[train_puanlar["userId"] == rasgele_kullanici, "movieId"])].head(10)
    
    print("\nUser-based önerilen filmler:")
    print("***************************************************************\n")
    print(user_based_liste)

    #*********************************************************
    # 20. SADECE HEDEF KULLANICI İÇİN TEST MODELİNİN HAZIRLANMASI
    #*********************************************************

    # Sadece TRAIN verisinden kullanıcı-film matrisi oluşturuyoruz.
    train_kullanici_film_matrisi = train_puanlar.pivot_table(
        index="userId",
        columns="movieId",
        values="rating"
    )

    # Eğitim tarafındaki mantığa benzer şekilde
    # en az 100 değerlendirme alan filmleri tutuyoruz.
    train_film_sayilari = train_puanlar.groupby("movieId").size()
    yeterli_degerlendirilmis_film_idleri = train_film_sayilari[
        train_film_sayilari >= min_degerlendirme].index
    train_kullanici_film_matrisi = train_kullanici_film_matrisi[yeterli_degerlendirilmis_film_idleri]

    # Popülerlik değerlerini yalnızca TRAIN verisinden hesaplıyoruz.

    popularite_tablosu_eval = train_puanlar.groupby("movieId").size().reset_index(name="popularite")
    normalize_popularite_tablosu_eval = normalize_populerlik(popularite_tablosu_eval)

    #*********************************************************
    # 21. SADECE RASTGELE KULLANICI İÇİN TEST VERİSİNİN ALINMASI
    #*********************************************************

    hedef_kullanici = rasgele_kullanici

    hedef_test_puanlari = test_puanlar[test_puanlar["userId"] == hedef_kullanici].copy()

    print("\n**********************************")
    print(" HEDEF KULLANICI TEST DEĞERLENDİRME ")
    print("**********************************")
    print("Hedef kullanıcı:", hedef_kullanici)
    print("Hedef kullanıcının Testdeki kayıt sayısı:", len(hedef_test_puanlari))

    if hedef_test_puanlari.empty:
        raise ValueError(f"Kullanıcı {hedef_kullanici} için test verisi bulunamadı.")

    if hedef_kullanici not in train_kullanici_film_matrisi.index:
        raise ValueError(f"Kullanıcı {hedef_kullanici} train matrisinde bulunamadı.")

    #*********************************************************
    # 22. HEDEF KULLANICININ TRAIN PROFİLİNİN ALINMASI
    #*********************************************************

    hedef_profil = train_kullanici_film_matrisi.loc[hedef_kullanici]
    train_hedefin_puanladigi_filmler = hedef_profil[hedef_profil.notna()].index

    izlenen_film_sayisi = len(train_hedefin_puanladigi_filmler)

    print("Hedef kullanıcının TRAIN'de puanladığı yeterli film sayısı:", izlenen_film_sayisi)

    if izlenen_film_sayisi == 0:
        raise ValueError(
            f"Kullanıcı {hedef_kullanici} için train tarafında yeterli film bulunamadı."
        )

    #*********************************************************
    # 23. TESTTE KORELASYON HESABI
    #*********************************************************

    # Korelasyon, hedef kullanıcının train'de puanladığı filmler üzerinde hesaplanır.
    ortak_film_df = train_kullanici_film_matrisi[train_hedefin_puanladigi_filmler]

    # Hedef kullanıcı hariç diğer kullanıcıların ortak film sayıları
    diger_kullanici_sayilari = ortak_film_df.notna().sum(axis=1).drop(index=hedef_kullanici)
    diger_kullanici_sayilari = diger_kullanici_sayilari[diger_kullanici_sayilari > 5]

    with np.errstate(invalid="ignore", divide="ignore"):
        korelasyonlar_eval = ortak_film_df.loc[
            diger_kullanici_sayilari.index].T.corrwith(hedef_profil)

    hedef_korelasyonlar_eval = pd.DataFrame({
        "film_sayisi": diger_kullanici_sayilari,
        "korelasyon": korelasyonlar_eval
    }).rename_axis("userId").reset_index()

    print("Korelasyon hesaplanan aday sayısı:",
          hedef_korelasyonlar_eval["korelasyon"].notna().sum())

    #*********************************************************
    # 24. TESTTE KOMŞULARIN SEÇİLMESİ VE PUAN TAHMİNİ (V6 yöntemi)
    #*********************************************************

    benzer_kullanicilar_eval, tum_tahminler = komsulari_sec_ve_tahmin_et(
        hedef_korelasyonlar_eval, train_puanlar, hedef_kullanici,
        komsu_sayisi=komsu_sayisi, min_oy=min_oy, oy_siniri=oy_siniri)

    #*********************************************************
    # 25. HEDEF KULLANICININ TEST FİLMLERİNİN TAHMİNLERİ
    #*********************************************************

    hedef_test_filmleri = hedef_test_puanlari["movieId"].unique()

    film_tahminleri = tum_tahminler[
        tum_tahminler["movieId"].isin(hedef_test_filmleri)].copy()

    if film_tahminleri.empty:
        raise ValueError(
            f"Kullanıcı {hedef_kullanici} için test filmlerine yönelik komşu puanı bulunamadı."
        )

    # TRAIN'den gelen popülerlik bilgisi ekleniyor

    film_tahminleri = film_tahminleri.merge(
        normalize_popularite_tablosu_eval[["movieId", "normalized_pop"]],
        on="movieId",
        how="left"
    )

    film_tahminleri = film_tahminleri.dropna(subset=["normalized_pop"])

    if film_tahminleri.empty:
        raise ValueError(
            f"Kullanıcı {hedef_kullanici} için popülerlik sonrası kullanılabilir tahmin kalmadı."
        )

    #*********************************************************
    # 26. GERÇEK TEST PUANLARI İLE EŞLEŞTİRME
    #*********************************************************

    gercek_puanlar = hedef_test_puanlari[["userId", "movieId", "rating"]].rename(
        columns={"rating": "actual_rating"}
    )

    hedef_test_tahminleri = gercek_puanlar.merge(
        film_tahminleri[["movieId", "predicted_rating", "normalized_pop"]],
        on="movieId",
        how="inner"
    )

    if hedef_test_tahminleri.empty:
        raise ValueError(
            f"Kullanıcı {hedef_kullanici} için gerçek test puanları ile tahminler eşleşmedi."
        )

    #*********************************************************
    # 27. BIAS UYGULAMASI
    #*********************************************************

    hedef_test_tahminleri["predicted_rating"] = (
        hedef_test_tahminleri["predicted_rating"] -
        hedef_test_tahminleri["normalized_pop"] * bias
    )

    hedef_test_tahminleri["predicted_rating"] = np.clip(
        hedef_test_tahminleri["predicted_rating"], 0.5, 5.0
    )

    #*********************************************************
    # 28. DOĞRULUK DEĞERLENDİRME
    #*********************************************************

    kullanici_rmse = rmse_hesapla(
        hedef_test_tahminleri["actual_rating"].to_numpy(),
        hedef_test_tahminleri["predicted_rating"].to_numpy())

    kullanici_ndcg = ndcg_hesapla(
        hedef_test_tahminleri["actual_rating"].to_numpy(),
        hedef_test_tahminleri["predicted_rating"].to_numpy(),
        k=10)

    kullanici_mae = mae_hesapla(
        hedef_test_tahminleri["actual_rating"], 
        hedef_test_tahminleri["predicted_rating"])
    
    kullanici_ap= ap_hesapla(
        hedef_test_tahminleri["actual_rating"], 
        hedef_test_tahminleri["predicted_rating"])

    #*********************************************************
    # 29. SONUÇLAR
    #*********************************************************

    print("\n**********************************")
    print("   KULLANICI BAZLI TEST SONUCU")
    print("**********************************")
    print("Hedef kullanıcı:", hedef_kullanici)
    print("Kullanılan bias:", bias)
    print("Kullanıcıya ait test kayıt sayısı:", len(hedef_test_puanlari))
    print("Tahmin yapılabilen test kayıt sayısı:", len(hedef_test_tahminleri))
    print("Tahmin kapsamı (%):",round(len(hedef_test_tahminleri) / len(hedef_test_puanlari) * 100, 2)if len(hedef_test_puanlari) > 0 else 0)
    print("-------------------------------")
    print("User-based RMSE:", kullanici_rmse)
    print("User-based NDCG@10:", kullanici_ndcg)
    print("User-based MAE:", kullanici_mae)
    print("User-based AP@10:", kullanici_ap)
    print("-------------------------------")
    print("\nİlk tahminler:")
    print("******************************")
    print(hedef_test_tahminleri[["userId", "movieId", "actual_rating", "predicted_rating"]].head(10))
    print("\nUser-based önerilen filmler:")
    print("******************************")
    print(user_based_liste)

    return user_based_liste, kullanici_rmse, kullanici_ndcg


#*********************************************************
# 9. KOŞMA
#*********************************************************
if __name__ == "__main__":
    user_based_liste, kullanici_rmse, kullanici_ndcg = user_based_modelini_calistir_v2()
