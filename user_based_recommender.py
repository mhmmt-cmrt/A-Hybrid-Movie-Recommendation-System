#*********************************************************
# USER-BASED MODEL
#*********************************************************

import pandas as pd
import numpy as np
from evaluation_metrics import rmse_hesapla
from evaluation_metrics import ndcg_hesapla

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
# 5. ORTAK KULLANICI SEÇİMİ
#*********************************************************
def ortak_kullanici_secimi_yap(diger_kullanici_sayilari_df, izlenen_sayisi):
    yuzde_80_esik = int(izlenen_sayisi * 80 / 100)

    if yuzde_80_esik > 0:
        yuzde_80_adaylar = diger_kullanici_sayilari_df[
            diger_kullanici_sayilari_df["film_sayisi"] >= yuzde_80_esik
        ]["userId"]
    else:
        yuzde_80_adaylar = pd.Series(dtype=int)

    if not yuzde_80_adaylar.empty:
        gereken_ortak_film_sayisi = yuzde_80_esik
        ortak_film_izleyen_kullanicilar = yuzde_80_adaylar
        secim_yontemi = "%80 Oran"
    else:
        top_8_ortak_degerler = (
            diger_kullanici_sayilari_df["film_sayisi"]
            .dropna()
            .sort_values(ascending=False)
            .unique()[:8]
        )

        if len(top_8_ortak_degerler) > 0:
            gereken_ortak_film_sayisi = int(top_8_ortak_degerler.min())
            ortak_film_izleyen_kullanicilar = diger_kullanici_sayilari_df[
                diger_kullanici_sayilari_df["film_sayisi"] >= gereken_ortak_film_sayisi
            ]["userId"]
            secim_yontemi = "%80 Barajı Sağlanamadı - Diğer Yol (İlk 8 Yüksek Değerin Minimumu)"
        else:
            gereken_ortak_film_sayisi = 0
            ortak_film_izleyen_kullanicilar = pd.Series(dtype=int)
            secim_yontemi = "Aday Bulunamadı"

    ayarlanan_yuzde = (
        round((gereken_ortak_film_sayisi / izlenen_sayisi) * 100, 2)
        if izlenen_sayisi > 0 and gereken_ortak_film_sayisi > 0
        else 0.0
    )

    return ortak_film_izleyen_kullanicilar, gereken_ortak_film_sayisi, ayarlanan_yuzde, secim_yontemi


#*********************************************************
# 6. BENZER KULLANICI SEÇİMİ
#*********************************************************
def benzer_kullanici_sec(hedef_korelasyonlar_df, hedef_kullanici_adi="hedef kullanıcı"):
    aday_esikler = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]
    secilen_esik = None
    benzer_kullanicilar = pd.DataFrame(columns=["Kullanici_id_2", "korelasyon"])

    for esik in aday_esikler:
        bulunan = hedef_korelasyonlar_df[
            hedef_korelasyonlar_df["korelasyon"] >= esik
        ][["Kullanici_id_2", "korelasyon"]].copy()

        if not bulunan.empty:
            benzer_kullanicilar = bulunan
            secilen_esik = esik
            break

    if benzer_kullanicilar.empty:
        benzer_kullanicilar = (
            hedef_korelasyonlar_df
            .dropna(subset=["korelasyon"])
            .sort_values(by="korelasyon", ascending=False)
            .head(10)[["Kullanici_id_2", "korelasyon"]]
            .copy()
        )
        secilen_esik = "Fallback (En Yüksek İlk 10)"

    if benzer_kullanicilar.empty:
        raise ValueError(
            f"{hedef_kullanici_adi} için benzer kullanıcı bulunamadı."
        )

    benzer_kullanicilar = (
        benzer_kullanicilar
        .sort_values(by="korelasyon", ascending=False)
        .rename(columns={"Kullanici_id_2": "userId"})
        .reset_index(drop=True)
    )

    print("\nSeçilen korelasyon eşiği:", secilen_esik)
    print("Benzer kullanıcı sayısı:", len(benzer_kullanicilar))
    print(benzer_kullanicilar.head(10))

    return benzer_kullanicilar, secilen_esik


#*********************************************************
# 7. ANA FONKSİYON
#*********************************************************
def user_based_modelini_calistir(
    film_yolu="dataset1m/movies.dat",
    puan_yolu="dataset1m/ratings.dat",
    train_orani=0.70,
    seed=42,
    rasgele_kullanici=25,
    min_degerlendirme=100,
    bias=0.4
):
    print("\nUSER BASED MODEL ÇALIŞIYOR...")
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
    # 15. EN AZ %80 ORTAK FİLM İZLEYEN KULLANICILAR
    #*********************************************************
    # Hedef kullanıcının kendisi hariç diğer kullanıcıların ortak film sayıları
    # benzerlik hesabında kndisinin hariç tutmak için rasgele_kullanici'yi filtreliyoruz

    diger_kullanici_sayilari = kullanici_film_sayisi[
        kullanici_film_sayisi["userId"] != rasgele_kullanici].copy()

    izlenen_sayisi = len(izlenen_filmler)

    # %80 eşiği (örneğin 10 filmde 8, 84 filmde 67)
    ortak_film_izleyen_kullanicilar, gereken_ortak_film_sayisi, ayarlanan_yuzde, secim_yontemi = ortak_kullanici_secimi_yap(
        diger_kullanici_sayilari, izlenen_sayisi
    )

    print("\n**********************************")
    print("Eğitim İçin benzerlik Orani Seçimi:")
    print("**********************************")
    print("Seçim yöntemi:", secim_yontemi)
    print("Gerekli minimum ortak film sayısı:", gereken_ortak_film_sayisi)
    print("Ayarlanan benzerlik yüzdesi:", f"%{ayarlanan_yuzde}")
    print("Ortak kullanıcı sayısı:", len(ortak_film_izleyen_kullanicilar))

    #*********************************************************
    # 16. KORELASYON HESABI
    #*********************************************************

    # Aday kullanıcıların sırasını koruyarak rasgele_kullanici'yı listeye ekliyoruz
    # Çünkü korelasyon hesabında rasgele_kullanici ile diğer kullanıcıların korelasyonları hesaplanacak
    # benzerlik oranı hesabında listeden çıkarılmıştı

    aday_ve_hedef_id = list(ortak_film_izleyen_kullanicilar)
    print(f"Aday Kullanıcı Sayısı: {len(aday_ve_hedef_id)}")

    if rasgele_kullanici not in aday_ve_hedef_id:
        aday_ve_hedef_id.insert(0, rasgele_kullanici)

    print(f"Aday ve Hedef Kullanıcı Sayısı: {len(aday_ve_hedef_id)}")

    ortak_film_izleyen_kullanicilar_df = izlenen_filmler_df[
        izlenen_filmler_df.index.isin(aday_ve_hedef_id)
    ]

    print("\nOrtak film izleyen kullanıcılar:")
    print(ortak_film_izleyen_kullanicilar_df.head(10))

    korelasyon_matrisi = ortak_film_izleyen_kullanicilar_df.T.corr().unstack().sort_values()
    korelasyon_verisi = pd.DataFrame(korelasyon_matrisi, columns=["korelasyon"])
    korelasyon_verisi.index.names = ['Kullanici_id_1', 'Kullanici_id_2']
    korelasyon_verisi = korelasyon_verisi.reset_index()
    korelasyon_verisi.columns = ["Kullanici_id_1", "Kullanici_id_2", "korelasyon"]

    print("\nRasgele Kullanıcının benzer kullanıcılar ile korelasyonları:")
    print("***************************************************************\n")
    print(korelasyon_verisi[korelasyon_verisi["Kullanici_id_1"] == rasgele_kullanici])

    max_korelasyon = (
        korelasyon_verisi[
            (korelasyon_verisi["Kullanici_id_1"] == rasgele_kullanici) &
            (korelasyon_verisi["Kullanici_id_2"] != rasgele_kullanici)
        ]["korelasyon"].max()).round(3)

    print("\nRasgele kullanıcının en yüksek korelasyon değeri:", max_korelasyon)

    #*********************************************************
    # 17. BENZER KULLANICILARIN SEÇİLMESİ
    #*********************************************************
    # Hedef kullanıcının diğer kullanıcılarla olan korelasyon satırları
    hedef_korelasyonlar = korelasyon_verisi[
        (korelasyon_verisi["Kullanici_id_1"] == rasgele_kullanici) &
        (korelasyon_verisi["Kullanici_id_2"] != rasgele_kullanici)].copy()

    benzer_kullanicilar, secilen_esik = benzer_kullanici_sec(
        hedef_korelasyonlar,
        hedef_kullanici_adi=f"Kullanıcı {rasgele_kullanici}"
    )

    #*********************************************************
    # 18. BENZER KULLANICILARIN TRAIN PUANLAMALARI
    #*********************************************************

    benzer_kullanicilarin_puanlamalari = benzer_kullanicilar.merge(
        train_puanlar[["userId", "movieId", "rating"]],
        on="userId",
        how="inner"
    )

    benzer_kullanicilarin_puanlamalari = normalize_popularite_tablosu[
        ["movieId", "normalized_pop"]
    ].merge(
        benzer_kullanicilarin_puanlamalari[
            ["userId", "movieId", "korelasyon", "rating"]],on="movieId",how="inner")

    print("\nBenzer kullanıcıların puanlamaları:")
    print("***************************************************************\n")
    print(benzer_kullanicilarin_puanlamalari.head(10))

    #*********************************************************
    # 19. AĞIRLIKLI ORTALAMA SCORE
    #*********************************************************

    benzer_kullanicilarin_puanlamalari["weighted_rating"] = (
        benzer_kullanicilarin_puanlamalari["korelasyon"] *
        benzer_kullanicilarin_puanlamalari["rating"]
    )

    #*********************************************************
    # 20. HER FİLM İÇİN AĞIRLIKLI ORTALAMA
    #*********************************************************

    tavsiyeler = benzer_kullanicilarin_puanlamalari.groupby("movieId").agg(
        weighted_sum=("weighted_rating", "sum"),
        similarity_sum=("korelasyon", lambda x: x.abs().sum()),
        normalized_pop=("normalized_pop", "mean")
    )

    tavsiyeler["predicted_rating"] = (
        tavsiyeler["weighted_sum"] / tavsiyeler["similarity_sum"]
    )

    tavsiyeler["normalized_weighted_rating"] = (
        tavsiyeler["predicted_rating"] -
        tavsiyeler["normalized_pop"] * bias
    )

    #Popülerlik cezası uygulandıktan sonra tahmin puanın 0.5'in altına düşebilir.

    tavsiyeler["normalized_weighted_rating"] = tavsiyeler[
        "normalized_weighted_rating"].clip(0.5, 5.0)

    tavsiyeler = tavsiyeler.reset_index()

    print("\nTahmin sonuçları:")
    print("***************************************************************\n")
    print(tavsiyeler.head(10))

    #*********************************************************
    # 21. ÖNERİLECEK FİLMLER
    #*********************************************************

    tavsiye_edilecek_filmler = tavsiyeler[
        tavsiyeler["normalized_weighted_rating"] > 3.5
    ].sort_values("normalized_weighted_rating", ascending=False)

    #*********************************************************
    # 22. FİLM İSİMLERİNİN ALINMASI
    #*********************************************************

    user_based_liste = tavsiye_edilecek_filmler.merge(
        filmler[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )[["movieId", "title","normalized_weighted_rating", "genres"]]

    #kullanıcının zaten izlediği filmleri tavsiye listesinden çıkarıyoruz

    user_based_liste = user_based_liste[
        ~user_based_liste["title"].isin(izlenen_filmler)].head(10)

    print("\nUser-based önerilen filmler:")
    print("***************************************************************\n")
    print(user_based_liste)

    #*********************************************************
    # 23. SADECE HEDEF KULLANICI İÇİN TEST MODELİNİN HAZIRLANMASI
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
    # 24. SADECE RASTGELE KULLANICI İÇİN TEST VERİSİNİN ALINMASI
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
    # 25. HEDEF KULLANICININ TRAIN PROFİLİNİN ALINMASI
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
    # 26. ORTAK FİLM İZLEYEN KULLANICILARIN BULUNMASI
    #*********************************************************

    ortak_film_sayilari = train_kullanici_film_matrisi.loc[
        :, train_hedefin_puanladigi_filmler].notna().sum(axis=1)

    # Hedef kullanıcı hariç diğer kullanıcıların ortak film sayıları
    diger_kullanici_sayilari = ortak_film_sayilari.drop(
        index=hedef_kullanici,errors="ignore").copy()

    diger_kullanici_sayilari_df = diger_kullanici_sayilari.reset_index()
    diger_kullanici_sayilari_df.columns = ["userId", "film_sayisi"]

    izlenen_sayisi = izlenen_film_sayisi

    ortak_film_izleyen_kullanicilar, gereken_ortak_film_sayisi, ayarlanan_yuzde, secim_yontemi = ortak_kullanici_secimi_yap(
        diger_kullanici_sayilari_df, izlenen_sayisi
    )

    print("\n**********************************")
    print("Test İçin benzerlik Oranı Seçimi:")
    print("**********************************")
    print("Seçim yöntemi:", secim_yontemi)
    print("Gerekli minimum ortak film sayısı:", gereken_ortak_film_sayisi)
    print("Ayarlanan benzerlik yüzdesi:", f"%{ayarlanan_yuzde}")
    print("Ortak kullanıcı sayısı:", len(ortak_film_izleyen_kullanicilar))

    #*********************************************************
    # 27. TESTTE KORELASYON HESABI
    #*********************************************************

    # Korelasyon sadece hedef kullanıcı + aday kullanıcılar arasında,
    # hedef kullanıcının train'de puanladığı filmler üzerinde hesaplanır.
  
    aday_kullanici_idleri = [hedef_kullanici] + list(ortak_film_izleyen_kullanicilar)

    ortak_film_df = train_kullanici_film_matrisi.loc[
        train_kullanici_film_matrisi.index.isin(aday_kullanici_idleri),
        train_hedefin_puanladigi_filmler
    ]

    korelasyon_matrisi = ortak_film_df.T.corr()

    if hedef_kullanici not in korelasyon_matrisi.index:
        raise ValueError(f"Kullanıcı {hedef_kullanici} için korelasyon hesaplanamadı.")

    hedef_korelasyonlar_eval = korelasyon_matrisi.loc[hedef_kullanici].drop(
        labels=[hedef_kullanici],
        errors="ignore"
    ).dropna()

    print("Korelasyon hesaplanan aday sayısı:", len(hedef_korelasyonlar_eval))

    if hedef_korelasyonlar_eval.empty:
        raise ValueError(f"Kullanıcı {hedef_kullanici} için korelasyon değeri üretilemedi.")

    #*********************************************************
    # 28. TESTTE BENZER KULLANICILARIN SEÇİLMESİ
    #*********************************************************

    hedef_korelasyonlar_eval_df = hedef_korelasyonlar_eval.reset_index()
    hedef_korelasyonlar_eval_df.columns = ["Kullanici_id_2", "korelasyon"]

    benzer_kullanicilar_eval, secilen_esik = benzer_kullanici_sec(
        hedef_korelasyonlar_eval_df,
        hedef_kullanici_adi=f"Kullanıcı {hedef_kullanici}"
    )

    #*********************************************************
    # 29. HEDEF KULLANICININ TEST FİLMLERİ İÇİN TAHMİN ÜRETİLMESİ
    #*********************************************************

    hedef_test_filmleri = hedef_test_puanlari["movieId"].unique()

    # Benzer kullanıcıların bu filmlere TRAIN'de verdikleri puanları alıyoruz

    komsu_puanlari = benzer_kullanicilar_eval.merge(
        train_puanlar[train_puanlar["movieId"].isin(hedef_test_filmleri)][
            ["userId", "movieId", "rating"]],on="userId",how="inner")

    print("\nKomşuların hedef test filmlerine verdiği train puan sayısı:", len(komsu_puanlari))

    if komsu_puanlari.empty:
        raise ValueError(
            f"Kullanıcı {hedef_kullanici} için test filmlerine yönelik komşu puanı bulunamadı."
        )

    #*********************************************************
    # 30. TESTTE AĞIRLIKLI ORTALAMA SCORE HESABI
    #*********************************************************

    komsu_puanlari["weighted_rating"] = (
        komsu_puanlari["korelasyon"] * komsu_puanlari["rating"]
    )

    #*********************************************************
    # 31. TESTTE HER FİLM İÇİN AĞIRLIKLI ORTALAMA HESABI
    #*********************************************************

    film_tahminleri = komsu_puanlari.groupby("movieId").agg(
        weighted_sum=("weighted_rating", "sum"),
        similarity_sum=("korelasyon", lambda x: x.abs().sum())
    ).reset_index()

    film_tahminleri["predicted_rating"] = (
        film_tahminleri["weighted_sum"] / film_tahminleri["similarity_sum"]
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
    # 32. GERÇEK TEST PUANLARI İLE EŞLEŞTİRME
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
    # 33. BIAS UYGULAMASI
    #*********************************************************

    hedef_test_tahminleri["predicted_rating"] = (
        hedef_test_tahminleri["predicted_rating"] -
        hedef_test_tahminleri["normalized_pop"] * bias
    )

    hedef_test_tahminleri["predicted_rating"] = np.clip(
        hedef_test_tahminleri["predicted_rating"], 0.5, 5.0
    )

    #*********************************************************
    # 34. DOĞRULUK DEĞERLENDİRME
    #*********************************************************

    kullanici_rmse = rmse_hesapla(
        hedef_test_tahminleri["actual_rating"].to_numpy(),
        hedef_test_tahminleri["predicted_rating"].to_numpy()
    )

    kullanici_ndcg = ndcg_hesapla(
        hedef_test_tahminleri["actual_rating"].to_numpy(),
        hedef_test_tahminleri["predicted_rating"].to_numpy(),
        k=10
    )
    print("User-based NDCG@10:", round(kullanici_ndcg, 4))

    #*********************************************************
    # 35. SONUÇLAR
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
    print("-------------------------------")
    print("\nİlk tahminler:")
    print("******************************")
    print(hedef_test_tahminleri[["userId", "movieId", "actual_rating", "predicted_rating"]].head(10))
    print("\nUser-based önerilen filmler:")
    print("******************************")
    print(user_based_liste)

    return user_based_liste, kullanici_rmse, kullanici_ndcg


#*********************************************************
# 9. ÇALIŞTIRILIRSA
#*********************************************************
if __name__ == "__main__":
    user_based_liste, kullanici_rmse, kullanici_ndcg = user_based_modelini_calistir()
