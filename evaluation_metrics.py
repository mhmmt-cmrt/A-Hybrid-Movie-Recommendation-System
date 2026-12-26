import numpy as np

def ndcg_hesapla(gercek_puanlar, tahmin_puanlari, k=10):
    """
    Verilen gerçek ve tahmin puanlarına göre NDCG@K skorunu hesaplar.
    gercek_puanlar: test verisindeki gerçek puanlar (actual_rating)
    tahmin_puanlari: modelin ürettiği tahmin/skor değerleri
    k: değerlendirilecek ilk K film (varsayılan 10)
    """
    gercek_puanlar = np.asarray(gercek_puanlar, dtype=float)
    tahmin_puanlari = np.asarray(tahmin_puanlari, dtype=float)

    if len(gercek_puanlar) == 0:
        return 0.0

    # Tahmin skorlarına göre büyükten küçüğe sırala ve ilk k filmi al
    tahmin_sirasi = np.argsort(tahmin_puanlari)[::-1][:k]
    sirali_gercekler = gercek_puanlar[tahmin_sirasi]

    #  DCG@k
    indirimler = np.log2(np.arange(2, len(sirali_gercekler) + 2))
    dcg = np.sum((2 ** sirali_gercekler - 1) / indirimler)

    # IDCG@k
    ideal_gercekler = np.sort(gercek_puanlar)[::-1][:k]
    ideal_indirimler = np.log2(np.arange(2, len(ideal_gercekler) + 2))
    idcg = np.sum((2 ** ideal_gercekler - 1) / ideal_indirimler)

    if idcg == 0:
        return 0.0

    return float(dcg / idcg)


import numpy as np

def rmse_hesapla(gercek_degerler, tahmin_degerleri):
    """
    Gerçek puanlar ile tahmin edilen puanlar arasındaki
    Kök Ortalama Kare Hata (RMSE) değerini hesaplar.

    Parametreler:
    gercek_degerler  : test verisindeki gerçek puanlar (actual_rating)
    tahmin_degerleri : modelin ürettiği tahmin puanları (predicted_rating)

    Dönüş:
    float : RMSE değeri (0'a ne kadar yakınsa tahmin o kadar iyidir)
    """
    gercek_degerler = np.asarray(gercek_degerler, dtype=float)
    tahmin_degerleri = np.asarray(tahmin_degerleri, dtype=float)

    if len(gercek_degerler) == 0:
        return 0.0

    hata = gercek_degerler - tahmin_degerleri
    return float(np.sqrt(np.mean(hata ** 2)))



def mae_hesapla(gercek_degerler, tahmin_degerleri):
    """
    Ortalama Mutlak Hata (MAE): tahminlerin gerçek puandan ortalama ne kadar
    saptığını gösterir. 0'a ne kadar yakınsa o kadar iyidir.
    """
    gercek_degerler = np.asarray(gercek_degerler, dtype=float)
    tahmin_degerleri = np.asarray(tahmin_degerleri, dtype=float)

    if len(gercek_degerler) == 0:
        return 0.0

    return float(np.mean(np.abs(gercek_degerler - tahmin_degerleri)))


def ap_hesapla(gercek_puanlar, tahmin_puanlari, k=10, begeni_siniri=4):
    """
    Bir kullanıcı için AP@K. Birden çok kullanıcının ortalaması MAP@K olur.
    Gerçek puanı begeni_siniri ve üstü olan filmler "beğenilmiş" sayılır.
    1'e ne kadar yakınsa, beğenilen filmler o kadar üst sıradadır.
    """
    gercek_puanlar = np.asarray(gercek_puanlar, dtype=float)
    tahmin_puanlari = np.asarray(tahmin_puanlari, dtype=float)

    begenilen = gercek_puanlar >= begeni_siniri
    if begenilen.sum() == 0:
        return 0.0

    # Tahmine göre ilk k film: her sıraya kadar beğenilenlerin oranı
    sira = np.argsort(tahmin_puanlari)[::-1][:k]
    isabet = begenilen[sira]
    kesinlik = np.cumsum(isabet) / np.arange(1, len(isabet) + 1)

    return float(np.sum(kesinlik * isabet) / min(k, begenilen.sum()))
