# *********************************************************
# DEĞERLENDİRME ÖLÇÜTLERİ
#
# RMSE ve MAE tahmin edilen puanın ne kadar saptığını ölçer.
# NDCG ve AP ise filmlerin doğru sırada olup olmadığına bakar.
# *********************************************************

import numpy as np

def ndcg_hesapla(gercek_puanlar, tahmin_puanlari, k=10):
    """
    NDCG@K: modelin ilk K filmi doğru sıraya koyup koymadığını ölçer.
    Kullanıcının çok sevdiği filmler ne kadar üstteyse değer 1'e o kadar yakındır.
    """
    gercek_puanlar = np.asarray(gercek_puanlar, dtype=float)
    tahmin_puanlari = np.asarray(tahmin_puanlari, dtype=float)

    if len(gercek_puanlar) == 0:
        return 0.0

    # Tahmin skorlarına göre büyükten küçüğe sırala ve ilk k filmi al
    tahmin_sirasi = np.argsort(tahmin_puanlari)[::-1][:k]
    sirali_gercekler = gercek_puanlar[tahmin_sirasi]

    # DCG: 2^puan - 1 yüksek puanlı filmi öne çıkarıyor (5 puan 31, 4 puan 15 ediyor).
    # log2'ye bölünce alt sıradaki filmin katkısı azalıyor
    indirimler = np.log2(np.arange(2, len(sirali_gercekler) + 2))
    dcg = np.sum((2 ** sirali_gercekler - 1) / indirimler)

    # IDCG: filmler gerçek puana göre kusursuz sıralansaydı çıkacak değer
    ideal_gercekler = np.sort(gercek_puanlar)[::-1][:k]
    ideal_indirimler = np.log2(np.arange(2, len(ideal_gercekler) + 2))
    idcg = np.sum((2 ** ideal_gercekler - 1) / ideal_indirimler)

    # DCG'yi en iyi duruma bölünce sonuç 0-1 arasında oluyor
    if idcg == 0:
        return 0.0

    return float(dcg / idcg)


import numpy as np

def rmse_hesapla(gercek_degerler, tahmin_degerleri):
    """
    RMSE: hataların karesini alıp ortalar, sonra karekökünü alır. 0'a yakın olması iyidir.
    Kare aldığı için büyük hataları MAE'den daha çok cezalandırır.
    """
    gercek_degerler = np.asarray(gercek_degerler, dtype=float)
    tahmin_degerleri = np.asarray(tahmin_degerleri, dtype=float)

    if len(gercek_degerler) == 0:
        return 0.0

    hata = gercek_degerler - tahmin_degerleri
    return float(np.sqrt(np.mean(hata ** 2)))



def mae_hesapla(gercek_degerler, tahmin_degerleri):
    """
    MAE: tahminin gerçek puandan ortalama kaç puan saptığını gösterir.
    Örneğin 0.70 çıkarsa tahminler ortalama 0.70 puan yanılıyor demektir.
    """
    gercek_degerler = np.asarray(gercek_degerler, dtype=float)
    tahmin_degerleri = np.asarray(tahmin_degerleri, dtype=float)

    if len(gercek_degerler) == 0:
        return 0.0

    return float(np.mean(np.abs(gercek_degerler - tahmin_degerleri)))


def ap_hesapla(gercek_puanlar, tahmin_puanlari, k=10, begeni_siniri=4):
    """
    AP@K: beğenilen filmler listenin üst sıralarında mı diye bakar, 1'e yakın olması iyidir.
    Bu değer tek kullanıcı içindir, birçok kullanıcının ortalaması MAP@K olur.
    """
    # Gerçek puanı 4 ve üstü olan filmleri beğenilmiş sayıyoruz
    gercek_puanlar = np.asarray(gercek_puanlar, dtype=float)
    tahmin_puanlari = np.asarray(tahmin_puanlari, dtype=float)

    begenilen = gercek_puanlar >= begeni_siniri
    if begenilen.sum() == 0:
        return 0.0

    # Her sırada, o sıraya kadarki filmlerin kaçta kaçı beğenilmiş (kesinlik)?
    # Örneğin 1. ve 3. film beğenildiyse kesinlikler 1/1 ve 2/3, AP de bunların ortalaması olur
    sira = np.argsort(tahmin_puanlari)[::-1][:k]
    isabet = begenilen[sira]
    kesinlik = np.cumsum(isabet) / np.arange(1, len(isabet) + 1)

    return float(np.sum(kesinlik * isabet) / min(k, begenilen.sum()))
