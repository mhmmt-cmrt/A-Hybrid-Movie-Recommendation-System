import numpy as np

# *********************************************************
# SIMULATED ANNEALING (BENZETİLMİŞ TAVLAMA) İLE 10 FİLM SEÇİMİ
# *********************************************************
# 100 filmlik aday havuzundan 10 filmlik bir liste seçer. Listenin toplam puanı ve
# tür sayısı yüksek, toplam süresi kısa olsun istiyoruz:
#
#   amaç = w_puan * puan + w_tur * tür - w_sure * süre
#
# Puana göre sıralamak burada yetmiyor, çünkü bir filmin listeye yeni tür katıp katmadığı
# listedeki diğer filmlere bağlı. 100 filmden 10 film seçmenin yaklaşık 17 trilyon yolu
# olduğu için hepsini tek tek denemek de mümkün değil. Bu yüzden SA kullandık.


# *********************************************************
# 1. AMAÇ FONKSİYONU
# *********************************************************

def verileri_hazirla(aday_havuzu, film_sayisi):
    """
    Havuzdaki puan, süre ve tür bilgilerini numpy dizisine çevirir. SA aynı hesabı
    20000 kere yapıyor, numpy ile bu hesap daha hızlı.
    """
    puanlar = aday_havuzu["hybrid_score"].to_numpy(dtype=float)
    sureler = aday_havuzu["runtime"].to_numpy(dtype=float)
    # Her satır bir film, her sütun bir tür. Film o türdeyse 1, değilse 0
    turler = aday_havuzu["genres"].str.get_dummies(sep="|").to_numpy()

    # Min-max için sınırlar: bu havuzdan 10 film seçince toplam en az ve en çok kaç olabilir?
    # En küçük 10 değerin toplamı alt sınır, en büyük 10 değerin toplamı üst sınır oluyor
    puan_sirali = np.sort(puanlar)
    sure_sirali = np.sort(sureler)

    return {
        "puanlar": puanlar,
        "sureler": sureler,
        "turler": turler,
        "puan_min": puan_sirali[:film_sayisi].sum(),
        "puan_max": puan_sirali[-film_sayisi:].sum(),
        "sure_min": sure_sirali[:film_sayisi].sum(),
        "sure_max": sure_sirali[-film_sayisi:].sum()
    }


def min_max(toplam, en_kucuk, en_buyuk):
    """
    Toplamı 0-1 arasına getirir. Toplam puan 46, toplam süre 1100 gibi değerler olduğu için
    doğrudan toplasaydık süre diğer iki hedefi ezerdi.
    """
    # Havuzdaki bütün değerler aynıysa sıfıra bölme olmasın
    if en_buyuk == en_kucuk:
        return 0
    return (toplam - en_kucuk) / (en_buyuk - en_kucuk)


def amac_hesapla(liste, veri, w_puan, w_tur, w_sure):
    """
    Bir listenin ne kadar iyi olduğunu tek sayıyla verir, büyük olan daha iyi.
    Süre az olsun istediğimiz için formülde eksi ile yer alıyor.
    """
    puan = min_max(veri["puanlar"][liste].sum(), veri["puan_min"], veri["puan_max"])
    sure = min_max(veri["sureler"][liste].sum(), veri["sure_min"], veri["sure_max"])
    # any(axis=0): tür listedeki en az bir filmde varsa sayılır. Havuzdaki tür sayısına bölünüyor
    tur = veri["turler"][liste].any(axis=0).sum() / veri["turler"].shape[1]

    return w_puan * puan + w_tur * tur - w_sure * sure


# *********************************************************
# 2. SIMULATED ANNEALING
# *********************************************************

def simulated_annealing(aday_havuzu, film_sayisi=10,
                        w_puan=0.5, w_tur=0.3, w_sure=0.2,
                        baslangic_sicakligi=0.1, bitis_sicakligi=0.0005,
                        adim_sayisi=20000, seed=42):
    """
    Amaç değeri en yüksek 10 filmlik listeyi arar. Her adımda listeden bir filmi değiştirir
    ve yeni listeyi kabul edip etmeyeceğine karar verir.
    Döndürdükleri: seçilen filmler, listenin amaç değeri
    """
    rng = np.random.default_rng(seed)
    veri = verileri_hazirla(aday_havuzu, film_sayisi)

    # Başlangıç çözümü: havuz puana göre sıralı geldiği için ilk 10 satır en yüksek puanlı 10 film
    liste = np.arange(film_sayisi)
    disaridakiler = np.arange(film_sayisi, len(aday_havuzu))
    amac = amac_hesapla(liste, veri, w_puan, w_tur, w_sure)
    # SA arada kötü listelere de geçtiği için şimdiye kadarki en iyiyi ayrıca saklıyoruz
    en_iyi_liste, en_iyi_amac = liste.copy(), amac

    # Geometrik soğutma: sıcaklık her adımda aynı oranla çarpılıyor. Oranı, 20000 adımın
    # sonunda tam bitiş sıcaklığına inecek şekilde hesapladık
    sicaklik = baslangic_sicakligi
    sogutma_orani = (bitis_sicakligi / baslangic_sicakligi) ** (1 / adim_sayisi)

    for _ in range(adim_sayisi):
        # Komşu çözüm: listeden rastgele bir film çıkıyor, yerine havuzdan rastgele bir film giriyor
        cikan = rng.integers(len(liste))
        giren = rng.integers(len(disaridakiler))
        liste[cikan], disaridakiler[giren] = disaridakiler[giren], liste[cikan]
        yeni_amac = amac_hesapla(liste, veri, w_puan, w_tur, w_sure)

        # Yeni liste daha iyiyse kabul ediyoruz. Kötüyse exp(fark / sıcaklık) olasılıkla kabul
        # ediyoruz ki yerel en iyiye takılmasın. Örneğin amaç 0.05 düşüyorsa sıcaklık 0.1 iken
        # kabul olasılığı %61, sona doğru neredeyse sıfır
        fark = yeni_amac - amac
        if fark >= 0 or rng.random() < np.exp(fark / sicaklik):
            amac = yeni_amac
            if amac > en_iyi_amac:
                en_iyi_liste, en_iyi_amac = liste.copy(), amac
        else:
            # Kabul edilmediyse iki filmi eski yerine koyuyoruz
            liste[cikan], disaridakiler[giren] = disaridakiler[giren], liste[cikan]

        # Sıcaklık düştükçe kötü listeler daha zor kabul ediliyor
        sicaklik *= sogutma_orani

    # Numaralardan filmlere dönüyoruz. Havuz sıralı olduğu için liste yine puana göre sıralı çıkıyor
    secilenler = aday_havuzu.iloc[np.sort(en_iyi_liste)].reset_index(drop=True)
    return secilenler, en_iyi_amac
