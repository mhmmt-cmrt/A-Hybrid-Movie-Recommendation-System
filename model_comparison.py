#*********************************************************
# MODEL KARŞILAŞTIRMASI
#
# User-based v2, item-based v3 ve hibrit modelleri rastgele seçilen 1000 kullanıcıda
# karşılaştırır.
#   1. Doğruluk   : Hangi model filmleri daha doğru sıralıyor?
#   2. Popülerlik : Popülerlik cezası ve niş filmler, önerilen filmlerin
#                   popülerliğini ne kadar düşürüyor?
#   3. SA etkisi  : Hibrit v2'nin listeleri puan, tür ve süre açısından nasıl?
#
# Modelleri 1000 kullanıcı için tek tek çalıştırmak çok uzun süreceğinden aynı formülleri
# burada numpy matrisleriyle yeniden yazdık.
#*********************************************************

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from evaluation_metrics import rmse_hesapla, mae_hesapla, ndcg_hesapla, ap_hesapla
from user_based_recommender_v2 import veriyi_oku, kullanici_bazli_train_test_ayir
from user_based_recommender_v2 import normalize_populerlik
from simulated_annealing import simulated_annealing

#*********************************************************
# 1. AYARLAR (modellerdeki değerlerle aynı)
#*********************************************************
kullanici_sayisi = 1000     # genelleme için rastgele kullanıcı sayısı (hızlı deneme için 100)

bias = 0.4                  # popülerlik ceza katsayısı
komsu_sayisi = 40
min_oy = 5                  # user-based tahmin için en az komşu oyu
min_degerlendirme = 100     # iki modelin önerebileceği filmler
min_nis_oy = 20             # niş film: 20-99 oy
nis_sayisi = 2
aday_sayisi = 100
havuz_boyutu = 100          # hibrit v2: SA'nın seçim yaptığı film sayısı


#*********************************************************
# 2. VERİNİN HAZIRLANMASI
#*********************************************************
def veriyi_hazirla(train_puanlar):
    """
    Train puanlarını numpy matrisine çevirir, ortalamaları ve popülerliği hazırlar.
    Matriste satırlar kullanıcı, sütunlar film. 0 yazan yerde puan yok demektir.
    """
    tablo = train_puanlar.pivot(index="userId", columns="movieId", values="rating")
    populerlik = normalize_populerlik(
        train_puanlar.groupby("movieId").size().reset_index(name="popularite")
    ).set_index("movieId")["normalized_pop"]

    veri = {
        "matris": tablo.fillna(0).to_numpy(dtype=np.float32),
        "kullanicilar": tablo.index,
        "filmler": tablo.columns,
        "kullanici_ort": tablo.mean(axis=1).to_numpy(),
        "film_ort": tablo.mean().to_numpy(),
        "film_oylari": tablo.notna().sum().to_numpy(),
        "populerlik": populerlik.reindex(tablo.columns).to_numpy()
    }
    # En az 100 oy alan filmlerin sütun numaraları
    veri["yeterli"] = np.where(veri["film_oylari"] >= min_degerlendirme)[0]
    # Film benzerlikleri kullanıcıya göre değişmediği için bir kere hesaplamak yetiyor
    veri["film_benzerligi"] = film_benzerligi_hesapla(veri["matris"][:, veri["yeterli"]])
    return veri


def film_bilgilerini_ekle(veri, filmler, sure_yolu="dataset1m/durations.dat"):
    """SA ve liste karşılaştırması için filmlerin tür ve süre bilgisini ekler."""
    sureler = pd.read_csv(sure_yolu, sep="::", engine="python", encoding="utf-8")
    veri["turler"] = filmler.set_index("movieId")["genres"].reindex(veri["filmler"]).to_numpy()
    veri["sureler"] = sureler.set_index("movieId")["runtime"].reindex(veri["filmler"]).to_numpy(dtype=float)


def film_benzerligi_hesapla(x):
    """Bütün film çiftlerinin Pearson korelasyonunu hesaplar."""
    # var matrisi puan verilen yerlerde 1. Matris çarpımlarında bunu kullanınca her film çifti
    # için yalnızca iki filmi de puanlayan kişiler toplanıyor. n, bu kişilerin sayısı
    x = x.astype(float)
    var = (x > 0).astype(float)
    n = var.T @ var
    toplam = x.T @ var
    kare = (x ** 2).T @ var

    with np.errstate(invalid="ignore", divide="ignore"):
        kovaryans = x.T @ x - toplam * toplam.T / n
        varyans = kare - toplam ** 2 / n
        korelasyon = kovaryans / np.sqrt(varyans * varyans.T)

    # Ortak kullanıcı yoksa veya hepsi aynı puanı verdiyse korelasyon tanımsız, 0 sayıyoruz
    korelasyon[(n < 2) | (varyans < 1e-9) | (varyans.T < 1e-9)] = 0
    return np.nan_to_num(korelasyon)


#*********************************************************
# 3. USER-BASED V2 TAHMİNİ (Resnick) VE NİŞ FİLM TAHMİNİ
#*********************************************************
def kullanici_benzerligi_hesapla(veri, hedef):
    """Hedefin diğer kullanıcılarla Pearson korelasyonunu ve ortak film sayılarını hesaplar."""
    # Yalnızca hedefin puanladığı filmlerin sütunları
    filmler = veri["yeterli"][veri["matris"][hedef, veri["yeterli"]] > 0]
    x = veri["matris"][:, filmler].astype(float)
    y = x[hedef].copy()
    ortak = x > 0
    n = ortak.sum(axis=1)
    toplam_x, toplam_y = x.sum(axis=1), ortak @ y

    with np.errstate(invalid="ignore", divide="ignore"):
        kovaryans = x @ y - toplam_x * toplam_y / n
        varyans_x = (x ** 2).sum(axis=1) - toplam_x ** 2 / n
        varyans_y = ortak @ (y ** 2) - toplam_y ** 2 / n
        korelasyon = kovaryans / np.sqrt(varyans_x * varyans_y)

    # Hesaplanamayanlar ve hedefin kendisi komşu olmasın diye NaN yapıyoruz
    korelasyon[(n < 2) | (varyans_x < 1e-9) | (varyans_y < 1e-9)] = np.nan
    korelasyon[hedef] = np.nan
    return korelasyon, n


def resnick_tahmini(veri, hedef, korelasyon, ortak_film):
    """
    User-based tahmini: hedefin ortalaması + komşuların ağırlıklı sapması (Resnick).
    Aynı hesaptan iki sonuç çıkıyor: en az 100 oylu filmler ve niş filmler (20-99 oy).
    """
    filmler = np.where(veri["film_oylari"] >= min_nis_oy)[0]
    izlenmemis = veri["matris"][hedef, filmler] == 0
    yeterli = veri["film_oylari"][filmler] >= min_degerlendirme
    nis_tahmini = None

    # Modeldeki gibi önce 10'dan fazla ortak filmi olanlarla deniyoruz, 100 aday film
    # çıkmazsa sınırı 5'e indiriyoruz
    for en_az_ortak_film in [10, 5]:
        havuz = np.where((korelasyon > 0) & (ortak_film > en_az_ortak_film))[0]
        havuz = havuz[np.argsort(-korelasyon[havuz], kind="stable")]

        # Komşular benzerliğe göre sıralı. Her sütunda yukarıdan aşağı sayarak filmi puanlayan
        # ilk 40 kişiyi seçiyoruz
        puanlar = veri["matris"][np.ix_(havuz, filmler)]
        secili = puanlar > 0
        secili &= np.cumsum(secili, axis=0, dtype=np.int16) <= komsu_sayisi
        sapma = (puanlar - veri["kullanici_ort"][havuz][:, None].astype(np.float32)) * secili
        w = korelasyon[havuz].astype(np.float32)

        with np.errstate(invalid="ignore", divide="ignore"):
            tahmin = veri["kullanici_ort"][hedef] + (w @ sapma) / (w @ secili.astype(np.float32))
        # 5'ten az komşunun puanladığı filme tahmin vermiyoruz
        tahmin[secili.sum(axis=0) < min_oy] = np.nan

        aday = ~np.isnan(tahmin) & izlenmemis
        if nis_tahmini is None and aday.sum() >= aday_sayisi:
            nis_tahmini = tahmin
        if (aday & yeterli).sum() >= aday_sayisi:
            break

    nis_tahmini = tahmin if nis_tahmini is None else nis_tahmini
    # Tahminleri bütün filmlerin olduğu uzun diziye yerleştiriyoruz, tahmin yoksa NaN kalıyor
    sonuclar = []
    for degerler, hangileri in [(tahmin, yeterli), (nis_tahmini, ~yeterli)]:
        tum_filmler = np.full(len(veri["filmler"]), np.nan)
        tum_filmler[filmler[hangileri]] = degerler[hangileri]
        sonuclar.append(tum_filmler)
    return sonuclar


#*********************************************************
# 4. ITEM-BASED V3 TAHMİNİ
#*********************************************************
def item_based_tahmini(veri, hedef):
    """
    Item-based tahmini: filmin ortalaması + kullanıcının benzer 40 filmdeki ağırlıklı sapması.
    Cezasız tahmini döndürür, popülerlik cezası sonradan düşülüyor.
    """
    yeterli = veri["yeterli"]
    puanlar = veri["matris"][hedef, yeterli]
    izlenen = puanlar > 0

    # Negatif korelasyonları 0 yapınca hesaba girmiyorlar
    benzerlik = np.maximum(veri["film_benzerligi"][:, izlenen], 0)
    if izlenen.sum() > komsu_sayisi:
        # Her film için 40. en yüksek benzerliği bulup altında kalanları sıfırlıyoruz
        sinir = -np.partition(-benzerlik, komsu_sayisi - 1, axis=1)[:, [komsu_sayisi - 1]]
        benzerlik = np.where(benzerlik >= sinir, benzerlik, 0)

    sapma = puanlar[izlenen] - veri["film_ort"][yeterli][izlenen]
    with np.errstate(invalid="ignore", divide="ignore"):
        tahmin = veri["film_ort"][yeterli] + benzerlik @ sapma / benzerlik.sum(axis=1)

    tum_filmler = np.full(len(veri["filmler"]), np.nan)
    tum_filmler[yeterli] = tahmin
    return tum_filmler


#*********************************************************
# 5. YARDIMCI FONKSİYONLAR
#*********************************************************
def min_max(x):
    """Değerleri 0-1 arasına getirir. Hepsi aynıysa 0 döndürür."""
    fark = x.max() - x.min()
    return (x - x.min()) / fark if fark > 0 else np.zeros(len(x))


def en_iyiler(skor, uygun, adet=10):
    """Uygun filmler arasından skoru en yüksek olanları seçer."""
    adaylar = np.where(uygun & ~np.isnan(skor))[0]
    return adaylar[np.argsort(-skor[adaylar], kind="stable")][:adet]


def hibrit_liste(ub_liste, ib_liste, ub_skor, ib_skor, w_u):
    """Hibrit v1: iki modelin ilk 10 filmini hybrid_recommender.py'deki gibi birleştirir."""
    skorlar = {}
    for liste, skor, w in [(ub_liste, ub_skor, w_u), (ib_liste, ib_skor, 1 - w_u)]:
        if len(liste) > 0:
            for film, s in zip(liste, min_max(skor[liste])):
                skorlar[film] = skorlar.get(film, 0) + w * s
    return np.array(sorted(skorlar, key=skorlar.get, reverse=True)[:10], dtype=int)


def sa_listesi(veri, ub, ib, w_u, izlenmemis):
    """Hibrit v2: iki modelin ortak filmlerinden en yüksek puanlı 100'ünü SA'ya verir, 10 film seçer."""
    # Bir modelin puan vermediği filmde sonuç NaN çıkıyor, böylece yalnızca ortak filmler kalıyor
    hibrit_puan = w_u * ub + (1 - w_u) * ib
    havuz = en_iyiler(hibrit_puan, izlenmemis, havuz_boyutu)
    if len(havuz) <= 10:
        return havuz

    aday_havuzu = pd.DataFrame({
        "film": havuz,
        "genres": veri["turler"][havuz],
        "hybrid_score": hibrit_puan[havuz],
        "runtime": veri["sureler"][havuz]
    })
    # Ağırlıklar hybrid_recommender_v2 ile aynı
    secilenler, _ = simulated_annealing(aday_havuzu, film_sayisi=10, w_puan=0.5, w_tur=0.3, w_sure=0.2)
    return secilenler["film"].to_numpy()


def tur_sayisi(veri, liste):
    """Listede kaç farklı tür olduğunu sayar."""
    return len(set("|".join(veri["turler"][liste]).split("|")))


#*********************************************************
# 6. KULLANICILARIN DEĞERLENDİRİLMESİ
#*********************************************************
def modelleri_karsilastir(veri, test_puanlar, kullanicilar):
    """
    Her kullanıcı için tahminleri ve öneri listelerini çıkarır, sonra ortalamalarını alır.
    Doğruluk, popülerlik ve 10 filmlik liste tablolarını döndürür.
    """
    test_gruplari = test_puanlar.groupby("userId")
    hatalar, siralama, ozetler = [], [], []
    listeler = {ad: [] for ad in ["User-based (cezasız)", "User-based v2",
                                  "Item-based (cezasız)", "Item-based v3",
                                  "Hibrit v1", "Hibrit v1 + niş", "Hibrit v2 (SA)"]}

    for sira, user_id in enumerate(kullanicilar, start=1):
        if sira % 100 == 0:
            print(f"{sira}/{len(kullanicilar)} kullanıcı tamamlandı")
        if user_id not in test_gruplari.groups:
            continue
        test = test_gruplari.get_group(user_id)
        hedef = veri["kullanicilar"].get_loc(user_id)
        if (veri["matris"][hedef, veri["yeterli"]] > 0).sum() == 0:
            continue

        # İki modelin tahminleri ve popülerlik cezası. Cezasız halleri de karşılaştırma için lazım
        korelasyon, ortak_film = kullanici_benzerligi_hesapla(veri, hedef)
        ub_cezasiz, nis = resnick_tahmini(veri, hedef, korelasyon, ortak_film)
        ub = np.clip(ub_cezasiz - bias * veri["populerlik"], 0.5, 5.0)
        ib_cezasiz = item_based_tahmini(veri, hedef)
        ib_ham = ib_cezasiz - bias * veri["populerlik"]
        ib = np.clip(ib_ham, 0.5, 5.0)

        # --- Doğruluk ---
        # Karşılaştırma adil olsun diye yalnızca iki modelin de tahmin ettiği test filmlerine bakıyoruz
        sutun = veri["filmler"].get_indexer(test["movieId"])
        gercek = test["rating"].to_numpy(dtype=float)[sutun >= 0]
        sutun = sutun[sutun >= 0]
        var = ~np.isnan(ub[sutun]) & ~np.isnan(ib[sutun])
        gercek, test_filmleri = gercek[var], sutun[var]
        if len(gercek) < 2:
            continue

        ub_t, ib_t = ub[test_filmleri], ib[test_filmleri]
        # Hibrit ağırlıkları her kullanıcının kendi RMSE'sinden. 1e-6, sıfıra bölmeyi önlüyor
        rmse_u = max(rmse_hesapla(gercek, ub_t), 1e-6)
        rmse_i = max(rmse_hesapla(gercek, ib_t), 1e-6)
        w_u = (1 / rmse_u) / (1 / rmse_u + 1 / rmse_i)
        hibrit_t = w_u * min_max(ub_t) + (1 - w_u) * min_max(ib_t)

        hatalar.append(np.column_stack([gercek, ub_t, ib_t]))

        # NDCG@10 ve MAP@10 için en az 10 test filmi ve en az bir beğenilen (4-5 puan) film gerekiyor,
        # bu yüzden bu iki ölçüt 1000'den az kullanıcıyla hesaplanıyor
        if len(gercek) >= 10 and (gercek >= 4).any():
            for ad, skor in [("User-based v2", ub_t), ("Item-based v3", ib_t), ("Hibrit v1", hibrit_t)]:
                siralama.append({"model": ad, "userId": user_id,
                                 "NDCG@10": ndcg_hesapla(gercek, skor, k=10),
                                 "MAP@10": ap_hesapla(gercek, skor, k=10)})

        # --- Kullanıcıya önerilen listeler ---
        izlenmemis = veri["matris"][hedef] == 0
        ub_liste = en_iyiler(ub, izlenmemis)
        ib_liste = en_iyiler(ib_ham, izlenmemis)
        hibrit = hibrit_liste(ub_liste, ib_liste, ub, ib, w_u)

        # Niş filmlerde test'te izledikleri de çıkarılıyor (niche_recommender.py ile aynı)
        tum_izlenenler = np.zeros(len(veri["filmler"]), dtype=bool)
        tum_izlenenler[sutun] = True
        nis_uygun = izlenmemis & ~tum_izlenenler
        nis_filmler = en_iyiler(nis, nis_uygun, nis_sayisi)

        listeler["User-based (cezasız)"].append(en_iyiler(ub_cezasiz, izlenmemis))
        listeler["User-based v2"].append(ub_liste)
        listeler["Item-based (cezasız)"].append(en_iyiler(ib_cezasiz, izlenmemis))
        listeler["Item-based v3"].append(ib_liste)
        listeler["Hibrit v1"].append(hibrit)
        listeler["Hibrit v1 + niş"].append(np.concatenate([hibrit, nis_filmler]).astype(int))
        sa = sa_listesi(veri, ub, ib, w_u, izlenmemis)
        listeler["Hibrit v2 (SA)"].append(sa)

        # --- 10 filmlik listelerin toplam puanı, tür sayısı ve süresi ---
        dort_liste = {"User-based v2": ub_liste, "Item-based v3": ib_liste,
                      "Hibrit v1": hibrit, "Hibrit v2 (SA)": sa}
        if min(len(liste) for liste in dort_liste.values()) == 10:
            # Yöntemlerin kendi puanları farklı ölçekte olduğu için dört listeyi de aynı hibrit puanla
            # ölçüyoruz. User-based puanı olmayan filmde item-based puanını kullanıyoruz
            film_puani = w_u * ub + (1 - w_u) * ib
            film_puani = np.where(np.isnan(film_puani), ib, film_puani)
            for ad, liste in dort_liste.items():
                ozetler.append({"model": ad,
                                "toplam_puan": film_puani[liste].sum(),
                                "benzersiz_tur": tur_sayisi(veri, liste),
                                "toplam_sure": veri["sureler"][liste].sum()})

    # Doğruluk tablosu. RMSE ve MAE bütün test puanları üzerinden, NDCG ve MAP kullanıcı ortalaması.
    # Hibritin sıralama puanı 0-1 arasında olduğu için RMSE ve MAE'si yok
    hatalar = np.vstack(hatalar)
    siralama = pd.DataFrame(siralama, columns=["model", "userId", "NDCG@10", "MAP@10"])
    dogruluk = siralama.groupby("model")[["NDCG@10", "MAP@10"]].mean().reindex(
        ["User-based v2", "Item-based v3", "Hibrit v1"])
    dogruluk.insert(0, "RMSE", [rmse_hesapla(hatalar[:, 0], hatalar[:, 1]),
                                rmse_hesapla(hatalar[:, 0], hatalar[:, 2]), np.nan])
    dogruluk.insert(1, "MAE", [mae_hesapla(hatalar[:, 0], hatalar[:, 1]),
                               mae_hesapla(hatalar[:, 0], hatalar[:, 2]), np.nan])

    # Popülerlik tablosu
    # ort_oy: önerilen filmlerin ortalama oy sayısı, farkli_film: herkese önerilen toplam değişik film
    oylar = veri["film_oylari"]
    populerlik = pd.DataFrame({
        ad: {
            "ort_oy": np.mean([oylar[l].mean() for l in liste if len(l) > 0]),
            "nis_film_%": np.mean([(oylar[l] < min_degerlendirme).mean() * 100 for l in liste if len(l) > 0]),
            "farkli_film": len(set(np.concatenate(liste)))
        } for ad, liste in listeler.items()
    }).T
    populerlik["farkli_film"] = populerlik["farkli_film"].astype(int)

    # Liste tablosu: 10 filmlik listelerin ortalaması
    ozetler = pd.DataFrame(ozetler)
    liste_ozeti = ozetler.groupby("model", sort=False).mean()
    liste_ozeti.attrs["kullanici"] = len(ozetler) // len(liste_ozeti)

    return dogruluk, populerlik, len(hatalar), siralama, liste_ozeti


def hibrit_farki_yazdir(siralama):
    """
    Hibrit v1'in NDCG'si diğer modellerden gerçekten farklı mı diye bakar.
    Aralık 0'ı içeriyorsa fark tesadüf olabilir.
    """
    tablo = siralama.pivot(index="userId", columns="model", values="NDCG@10")
    rastgelelik = np.random.default_rng(0)

    print("\nHİBRİT V1 NDCG@10 FARKI (+ hibrit daha iyi)")
    for model in ["User-based v2", "Item-based v3"]:
        # Bootstrap: kullanıcıları 2000 kere yeniden örnekleyip farkın ortalamasını alıyoruz.
        # Bu ortalamaların %95'inin düştüğü aralık güven aralığı oluyor
        fark = (tablo["Hibrit v1"] - tablo[model]).to_numpy()
        ornekler = rastgelelik.choice(fark, size=(2000, len(fark))).mean(axis=1)
        alt, ust = np.percentile(ornekler, [2.5, 97.5])
        print(f"{model:<14}: {fark.mean():+.4f}  [{alt:+.4f}, {ust:+.4f}]")


#*********************************************************
# 7. SONUÇLARIN YAZDIRILMASI VE ÇİZİLMESİ
#*********************************************************
def sonuclari_yazdir(baslik, dogruluk, populerlik, film_sayisi, siralama, liste_ozeti):
    """Üç sonuç tablosunu yazdırır."""
    print("\n******************************************************")
    print(f" {baslik}")
    print("******************************************************")
    print(f"DOĞRULUK ({film_sayisi} test puanı, sıralama ölçütleri {siralama['userId'].nunique()} kullanıcı)")
    print(dogruluk.round(4).astype(object).fillna("-").to_string())
    print("\nÖNERİLEN FİLMLERİN POPÜLERLİĞİ")
    print(populerlik.round(1).to_string())
    print(f"\n10 FİLMLİK LİSTELER ({liste_ozeti.attrs['kullanici']} kullanıcının ortalaması)")
    print(liste_ozeti.round(2).to_string())


# Grafikler IEEE şablonuna göre: tek sütun genişliği 3.5 inç, Times New Roman, 8 punto
yazi_ayarlari = {"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                 "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                 "xtick.labelsize": 8, "ytick.labelsize": 8, "hatch.linewidth": 0.8}

renkler = {"User-based (cezasız)": "#b9b8b2", "User-based v2": "#257de0",
           "Item-based (cezasız)": "#b9b8b2", "Item-based v3": "#f47230",
           "Hibrit v1": "#00b894", "Hibrit v1 + niş": "#00b894", "Hibrit v2 (SA)": "#7b3fb5"}


def panel_ciz(ax, degerler, baslik, bicim, bosluk):
    """Bir ölçütü yatay çubuklarla çizer."""
    cubuklar = ax.barh(degerler.index, degerler, height=0.68, color=[renkler[ad] for ad in degerler.index])
    for ad, cubuk in zip(degerler.index, cubuklar):
        if "niş" in ad:
            cubuk.set_hatch("////")
            cubuk.set_edgecolor("white")
    ax.bar_label(cubuklar, fmt=bicim, padding=2)
    ax.set_title(baslik, loc="left")
    ax.invert_yaxis()
    ax.set_xlim(0, degerler.max() * bosluk)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)


def dik_panel_ciz(ax, degerler, baslik):
    """Bir ölçütü dik çubuklarla çizer."""
    # Uzun isimler üst üste binmesin diye iki satıra bölüyoruz
    isimler = [ad.replace("-", "-\n") if "-" in ad else ad.replace(" ", "\n") for ad in degerler.index]
    cubuklar = ax.bar(isimler, degerler, width=0.6, color=[renkler[ad] for ad in degerler.index])
    ax.bar_label(cubuklar, fmt="%.3f", padding=2)
    ax.set_title(baslik, loc="left")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, axis="y", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)          # kılavuz çizgileri çubukların arkasında kalır
    ax.tick_params(axis="x", length=0)
    ax.spines[["top", "right"]].set_visible(False)


def model_grafigi_ciz(dogruluk, populerlik, dosya_adi):
    """1. grafik: sıralama başarısı, popülerlik ve farklı film sayısı."""
    # Hibrit v2 bu grafikte yok, değerleri popülerlik tablosunda duruyor
    populerlik = populerlik.drop(index="Hibrit v2 (SA)")

    with plt.rc_context(yazi_ayarlari):
        fig = plt.figure(figsize=(3.5, 3.9), layout="constrained")
        ust, alt = fig.subfigures(2, 1, height_ratios=[1.15, 1.25], hspace=0.04)

        # Üst: sıralama başarısı (dik çubuklar)
        sol, sag = ust.subplots(1, 2)
        dik_panel_ciz(sol, dogruluk["NDCG@10"], "(a) NDCG@10")
        dik_panel_ciz(sag, dogruluk["MAP@10"], "(b) MAP@10")

        # Alt: popülerlik ve farklı film sayısı (yatay çubuklar)
        sol, sag = alt.subplots(1, 2)
        panel_ciz(sol, populerlik["ort_oy"], "(c) Ortalama oy", "%.0f", 1.35)
        panel_ciz(sag, populerlik["farkli_film"], "(d) Farklı film", "%.0f", 1.35)
        sag.set_yticklabels([])         # isimler soldaki panelde yazılı

        plt.savefig(dosya_adi, dpi=600)
        print("Grafik kaydedildi:", dosya_adi)


def sa_grafigi_ciz(liste_ozeti, dosya_adi):
    """2. grafik: dört yöntemin 10 filmlik listelerinin puanı, tür sayısı ve süresi."""
    with plt.rc_context(yazi_ayarlari):
        fig, eksenler = plt.subplots(3, 1, figsize=(3.5, 3.9))
        panel_ciz(eksenler[0], liste_ozeti["toplam_puan"], "(a) Toplam puan (yüksek olan iyi)", "%.2f", 1.15)
        panel_ciz(eksenler[1], liste_ozeti["benzersiz_tur"], "(b) Benzersiz tür (yüksek olan iyi)", "%.1f", 1.15)
        panel_ciz(eksenler[2], liste_ozeti["toplam_sure"], "(c) Toplam süre, dk (düşük olan iyi)", "%.0f", 1.15)

        plt.tight_layout(pad=0.3, h_pad=1.0)
        plt.savefig(dosya_adi, dpi=600)
        print("Grafik kaydedildi:", dosya_adi)


#*********************************************************
# 8. KOŞMA
#*********************************************************
if __name__ == "__main__":
    baslangic = time.time()
    print("Veri hazırlanıyor...")
    filmler, puanlar = veriyi_oku("dataset1m/movies.dat", "dataset1m/ratings.dat")
    train_puanlar, test_puanlar = kullanici_bazli_train_test_ayir(puanlar, train_orani=0.70, seed=42)
    veri = veriyi_hazirla(train_puanlar)
    film_bilgilerini_ekle(veri, filmler)

    # Tohum sabit olduğu için her çalıştırmada aynı kullanıcılar seçiliyor
    print(f"\n{kullanici_sayisi} rastgele kullanıcı değerlendiriliyor...")
    rastgele_kullanicilar = np.random.default_rng(0).choice(
        puanlar["userId"].unique(), size=kullanici_sayisi, replace=False)
    sonuc = modelleri_karsilastir(veri, test_puanlar, rastgele_kullanicilar)
    sonuclari_yazdir(f"GENEL SONUÇ ({kullanici_sayisi} rastgele kullanıcı)", *sonuc)
    hibrit_farki_yazdir(sonuc[3])
    model_grafigi_ciz(sonuc[0], sonuc[1], "grafik_1_model_karsilastirmasi.png")
    sa_grafigi_ciz(sonuc[4], "grafik_2_sa_etkisi.png")

    print(f"\nToplam süre: {time.time() - baslangic:.0f} saniye")
    plt.show()
