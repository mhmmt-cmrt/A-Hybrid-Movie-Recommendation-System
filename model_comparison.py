#*********************************************************
# MODEL KARŞILAŞTIRMASI
#
# User-based v2, item-based v3 ve hibrit modeli aynı test filmlerinde
# karşılaştırır. İki soruya cevap arar:
#   1. Doğruluk   : Hangi model filmleri daha doğru sıralıyor?
#   2. Popülerlik : Popülerlik cezası ve niş filmler, önerilen filmlerin
#                   popülerliğini ne kadar düşürüyor?
#
# Sonuçlar rastgele seçilen kullanıcıların ortalamasıdır.
# Hız için tahminler numpy matrisleriyle hesaplanır, formüller modellerle aynıdır.
#*********************************************************

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from evaluation_metrics import rmse_hesapla, mae_hesapla, ndcg_hesapla, ap_hesapla
from user_based_recommender_v2 import veriyi_oku, kullanici_bazli_train_test_ayir
from user_based_recommender_v2 import normalize_populerlik

#*********************************************************
# 1. AYARLAR (modellerdeki değerlerle aynı)
#*********************************************************
kullanici_sayisi = 1000     # genelleme için rastgele kullanıcı sayısı

bias = 0.4                  # popülerlik ceza katsayısı
komsu_sayisi = 40
min_oy = 5                  # user-based tahmin için en az komşu oyu
min_degerlendirme = 100     # iki modelin önerebileceği filmler
min_nis_oy = 20             # niş film: 20-99 oy
nis_sayisi = 2
aday_sayisi = 100


#*********************************************************
# 2. VERİNİN HAZIRLANMASI
#*********************************************************
def veriyi_hazirla(train_puanlar):
    """TRAIN puanlarını numpy matrisine çevirir. Satır: kullanıcı, sütun: film, 0: puan yok"""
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
    veri["yeterli"] = np.where(veri["film_oylari"] >= min_degerlendirme)[0]
    veri["film_benzerligi"] = film_benzerligi_hesapla(veri["matris"][:, veri["yeterli"]])
    return veri


def film_benzerligi_hesapla(x):
    """Film çiftlerinin Pearson korelasyonu (yalnızca iki filmi de puanlayanlar üzerinden)"""
    x = x.astype(float)
    var = (x > 0).astype(float)
    n = var.T @ var
    toplam = x.T @ var
    kare = (x ** 2).T @ var

    with np.errstate(invalid="ignore", divide="ignore"):
        kovaryans = x.T @ x - toplam * toplam.T / n
        varyans = kare - toplam ** 2 / n
        korelasyon = kovaryans / np.sqrt(varyans * varyans.T)

    korelasyon[(n < 2) | (varyans < 1e-9) | (varyans.T < 1e-9)] = 0
    return np.nan_to_num(korelasyon)


#*********************************************************
# 3. USER-BASED V2 TAHMİNİ (Resnick) VE NİŞ FİLM TAHMİNİ
#*********************************************************
def kullanici_benzerligi_hesapla(veri, hedef):
    """Hedefin diğer kullanıcılarla Pearson korelasyonu ve ortak film sayıları"""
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

    korelasyon[(n < 2) | (varyans_x < 1e-9) | (varyans_y < 1e-9)] = np.nan
    korelasyon[hedef] = np.nan
    return korelasyon, n


def resnick_tahmini(veri, hedef, korelasyon, ortak_film):
    """
    Her film için, en benzer 40 kişiye göre puan tahmini.
    Döndürdükleri: en az 100 oylu filmlerin tahmini, niş filmlerin (20-99 oy) tahmini
    """
    filmler = np.where(veri["film_oylari"] >= min_nis_oy)[0]
    izlenmemis = veri["matris"][hedef, filmler] == 0
    yeterli = veri["film_oylari"][filmler] >= min_degerlendirme
    nis_tahmini = None

    # Önce 10'dan fazla ortak filmi olanlar; yeterli film çıkmazsa sınır 5'e iner
    for en_az_ortak_film in [10, 5]:
        havuz = np.where((korelasyon > 0) & (ortak_film > en_az_ortak_film))[0]
        havuz = havuz[np.argsort(-korelasyon[havuz], kind="stable")]

        puanlar = veri["matris"][np.ix_(havuz, filmler)]
        secili = puanlar > 0
        secili &= np.cumsum(secili, axis=0, dtype=np.int16) <= komsu_sayisi
        sapma = (puanlar - veri["kullanici_ort"][havuz][:, None].astype(np.float32)) * secili
        w = korelasyon[havuz].astype(np.float32)

        with np.errstate(invalid="ignore", divide="ignore"):
            tahmin = veri["kullanici_ort"][hedef] + (w @ sapma) / (w @ secili.astype(np.float32))
        tahmin[secili.sum(axis=0) < min_oy] = np.nan

        aday = ~np.isnan(tahmin) & izlenmemis
        if nis_tahmini is None and aday.sum() >= aday_sayisi:
            nis_tahmini = tahmin
        if (aday & yeterli).sum() >= aday_sayisi:
            break

    nis_tahmini = tahmin if nis_tahmini is None else nis_tahmini
    sonuclar = []
    for degerler, hangileri in [(tahmin, yeterli), (nis_tahmini, ~yeterli)]:
        tum_filmler = np.full(len(veri["filmler"]), np.nan)
        tum_filmler[filmler[hangileri]] = degerler[hangileri]
        sonuclar.append(tum_filmler)
    return sonuclar


#*********************************************************
# 4. ITEM-BASED V3 TAHMİNİ (ortalama merkezli)
#*********************************************************
def item_based_tahmini(veri, hedef):
    """Her film için, kullanıcının puanladığı en benzer 40 filme göre puan tahmini"""
    yeterli = veri["yeterli"]
    puanlar = veri["matris"][hedef, yeterli]
    izlenen = puanlar > 0

    benzerlik = np.maximum(veri["film_benzerligi"][:, izlenen], 0)
    if izlenen.sum() > komsu_sayisi:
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
    fark = x.max() - x.min()
    return (x - x.min()) / fark if fark > 0 else np.zeros(len(x))


def en_iyiler(skor, uygun, adet=10):
    """uygun filmler arasından skoru en yüksek olanlar"""
    adaylar = np.where(uygun & ~np.isnan(skor))[0]
    return adaylar[np.argsort(-skor[adaylar], kind="stable")][:adet]


def hibrit_liste(ub_liste, ib_liste, ub_skor, ib_skor, w_u):
    """İki listeyi hybrid_model.py'deki gibi birleştirir"""
    skorlar = {}
    for liste, skor, w in [(ub_liste, ub_skor, w_u), (ib_liste, ib_skor, 1 - w_u)]:
        if len(liste) > 0:
            for film, s in zip(liste, min_max(skor[liste])):
                skorlar[film] = skorlar.get(film, 0) + w * s
    return np.array(sorted(skorlar, key=skorlar.get, reverse=True)[:10], dtype=int)


#*********************************************************
# 6. KULLANICILARIN DEĞERLENDİRİLMESİ
#*********************************************************
def modelleri_karsilastir(veri, test_puanlar, kullanicilar):
    test_gruplari = test_puanlar.groupby("userId")
    hatalar, siralama = [], []
    listeler = {ad: [] for ad in ["User-based (cezasız)", "User-based v2",
                                  "Item-based (cezasız)", "Item-based v3",
                                  "Hibrit", "Hibrit + niş"]}

    for user_id in kullanicilar:
        if user_id not in test_gruplari.groups:
            continue
        test = test_gruplari.get_group(user_id)
        hedef = veri["kullanicilar"].get_loc(user_id)
        if (veri["matris"][hedef, veri["yeterli"]] > 0).sum() == 0:
            continue

        # Tahminler
        korelasyon, ortak_film = kullanici_benzerligi_hesapla(veri, hedef)
        ub_cezasiz, nis = resnick_tahmini(veri, hedef, korelasyon, ortak_film)
        ub = np.clip(ub_cezasiz - bias * veri["populerlik"], 0.5, 5.0)
        ib_cezasiz = item_based_tahmini(veri, hedef)
        ib_ham = ib_cezasiz - bias * veri["populerlik"]
        ib = np.clip(ib_ham, 0.5, 5.0)

        # --- Doğruluk: iki modelin de tahmin ettiği test filmleri ---
        sutun = veri["filmler"].get_indexer(test["movieId"])
        gercek = test["rating"].to_numpy(dtype=float)[sutun >= 0]
        sutun = sutun[sutun >= 0]
        var = ~np.isnan(ub[sutun]) & ~np.isnan(ib[sutun])
        gercek, test_filmleri = gercek[var], sutun[var]
        if len(gercek) < 2:
            continue

        ub_t, ib_t = ub[test_filmleri], ib[test_filmleri]
        rmse_u = max(rmse_hesapla(gercek, ub_t), 1e-6)
        rmse_i = max(rmse_hesapla(gercek, ib_t), 1e-6)
        w_u = (1 / rmse_u) / (1 / rmse_u + 1 / rmse_i)
        hibrit_t = w_u * min_max(ub_t) + (1 - w_u) * min_max(ib_t)

        hatalar.append(np.column_stack([gercek, ub_t, ib_t]))

        # Sıralama ölçütleri için en az 10 film ve en az bir beğenilen film gerekir
        if len(gercek) >= 10 and (gercek >= 4).any():
            for ad, skor in [("User-based v2", ub_t), ("Item-based v3", ib_t), ("Hibrit", hibrit_t)]:
                siralama.append({"model": ad, "userId": user_id,
                                 "NDCG@10": ndcg_hesapla(gercek, skor, k=10),
                                 "MAP@10": ap_hesapla(gercek, skor, k=10)})

        # --- Popülerlik: kullanıcıya önerilen listeler ---
        izlenmemis = veri["matris"][hedef] == 0
        ub_liste = en_iyiler(ub, izlenmemis)
        ib_liste = en_iyiler(ib_ham, izlenmemis)
        hibrit = hibrit_liste(ub_liste, ib_liste, ub, ib, w_u)

        tum_izlenenler = np.zeros(len(veri["filmler"]), dtype=bool)
        tum_izlenenler[sutun] = True
        nis_uygun = izlenmemis & ~tum_izlenenler
        nis_filmler = en_iyiler(nis, nis_uygun, nis_sayisi)

        listeler["User-based (cezasız)"].append(en_iyiler(ub_cezasiz, izlenmemis))
        listeler["User-based v2"].append(ub_liste)
        listeler["Item-based (cezasız)"].append(en_iyiler(ib_cezasiz, izlenmemis))
        listeler["Item-based v3"].append(ib_liste)
        listeler["Hibrit"].append(hibrit)
        listeler["Hibrit + niş"].append(np.concatenate([hibrit, nis_filmler]).astype(int))

    # Doğruluk tablosu
    hatalar = np.vstack(hatalar)
    siralama = pd.DataFrame(siralama, columns=["model", "userId", "NDCG@10", "MAP@10"])
    dogruluk = siralama.groupby("model")[["NDCG@10", "MAP@10"]].mean().reindex(
        ["User-based v2", "Item-based v3", "Hibrit"])
    dogruluk.insert(0, "RMSE", [rmse_hesapla(hatalar[:, 0], hatalar[:, 1]),
                                rmse_hesapla(hatalar[:, 0], hatalar[:, 2]), np.nan])
    dogruluk.insert(1, "MAE", [mae_hesapla(hatalar[:, 0], hatalar[:, 1]),
                               mae_hesapla(hatalar[:, 0], hatalar[:, 2]), np.nan])

    # Popülerlik tablosu
    oylar = veri["film_oylari"]
    populerlik = pd.DataFrame({
        ad: {
            "ort_oy": np.mean([oylar[l].mean() for l in liste if len(l) > 0]),
            "nis_film_%": np.mean([(oylar[l] < min_degerlendirme).mean() * 100 for l in liste if len(l) > 0]),
            "farkli_film": len(set(np.concatenate(liste)))
        } for ad, liste in listeler.items()
    }).T
    populerlik["farkli_film"] = populerlik["farkli_film"].astype(int)

    return dogruluk, populerlik, len(hatalar), siralama


def hibrit_farki_yazdir(siralama):
    """
    Hibritin diğer modellerle NDCG farkı ve %95 güven aralığı (bootstrap).
    Aralık 0'ı içeriyorsa fark tesadüf olabilir.
    """
    tablo = siralama.pivot(index="userId", columns="model", values="NDCG@10")
    rastgelelik = np.random.default_rng(0)

    print("\nHİBRİTİN NDCG@10 FARKI (+ hibrit daha iyi)")
    for model in ["User-based v2", "Item-based v3"]:
        fark = (tablo["Hibrit"] - tablo[model]).to_numpy()
        ornekler = rastgelelik.choice(fark, size=(2000, len(fark))).mean(axis=1)
        alt, ust = np.percentile(ornekler, [2.5, 97.5])
        print(f"{model:<14}: {fark.mean():+.4f}  [{alt:+.4f}, {ust:+.4f}]")


#*********************************************************
# 7. SONUÇLARIN YAZDIRILMASI VE ÇİZİLMESİ
#*********************************************************
def sonuclari_yazdir(baslik, dogruluk, populerlik, film_sayisi, siralama):
    print("\n******************************************************")
    print(f" {baslik}")
    print("******************************************************")
    print(f"DOĞRULUK ({film_sayisi} test puanı, sıralama ölçütleri {siralama['userId'].nunique()} kullanıcı)")
    print(dogruluk.round(4).astype(object).fillna("-").to_string())
    print("\nÖNERİLEN FİLMLERİN POPÜLERLİĞİ")
    print(populerlik.round(1).to_string())


def grafik_ciz(dogruluk, populerlik, dosya_adi):
    """Şekil IEEE'nin tek sütun genişliğindedir (3.5 inç), rapora %100 boyutta eklenmelidir."""
    renkler = {"User-based (cezasız)": "#b9b8b2", "User-based v2": "#257de0",
               "Item-based (cezasız)": "#b9b8b2", "Item-based v3": "#f47230", "Hibrit": "#00b894", "Hibrit + niş": "#00b894"}

    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "hatch.linewidth": 0.8}):
        fig = plt.figure(figsize=(3.5, 3.9))
        izgara = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])

        # (a) Sıralama başarısı
        ust = fig.add_subplot(izgara[0, :])
        olcutler = ["NDCG@10", "MAP@10"]
        for i, model in enumerate(dogruluk.index):
            degerler = dogruluk.loc[model, ["NDCG@10", "MAP@10"]].to_numpy(dtype=float)
            cubuklar = ust.bar(np.arange(2) + (i - 1) * 0.27, degerler, width=0.25,
                               color=renkler[model], label=model)
            ust.bar_label(cubuklar, fmt="%.3f", padding=1, fontsize=7)
        ust.set_title("(a) Sıralama başarısı (yüksek olan iyi)", loc="left")
        ust.set_xticks([0, 1], olcutler)
        ust.set_ylim(0, 1.1)
        ust.set_yticks([0, 0.5, 1])

        # (b) Popülerlik ve (c) farklı film sayısı
        paneller = [("ort_oy", "(b) Ortalama oy"), ("farkli_film", "(c) Farklı film")]
        for i, (sutun, baslik) in enumerate(paneller):
            ax = fig.add_subplot(izgara[1, i])
            cubuklar = ax.barh(populerlik.index, populerlik[sutun], height=0.68,
                               color=[renkler[ad] for ad in populerlik.index])
            cubuklar[-1].set_hatch("////")
            cubuklar[-1].set_edgecolor("white")
            ax.bar_label(cubuklar, fmt="%.0f", padding=2, fontsize=7)
            ax.set_title(baslik, loc="left")
            ax.invert_yaxis()
            ax.set_xlim(0, populerlik[sutun].max() * 1.3)
            ax.set_xticks([])
            ax.tick_params(axis="y", length=0)
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            if i == 1:
                ax.set_yticklabels([])

        ust.spines[["top", "right"]].set_visible(False)
        fig.legend(*ust.get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center",
                   columnspacing=1, handlelength=1, handletextpad=0.4, borderaxespad=0.1)
        plt.tight_layout(pad=0.3, h_pad=1.0, w_pad=0.8, rect=(0, 0, 1, 0.95))
        plt.savefig(dosya_adi, dpi=600)
        print("Grafik kaydedildi:", dosya_adi)


#*********************************************************
# 8. KOŞMA
#*********************************************************
if __name__ == "__main__":
    baslangic = time.time()
    print("Veri hazırlanıyor...")
    _, puanlar = veriyi_oku("dataset1m/movies.dat", "dataset1m/ratings.dat")
    train_puanlar, test_puanlar = kullanici_bazli_train_test_ayir(puanlar, train_orani=0.70, seed=42)
    veri = veriyi_hazirla(train_puanlar)

    # Rastgele kullanıcılar
    print(f"\n{kullanici_sayisi} rastgele kullanıcı değerlendiriliyor...")
    rastgele_kullanicilar = np.random.default_rng(0).choice(
        puanlar["userId"].unique(), size=kullanici_sayisi, replace=False)
    sonuc = modelleri_karsilastir(veri, test_puanlar, rastgele_kullanicilar)
    sonuclari_yazdir(f"GENEL SONUÇ ({kullanici_sayisi} rastgele kullanıcı)", *sonuc)
    hibrit_farki_yazdir(sonuc[3])
    grafik_ciz(sonuc[0], sonuc[1], "karsilastirma_genel.png")

    print(f"\nToplam süre: {time.time() - baslangic:.0f} saniye")
    plt.show()
