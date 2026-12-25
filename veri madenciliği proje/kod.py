"""
=====================================================================
  VERİ MADENCİLİĞİ PROJESİ
  K-Means Kümeleme ile Müşteri Segmentasyonu
=====================================================================

Amaç:
    Bir alışveriş merkezinin müşteri verilerini kullanarak müşterileri
    yıllık gelirlerine ve harcama skorlarına göre benzer gruplara
    (segmentlere) ayırmak ve her gruba uygun pazarlama stratejileri
    önermek.

Veri Seti:
    Mall Customers (Kaggle) - 200 müşteri
    Sütunlar: CustomerID, Genre (Cinsiyet), Age (Yaş),
              Annual Income (k$) (Yıllık Gelir, bin $),
              Spending Score (1-100) (Harcama Skoru)

Kullanılan Yöntemler:
    1. Keşifsel Veri Analizi (EDA)
    2. Veri Ön İşleme (eksik veri kontrolü, ölçeklendirme)
    3. Dirsek (Elbow) Yöntemi ve Siluet Skoru ile en iyi küme sayısı
    4. K-Means Kümeleme
    5. Küme profillerinin yorumlanması

Gerekli kütüphaneler:
    pip install pandas numpy matplotlib seaborn scikit-learn
=====================================================================
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Windows konsolunda Türkçe karakterlerin düzgün görünmesi için
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------
# AYARLAR
# ---------------------------------------------------------------------
KLASOR = os.path.dirname(os.path.abspath(__file__))
VERI_YOLU = os.path.join(KLASOR, "veri", "Mall_Customers.csv")
GRAFIK_KLASORU = os.path.join(KLASOR, "grafikler")
GRAFIKLERI_GOSTER = True   # False yaparsanız grafikler sadece kaydedilir
RASTGELE_DURUM = 42        # Sonuçların her çalıştırmada aynı çıkması için

os.makedirs(GRAFIK_KLASORU, exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 110


def baslik(metin):
    """Konsolda bölüm başlığı yazdırır."""
    print("\n" + "=" * 65)
    print(f"  {metin}")
    print("=" * 65)


def grafik_kaydet(dosya_adi):
    """Aktif grafiği 'grafikler' klasörüne kaydeder."""
    yol = os.path.join(GRAFIK_KLASORU, dosya_adi)
    plt.tight_layout()
    plt.savefig(yol, dpi=150, bbox_inches="tight")
    print(f"  -> Grafik kaydedildi: grafikler/{dosya_adi}")
    if GRAFIKLERI_GOSTER:
        plt.show()
    plt.close()


# =====================================================================
# 1. VERİYİ YÜKLEME
# =====================================================================
baslik("1. VERİYİ YÜKLEME")

df = pd.read_csv(VERI_YOLU)

# Sütun adlarını Türkçeleştirelim (okunabilirlik için)
df.columns = ["MusteriID", "Cinsiyet", "Yas", "YillikGelir", "HarcamaSkoru"]
df["Cinsiyet"] = df["Cinsiyet"].map({"Male": "Erkek", "Female": "Kadın"})

print(f"Veri seti boyutu: {df.shape[0]} satır, {df.shape[1]} sütun\n")
print("İlk 5 satır:")
print(df.head().to_string(index=False))


# =====================================================================
# 2. KEŞİFSEL VERİ ANALİZİ (EDA)
# =====================================================================
baslik("2. KEŞİFSEL VERİ ANALİZİ (EDA)")

print("Veri tipleri:")
print(df.dtypes.to_string())

print("\nEksik değer sayıları:")
print(df.isnull().sum().to_string())

print("\nTekrarlanan satır sayısı:", df.duplicated().sum())

print("\nTemel istatistikler:")
print(df[["Yas", "YillikGelir", "HarcamaSkoru"]].describe().round(2).to_string())

print("\nCinsiyet dağılımı:")
print(df["Cinsiyet"].value_counts().to_string())

# --- Grafik 1: Sayısal değişkenlerin dağılımı (histogram) ---
fig, eksenler = plt.subplots(1, 3, figsize=(15, 4))
degiskenler = [("Yas", "Yaş"),
               ("YillikGelir", "Yıllık Gelir (bin $)"),
               ("HarcamaSkoru", "Harcama Skoru (1-100)")]
for eksen, (sutun, etiket) in zip(eksenler, degiskenler):
    sns.histplot(df[sutun], bins=20, kde=True, ax=eksen, color="#2a9d8f")
    eksen.set_title(f"{etiket} Dağılımı")
    eksen.set_xlabel(etiket)
    eksen.set_ylabel("Müşteri Sayısı")
grafik_kaydet("01_dagilimlar.png")

# --- Grafik 2: Cinsiyet dağılımı ---
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="Cinsiyet", hue="Cinsiyet",
              palette=["#264653", "#e76f51"], legend=False)
plt.title("Cinsiyet Dağılımı")
plt.ylabel("Müşteri Sayısı")
grafik_kaydet("02_cinsiyet.png")

# --- Grafik 3: Korelasyon ısı haritası ---
plt.figure(figsize=(6, 5))
korelasyon = df[["Yas", "YillikGelir", "HarcamaSkoru"]].corr()
sns.heatmap(korelasyon, annot=True, cmap="RdBu_r", vmin=-1, vmax=1,
            fmt=".2f", square=True)
plt.title("Değişkenler Arası Korelasyon")
grafik_kaydet("03_korelasyon.png")

print("\nKorelasyon matrisi:")
print(korelasyon.round(2).to_string())

# --- Grafik 4: Gelir - Harcama saçılım grafiği (kümeleme öncesi) ---
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="YillikGelir", y="HarcamaSkoru",
                color="#6c757d", s=60)
plt.title("Yıllık Gelir ve Harcama Skoru (Kümeleme Öncesi)")
plt.xlabel("Yıllık Gelir (bin $)")
plt.ylabel("Harcama Skoru (1-100)")
grafik_kaydet("04_kumeleme_oncesi.png")


# =====================================================================
# 3. VERİ ÖN İŞLEME
# =====================================================================
baslik("3. VERİ ÖN İŞLEME")

# Kümelemede kullanılacak özellikler: Yıllık Gelir ve Harcama Skoru
# (MusteriID bir kimlik numarasıdır, bilgi taşımadığı için kullanılmaz.)
ozellikler = ["YillikGelir", "HarcamaSkoru"]
X = df[ozellikler].values

# Ölçeklendirme: K-Means mesafe tabanlı bir algoritmadır.
# Farklı ölçekteki değişkenler sonucu bozmasın diye
# her değişkeni ortalaması 0, standart sapması 1 olacak şekilde dönüştürüyoruz.
olcekleyici = StandardScaler()
X_olcekli = olcekleyici.fit_transform(X)

print("Kullanılan özellikler:", ozellikler)
print("Ölçeklendirme öncesi ortalamalar:", X.mean(axis=0).round(2))
print("Ölçeklendirme sonrası ortalamalar:", X_olcekli.mean(axis=0).round(2))
print("Ölçeklendirme sonrası std sapmalar:", X_olcekli.std(axis=0).round(2))


# =====================================================================
# 4. EN İYİ KÜME SAYISINI BULMA (Dirsek Yöntemi + Siluet Skoru)
# =====================================================================
baslik("4. EN İYİ KÜME SAYISINI BULMA")

k_degerleri = range(2, 11)
wcss = []            # Küme içi kareler toplamı (Within-Cluster Sum of Squares)
siluet_skorlari = []

for k in k_degerleri:
    model = KMeans(n_clusters=k, init="k-means++", n_init=10,
                   random_state=RASTGELE_DURUM)
    etiketler = model.fit_predict(X_olcekli)
    wcss.append(model.inertia_)
    siluet_skorlari.append(silhouette_score(X_olcekli, etiketler))
    print(f"  k = {k:2d}  |  WCSS = {model.inertia_:7.2f}  |  "
          f"Siluet Skoru = {siluet_skorlari[-1]:.3f}")

en_iyi_k = list(k_degerleri)[int(np.argmax(siluet_skorlari))]
print(f"\nEn yüksek siluet skoru k = {en_iyi_k} için elde edildi.")

# --- Grafik 5: Dirsek yöntemi ve siluet skoru ---
fig, (e1, e2) = plt.subplots(1, 2, figsize=(13, 4.5))
e1.plot(list(k_degerleri), wcss, "o-", color="#264653", linewidth=2)
e1.axvline(en_iyi_k, color="#e76f51", linestyle="--", label=f"k = {en_iyi_k}")
e1.set_title("Dirsek (Elbow) Yöntemi")
e1.set_xlabel("Küme Sayısı (k)")
e1.set_ylabel("WCSS")
e1.legend()

e2.plot(list(k_degerleri), siluet_skorlari, "o-", color="#2a9d8f", linewidth=2)
e2.axvline(en_iyi_k, color="#e76f51", linestyle="--", label=f"k = {en_iyi_k}")
e2.set_title("Siluet Skoru")
e2.set_xlabel("Küme Sayısı (k)")
e2.set_ylabel("Siluet Skoru")
e2.legend()
grafik_kaydet("05_dirsek_siluet.png")


# =====================================================================
# 5. K-MEANS KÜMELEME
# =====================================================================
baslik(f"5. K-MEANS KÜMELEME (k = {en_iyi_k})")

kmeans = KMeans(n_clusters=en_iyi_k, init="k-means++", n_init=10,
                random_state=RASTGELE_DURUM)
df["Kume"] = kmeans.fit_predict(X_olcekli)

# Küme merkezlerini orijinal ölçeğe geri dönüştürelim (yorumlamak için)
merkezler = olcekleyici.inverse_transform(kmeans.cluster_centers_)


def kume_adi_ver(gelir, harcama):
    """Küme merkezinin gelir ve harcama değerine göre anlamlı bir isim üretir."""
    gelir_seviye = "Düşük Gelir" if gelir < 40 else ("Yüksek Gelir" if gelir > 70 else "Orta Gelir")
    harcama_seviye = "Az Harcayan" if harcama < 40 else ("Çok Harcayan" if harcama > 60 else "Orta Harcayan")
    return f"{gelir_seviye} - {harcama_seviye}"


kume_isimleri = {i: kume_adi_ver(g, h) for i, (g, h) in enumerate(merkezler)}
df["Segment"] = df["Kume"].map(kume_isimleri)

print("Küme merkezleri (orijinal ölçekte):")
for i, (g, h) in enumerate(merkezler):
    print(f"  Küme {i}: Gelir = {g:6.1f} bin $, Harcama Skoru = {h:5.1f}  "
          f"->  {kume_isimleri[i]}")

print(f"\nNihai modelin siluet skoru: "
      f"{silhouette_score(X_olcekli, df['Kume']):.3f}")

# --- Grafik 6: Kümeleme sonucu ---
renkler = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51",
           "#8d99ae", "#6a4c93", "#1982c4", "#8ac926", "#ff595e"]
plt.figure(figsize=(9, 6.5))
for i in range(en_iyi_k):
    alt = df[df["Kume"] == i]
    plt.scatter(alt["YillikGelir"], alt["HarcamaSkoru"], s=70,
                color=renkler[i], label=f"Küme {i}: {kume_isimleri[i]}",
                edgecolor="white", linewidth=0.6)
plt.scatter(merkezler[:, 0], merkezler[:, 1], s=320, c="black",
            marker="X", label="Küme Merkezleri")
plt.title("K-Means ile Müşteri Segmentasyonu")
plt.xlabel("Yıllık Gelir (bin $)")
plt.ylabel("Harcama Skoru (1-100)")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
grafik_kaydet("06_kumeleme_sonucu.png")


# =====================================================================
# 6. KÜME PROFİLLERİ VE YORUMLAMA
# =====================================================================
baslik("6. KÜME PROFİLLERİ")

profil = df.groupby("Segment").agg(
    MusteriSayisi=("MusteriID", "count"),
    OrtYas=("Yas", "mean"),
    OrtGelir=("YillikGelir", "mean"),
    OrtHarcama=("HarcamaSkoru", "mean"),
    KadinOrani=("Cinsiyet", lambda s: (s == "Kadın").mean() * 100),
).round(1).sort_values("OrtGelir")

print(profil.to_string())

# --- Grafik 7: Kümelere göre yaş dağılımı ---
plt.figure(figsize=(10, 5))
sira = profil.index.tolist()
sns.boxplot(data=df, x="Segment", y="Yas", hue="Segment", order=sira,
            palette="Set2", legend=False)
plt.title("Segmentlere Göre Yaş Dağılımı")
plt.xlabel("")
plt.ylabel("Yaş")
plt.xticks(rotation=20, ha="right")
grafik_kaydet("07_segment_yas.png")

# --- Grafik 8: Segment büyüklükleri ---
plt.figure(figsize=(8, 4.5))
boyutlar = profil["MusteriSayisi"].sort_values()
plt.barh(boyutlar.index, boyutlar.values, color="#2a9d8f")
for i, v in enumerate(boyutlar.values):
    plt.text(v + 1, i, str(v), va="center")
plt.title("Segmentlerdeki Müşteri Sayısı")
plt.xlabel("Müşteri Sayısı")
grafik_kaydet("08_segment_boyutlari.png")


# =====================================================================
# 7. PAZARLAMA ÖNERİLERİ
# =====================================================================
baslik("7. PAZARLAMA ÖNERİLERİ")

oneriler = {
    "Yüksek Gelir - Çok Harcayan":
        "En değerli müşteriler. VIP üyelik, özel etkinlikler ve "
        "sadakat programları ile elde tutulmalı.",
    "Yüksek Gelir - Az Harcayan":
        "Büyük potansiyel var ama harcamıyorlar. Kaliteli/premium ürünler, "
        "kişiselleştirilmiş kampanyalarla ilgileri çekilmeli.",
    "Orta Gelir - Orta Harcayan":
        "En kalabalık 'standart' grup. Genel kampanyalar, puan "
        "sistemleri ve dönemsel indirimler uygundur.",
    "Düşük Gelir - Çok Harcayan":
        "Gelirine göre çok harcayan (çoğunlukla genç) müşteriler. "
        "Trend ürünler, sosyal medya kampanyaları ve taksit seçenekleri.",
    "Düşük Gelir - Az Harcayan":
        "Fiyata duyarlı müşteriler. İndirim günleri, ekonomik ürün "
        "paketleri ve kuponlar ile ulaşılabilir.",
}

for segment in profil.index:
    oneri = oneriler.get(segment, "Bu segment için ayrıca analiz yapılmalı.")
    print(f"\n* {segment}  ({profil.loc[segment, 'MusteriSayisi']} müşteri)")
    print(f"  {oneri}")

# Sonuçları dosyaya kaydet
cikti_yolu = os.path.join(KLASOR, "musteri_segmentleri.csv")
df.to_csv(cikti_yolu, index=False, encoding="utf-8-sig")
print(f"\nSegment etiketli veri kaydedildi: musteri_segmentleri.csv")

baslik("ANALİZ TAMAMLANDI")
