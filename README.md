# Topology-aware instance segmentation and counting of microplastics in SEM images

**English summary.** A post-processing layer that, for each connected component of a semantic
mask, chooses the correction to apply from its geometry and skeleton topology: crossing fibres
are untangled on the skeleton graph, touching compact particles are split with a guarded
watershed, everything else is left alone. It is compared with fixed-rule variants on the
*Microplastics_SEM* dataset under a leakage-free, group-wise 5-fold protocol with cluster
bootstrap confidence intervals.

| Instance F1@0.50 on fibre crops | connected components (B1) | proposed (B4) |
|---|---:|---:|
| ground-truth mask | 0.586 | 0.855 |
| U-Net mask (micrographs + crops, 60 epochs) | 0.458 | 0.523 |

With the U-Net mask, B4 also has the lowest micrograph count error of all variants
(MAE 1.01 vs 1.35 for B1; paired difference −0.34 [−0.63, −0.04]). Full results, hypotheses
and limitations (in Turkish): `reports/sonuclar.md`, `reports/Mikroplastik_Sonuc_Raporu.docx`.

Data: Shi & Howe, *Microplastics_SEM* v3, Mendeley Data, DOI 10.17632/z6459vntbr.3 (CC BY 4.0).
The dataset is not included in this repository; download it and place the three zip files in `data/raw/`.

---

## Mikroplastik SEM görüntülerinde koşullu (iskelet farkındalıklı) örnek ayırma ve sayım

Ön hazırlık raporundaki deney planının uygulaması: aynı semantik maskeden, bileşenin
geometri ve iskelet özelliklerine göre **hangi düzeltmenin uygulanacağını seçen** bir son
işlem katmanı (B4) ile sabit kurallı varyantların (B0–B3) karşılaştırması.

Veri: Shi & Howe, *Microplastics_SEM* v3, Mendeley Data, DOI 10.17632/z6459vntbr.3 (CC BY 4.0).
Bu çalışma kimyasal polimer tanısı yapmaz; çıktılar "morfolojik aday parçacık"tır.

## Kurulum

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Proje klasörünün yolu kısa olmalı (ör. `C:\proje\mikroplastik`): Windows'un 260 karakter
sınırı sanal ortam kurulumunu uzun yollarda bozar. `dataset1.zip`, `dataset2.zip`,
`dataset3.zip` dosyaları `data/raw/` altına konur; **arşivler açılmaz**, kod zip'ten okur.

## Çalıştırma sırası

```powershell
.venv\Scripts\python -m mpseg.audit                      # veri denetimi + kat bölmesi
.venv\Scripts\python -m mpseg.evaluate --mask gt         # son işlem, kusursuz maske üzerinde
.venv\Scripts\python -m mpseg.train --run runs/unet      # 5 katlı U-Net + kat dışı tahminler
.venv\Scripts\python -m mpseg.evaluate --mask unet       # son işlem, U-Net maskesi üzerinde
.venv\Scripts\python -m mpseg.figures --mask unet        # nitel örnekler
.venv\Scripts\python -m pytest                           # testler
```

| Çıktı | İçerik |
|---|---|
| `reports/veri_denetimi.md` | arşiv özetleri, etiket envanteri, sızıntı bulguları, kat tablosu |
| `splits/folds.csv` | mikrograf → süper grup → kat |
| `results/<maske>/summary.md` | karşılaştırma tabloları, güven aralıkları |
| `results/<maske>/per_image.csv` | görüntü başına kat dışı sonuçlar |
| `results/<maske>/chosen_params.csv` | her katta seçilen parametreler |
| `results/<maske>/ornekler.png` | kazanç / ortanca / kayıp örnekleri |
| `runs/unet/semantic.csv` | test katı Dice ve IoU |

## Varyantlar

| Kod | Tanım |
|---|---|
| B0 | Otsu eşikleme + bağlı bileşen (ağ yok) |
| B1 | maske + bağlı bileşen (referans) |
| B2 | B1 + her bileşene sabit marker-controlled watershed |
| B3 | B1 + her bileşene sabit iskelet işlemleri (kesişim çözme + uç köprüleme) |
| B4 | B1 + bileşen başına koşullu seçim (önerilen) |

B1–B4 aynı maskeyi alır; yalnızca son işlem değişir. B5 (yazarların pixel-embedding modeli)
uygulanmadı: kodu TensorFlow 1.14 gerektiriyor.

### B4 karar kuralı

Her bağlı bileşen için alan, dışbükeylik (solidity), iskelet uzunluğu, kavşak sayısı ve
ortalama genişlik hesaplanır. *Dal başına uzanım* = iskelet uzunluğu / ((kavşak + 1) × genişlik).

| Bileşen | Ölçüt | İşlem |
|---|---|---|
| küçük, kararsız | alan < `small_area` | dokunma |
| tek lif | dal başına uzanım ≥ `elong_thr`, kavşak yok | dokunma; ucu köprülemeye aday |
| kesişen lifler | dal başına uzanım ≥ `elong_thr`, kavşak var | iskelet grafıyla kesişim çöz |
| kompakt, girintili | solidity < `solidity_thr` | watershed dene; parçalar dışbükey değilse reddet |
| diğer | — | dokunma |

**Kesişim çözme** (`postprocess.untangle`): iskelet kavşaklarının çevresine yerel lif
genişliğinde bölge açılır, bölge dışında kalan dallar çıkarılır, her bölgede dal uçları en
düz devam edecek şekilde eşleştirilir (sapma ≤ `max_turn`). Eşleşen dallar tek lif olur;
altta kalan lifin iki parçası aynı etiketi alır. Yeni eğitilebilir parametre yoktur.

## Değerlendirme protokolü

- **İz A** (örnek maskeli): 101 lif kırpımı. Örnek-F1 @IoU 0,50 ve 0,75, sayım MAE/yanlılık,
  fazla bölünme ve birleşme sayıları.
- **İz B** (yalnız sayım): boncuk, fragman ve lif mikrografları. Örnek maskesi olmadığı için
  yalnızca görüntü başına sayım hatası.
- Parametreler her kat için **diğer katlarda** seçilir; tablolardaki her sayı kat dışıdır.
  Seçim hedefi bütün varyantlar için aynıdır: `(1 − F1@0,5) + göreli sayım hatası`.
- Güven aralıkları görüntü değil **süper grup** düzeyinde bootstrap ile hesaplanır.
- `--mask gt` son işlemi segmentasyon hatasından yalıtır (üst sınır); `--mask unet` gerçek
  işlem hattıdır.

## Kod yapısı

```
src/mpseg/
  data.py         zip okuyucular, etiket dönüştürme, grup katları
  audit.py        veri denetimi, örtüşen alan taraması
  features.py     bileşen başına geometri + iskelet göstergeleri
  postprocess.py  B0–B4, kesişim çözme, köprüleme, korumalı watershed
  metrics.py      Dice/IoU, örnek eşleştirme, hata türleri, grup bootstrap
  unet.py         U-Net
  train.py        grup katlı eğitim, kat dışı tahmin
  evaluate.py     parametre seçimi + karşılaştırma tabloları
  figures.py      nitel örnekler
tests/            sentetik şekillerle davranış testleri
```

## Sonuçlar

Bütün tablolar, hipotez değerlendirmesi, plandan sapmalar ve sınırlılıklar:
**`reports/sonuclar.md`**. Üç maske: GT (kusursuz), U1 (U-Net, mikrograflar, 40 epoch),
U2 (U-Net, mikrograflar + lif kırpımları, 60 epoch). Kısa özet (hepsi kat dışı):

| | B1 | B2 | B3 | B4 |
|---|---:|---:|---:|---:|
| Lif kırpımı F1@0,50 — GT | 0,586 | 0,571 | 0,855 | 0,855 |
| Lif kırpımı F1@0,50 — U1 | 0,259 | 0,259 | 0,365 | 0,356 |
| Lif kırpımı F1@0,50 — U2 | 0,458 | 0,410 | 0,528 | 0,523 |
| Mikrograf sayım MAE — GT | 0,64 | 1,69 | 1,37 | 0,54 |
| Mikrograf sayım MAE — U1 | 1,40 | 8,19 | 4,73 | 1,21 |
| Mikrograf sayım MAE — U2 | 1,35 | 10,53 | 4,30 | 1,01 |

- B4 − B1, lif kırpımı F1: GT +0,269 [0,151; 0,358], U1 +0,097 [0,021; 0,171], U2 +0,064 [0,029; 0,102].
- U2 ile mikrograf sayımında B4 − B1 = −0,34 [−0,63; −0,04]; kazanç lif görüntülerinden gelir.
- Sabit kurallar (B2, B3) boncuk ve fragmanları aşırı böler; B4 bunu önler.
- Lif kırpımı Dice: U1 0,79 → U2 0,89. Boncuk 0,72'de kaldı.
- Maske iyileşince baskın hata birleşmeden fazla bölünmeye kayar.

`mpseg.evaluate --mask unet`, olasılık eşiğini ve en küçük alanı da kat dışı seçer
(`results/unet*/mask_params.csv`); `--no-mask-tuning` ile kapatılır. Bu adım eklenmeden
önceki U1 sonuçları `results/unet_v1` içindedir. U2 değerlendirmesi:
`python -m mpseg.evaluate --mask unet --run runs/unet_v2 --out results/unet_v2`.

## Colab'da eğitim

`colab/KULLANIM.md` adımları, `colab/mikroplastik_colab.ipynb` not defterini içerir.
Not defteri `mpseg.train --with-crops --epochs 60` çalıştırır: lif kırpımları da eğitime
girer (test ve doğrulama katındakiler hariç). Çıktılar `runs/unet_v2` ve `results/unet_v2`.

## Lisans

Kod MIT lisansıyla yayımlanmıştır (`LICENSE`). Veri seti bu depoda yoktur; kendi lisansı
(CC BY 4.0) geçerlidir ve kullanımda Shi & Howe'a atıf gerekir.
