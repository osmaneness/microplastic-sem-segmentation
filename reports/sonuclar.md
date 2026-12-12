# Deney sonuçları — rapor için derleme

Proje: Mikroskop görüntülerinde mikroplastiklerin topoloji farkındalıklı segmentasyonu ve sayımı.
Bu dosya, ön hazırlık raporundaki deney planının uygulanmasından çıkan bütün bulguları
rapora aktarılacak biçimde toplar. Her sayının kaynağı parantez içinde verilen dosyadır.

Çıktılar "morfolojik aday parçacık"tır; polimer kimliği iddiası yoktur.

Aynı son işlem varyantları üç maske üzerinde değerlendirildi:

| Kısaltma | Maske | Kaynak |
|---|---|---|
| GT | yer-gerçekliği (kusursuz) maske: son işlemin üst sınırı | `results/gt/` |
| U1 | U-Net, yalnızca mikrograflarla, 40 epoch | `runs/unet/`, `results/unet/` |
| U2 | U-Net, mikrograflar + lif kırpımları, 60 epoch (Colab, A100) | `runs/unet_v2/`, `results/unet_v2/` |

## 1. Özet

1. Kusursuz maskede iskelet tabanlı kesişim çözme, lif kırpımlarında örnek-F1@0,50'yi
   0,586'dan 0,855'e çıkarır, sayım MAE'yi 2,87'den 0,56'ya indirir
   (B4 − B1: ΔF1 = +0,269 [0,151; 0,358], ΔMAE = −2,31 [−3,70; −1,03]).
2. Koşullu seçim (B4), sabit kuralların (B2, B3) boncuk ve fragmanlarda yaptığı aşırı
   bölmeyi önler. Üç maskenin üçünde de mikrograf sayımında en düşük toplam hatayı veren
   varyant B4'tür (GT 0,54; U1 1,21; U2 1,01).
3. Semantik maske iyileştikçe (lif kırpımı Dice 0,79 → 0,89) bütün varyantların örnek-F1'i
   yükselir; B4: 0,356 → 0,523. B4 − B1 farkı her maskede tutarlıdır, ama U2'de U1'den
   küçüktür (+0,097 → +0,064): daha iyi maske en çok basit bağlı bileşen sayımına yarar.
4. U2 ile mikrograf sayımında B4, B1'e göre tutarlı biçimde iyidir
   (ΔMAE = −0,34 [−0,63; −0,04]); kazancın tamamı lif görüntülerinden gelir (−1,88 [−2,68; −1,03]).
5. Maske iyileşince baskın hata türü birleşmeden fazla bölünmeye kayar (U2, B4: 85 fazla
   bölünen lif, 9 birleşme). B4'ün fragmanlardaki küçük kaybı (+0,18) ve boncuktaki zayıf
   segmentasyon (Dice 0,72) açık kalan sorunlardır.

## 2. Veri ve denetim bulguları (`reports/veri_denetimi.md`)

- Veri: Shi & Howe, Microplastics_SEM v3, Mendeley Data, DOI 10.17632/z6459vntbr.3, CC BY 4.0.
  Kullanılan arşivler: dataset1, dataset2, dataset3 (SHA256 özetleri Mendeley kayıtlarıyla eşleşti).
- 237 mikrograf: bead 51, fibre_1 41, fibre_2 49, fragment_1 55, fragment_2 41.
  Bütün görüntü–maske çiftleri eşleşiyor.
- Örnek (instance) maskesi **yalnızca** lif kırpımlarında var: 47 mikrograftan 101 kırpım
  (512×512), 603 lif örneği; örneklerin %36'sı çok parçalı (altta kalan lif iki parça,
  tek kimlik). Boncuk ve fragmanlarda yalnızca görüntü başına sayım dosyası var; fibre_2'de o da yok.
- Yer-gerçekliği maskesinde düz bağlı bileşen sayımı 101 kırpımın yalnızca 22'sinde doğru
  (MAE 2,86, yanlılık −2,84). Baskın hata kesişen liflerin birleşmesidir; watershed bunu
  çözemez. Bu bulgu kesişim çözme adımının eklenmesinin gerekçesidir.
- Yazarların eğitim/doğrulama/test bölmesi sızdırıyor: 47 mikrografın 28'inin kırpımları
  birden çok bölmeye dağılmış. Ayrıca lif mikrografları örtüşen mozaik karolar; kaydırmaya
  dayanıklı çapraz korelasyonla (eşik 0,6) birleştirilince 13 bağımsız süper grup kalıyor.
- Bu nedenle yazarların bölmesi kullanılmadı; süper grup düzeyinde 5 katlı çapraz
  doğrulama kuruldu (`splits/folds.csv`; kat başına kırpım: 20 / 29 / 18 / 17 / 17).

## 3. Yöntem

### 3.1 Varyantlar

| Kod | Tanım |
|---|---|
| B0 | Otsu eşikleme + bağlı bileşen (ağ yok) |
| B1 | semantik maske + bağlı bileşen (referans) |
| B2 | B1 + her bileşene sabit marker-controlled watershed |
| B3 | B1 + her bileşene sabit iskelet işlemleri (kesişim çözme, uç köprüleme) |
| B4 | B1 + bileşen başına koşullu seçim (önerilen) |

B1–B4 aynı maskeyi alır; yalnızca son işlem değişir.

### 3.2 B4 karar kuralı

Dal başına uzanım = iskelet uzunluğu / ((kavşak sayısı + 1) × ortalama genişlik).

| Bileşen | Ölçüt | İşlem |
|---|---|---|
| küçük | alan < 120 piksel | dokunma |
| tek lif | uzanım ≥ `elong_thr`, kavşak yok | dokunma |
| kesişen lifler | uzanım ≥ `elong_thr`, kavşak var | iskelet grafıyla kesişim çöz |
| kompakt, girintili | solidity < 0,95 | watershed dene; parçalar dışbükey değilse (solidity < 0,85) reddet |
| diğer | — | dokunma |

Kesişim çözme: kavşak çevresinde yerel lif genişliğiyle orantılı bölge açılır, dallar
ayrılır, dal uçları en düz devam edecek biçimde eşleştirilir (sapma ≤ `max_turn`).
Eğitilebilir parametre yoktur.

### 3.3 Semantik model

U-Net (taban 32 kanal, derinlik 4, batch norm), BCE + yığın düzeyinde Dice kaybı, AdamW,
OneCycle öğrenme oranı (en çok 1e-3), epoch başına 100 adım, yığın 8, yama 384×384, karma
duyarlık. Artırma: döndürme, çevirme, parlaklık/kontrast/gama, gürültü, 2× ölçek; yamaların
yarısı ön plan pikseli çevresinden. Test = kat k, doğrulama = kat k+1, eğitim = kalan üç kat.

| | U1 | U2 |
|---|---|---|
| Eğitim verisi | eğitim katlarındaki mikrograflar | + eğitim katlarındaki lif kırpımları (2× ölçekte, yeniden büyütülmeden) |
| Epoch | 40 | 60 |
| Donanım | RTX 4070 Laptop, kat başına ~11 dk | Colab A100, kat başına ~5,6 dk |
| En iyi doğrulama Dice | 0,78–0,82 (epoch 32–39) | 0,83–0,86 (epoch 55–59) |

U2'de iki şey birlikte değişti (kırpımlar ve epoch sayısı); katkıları ayrı ayrı ölçülmedi.
Test ve doğrulama katındaki kırpımlar eğitime girmez, yani sızıntı yoktur.

### 3.4 Değerlendirme protokolü

- İz A: 101 lif kırpımı; Macar eşleştirmesiyle örnek-F1 @IoU 0,50 ve 0,75, sayım MAE ve
  yanlılık, fazla bölünme ve birleşme sayıları.
- İz B: 188 mikrograf (bead, fibre_1, fragment_1, fragment_2; 156 süper grup); yalnızca sayım hatası.
- Parametreler her kat için diğer dört katta seçilir; tablolardaki her sayı kat dışıdır.
  Hedef bütün varyantlar için aynıdır: J = (1 − F1@0,50) + ortalama |sayım hatası| / ortalama gerçek sayım.
- U-Net maskelerinde olasılık eşiği ve en küçük alan da aynı biçimde, B1 ile, iz başına
  seçilir ve bütün varyantlara aynı uygulanır.
- Güven aralıkları süper grup düzeyinde bootstrap (2000 yineleme, %95); farklar eşleştirilmiş.

## 4. Sonuçlar

### 4.1 Semantik segmentasyon (`runs/unet*/semantic.csv`, kat dışı)

| Alt küme | n | U1 Dice | U2 Dice | U2 IoU |
|---|---:|---:|---:|---:|
| lif kırpımları | 101 | 0,794 ± 0,092 | **0,890 ± 0,060** | 0,806 ± 0,088 |
| fibre_1 | 41 | 0,851 ± 0,090 | 0,889 ± 0,071 | 0,806 ± 0,102 |
| fibre_2 | 49 | 0,710 ± 0,132 | 0,737 ± 0,132 | 0,600 ± 0,160 |
| fragment_1 | 55 | 0,926 ± 0,064 | 0,937 ± 0,065 | 0,888 ± 0,103 |
| fragment_2 | 41 | 0,824 ± 0,116 | 0,843 ± 0,090 | 0,738 ± 0,125 |
| bead | 51 | 0,715 ± 0,212 | 0,718 ± 0,219 | 0,603 ± 0,259 |

### 4.2 İz A — lif kırpımları, örnek-F1@0,50 [%95 GA]

| Varyant | GT | U1 | U2 |
|---|---|---|---|
| B0 | 0,142 | 0,235 | 0,247 |
| B1 | 0,586 [0,430; 0,764] | 0,259 [0,168; 0,366] | 0,458 [0,351; 0,589] |
| B2 | 0,571 [0,426; 0,752] | 0,259 [0,182; 0,357] | 0,410 [0,306; 0,549] |
| B3 | 0,855 [0,781; 0,943] | 0,365 [0,267; 0,427] | 0,528 [0,446; 0,649] |
| B4 | 0,855 [0,781; 0,943] | 0,356 [0,267; 0,418] | 0,523 [0,440; 0,647] |

B0 maske kullanmaz; GT sütunundaki B0 değeri eşik seçimi ön adımı olmadan alınmıştır.

### 4.3 İz A — ayrıntı

| Maske | Varyant | F1@0,75 | Kesinlik | Duyarlılık | Sayım MAE | Yanlılık | Fazla bölünen GT | Birleşmiş tahmin |
|---|---|---:|---:|---:|---|---:|---:|---:|
| GT | B1 | 0,477 | 0,854 | 0,446 | 2,87 [1,42; 4,42] | −2,85 | 2 | 96 |
| GT | B2 | 0,462 | 0,768 | 0,454 | 2,57 [1,31; 3,89] | −2,44 | 12 | 101 |
| GT | B3/B4 | 0,747 | 0,828 | 0,884 | 0,56 [0,32; 0,76] | +0,41 | 54 | 29 |
| U1 | B1 | 0,123 | 0,307 | 0,224 | 2,78 [1,68; 3,92] | −1,61 | 18 | 49 |
| U1 | B2 | 0,111 | 0,267 | 0,252 | 2,11 [1,67; 2,69] | −0,33 | 31 | 53 |
| U1 | B3 | 0,141 | 0,351 | 0,381 | 2,21 [1,72; 2,79] | +0,52 | 45 | 13 |
| U1 | B4 | 0,139 | 0,337 | 0,376 | 2,32 [1,69; 3,00] | +0,69 | 53 | 14 |
| U2 | B1 | 0,270 | 0,518 | 0,411 | 2,20 [1,24; 3,25] | −1,23 | 21 | 73 |
| U2 | B2 | 0,228 | 0,398 | 0,423 | 2,23 [1,57; 3,01] | +0,37 | 48 | 66 |
| U2 | B3 | 0,336 | 0,475 | 0,594 | 1,92 [1,26; 2,53] | +1,49 | 84 | 7 |
| U2 | B4 | 0,336 | 0,470 | 0,589 | 1,94 [1,28; 2,55] | +1,50 | 85 | 9 |

### 4.4 İz A — eşleştirilmiş farklar (B4 − karşılaştırılan)

| Karşılaştırma | GT ΔF1 | U1 ΔF1 | U2 ΔF1 | GT ΔMAE | U1 ΔMAE | U2 ΔMAE |
|---|---|---|---|---|---|---|
| B4 − B1 | **+0,269** [0,151; 0,358] | **+0,097** [0,021; 0,171] | **+0,064** [0,029; 0,102] | **−2,31** [−3,70; −1,03] | −0,47 [−1,09; 0,25] | −0,26 [−0,85; 0,34] |
| B4 − B2 | **+0,284** [0,165; 0,360] | **+0,097** [0,038; 0,143] | **+0,113** [0,058; 0,148] | **−2,01** [−3,17; −0,91] | +0,21 [−0,36; 0,61] | −0,29 [−0,66; 0,16] |
| B4 − B3 | 0 | −0,010 [−0,018; 0,006] | **−0,005** [−0,009; −0,001] | 0 | +0,11 [−0,11; 0,31] | +0,02 [−0,02; 0,08] |

Kalın: güven aralığı 0'ı içermiyor.

### 4.5 İz B — mikrograf sayım MAE (yanlılık)

Görüntü başına gerçek sayım ortalaması: bead 1,4; fibre_1 6,0; fragment_1 1,8; fragment_2 1,5.

| Maske | Varyant | bead | fibre_1 | fragment_1 | fragment_2 | tümü |
|---|---|---:|---:|---:|---:|---|
| GT | B1 | 0,35 (−0,04) | 2,15 (−2,05) | 0,09 (+0,09) | 0,24 (+0,20) | 0,64 [0,36; 0,93] |
| GT | B2 | 0,27 (+0,24) | 2,02 (−0,37) | 1,82 (+1,82) | 2,95 (+2,95) | 1,69 [1,32; 2,08] |
| GT | B3 | 0,33 (−0,02) | 0,88 (+0,63) | 2,16 (+2,16) | 2,07 (+2,07) | 1,37 [1,02; 1,78] |
| GT | B4 | 0,29 (+0,18) | 0,88 (+0,63) | 0,47 (+0,47) | 0,59 (+0,54) | **0,54** [0,39; 0,69] |
| U1 | B0 | 1,04 (+0,92) | 3,80 (−3,80) | 0,40 (−0,11) | 0,46 (−0,07) | 1,33 [0,90; 1,73] |
| U1 | B1 | 1,08 (+0,88) | 3,56 (−3,56) | 0,45 (−0,02) | 0,93 (+0,44) | 1,40 [1,01; 1,76] |
| U1 | B2 | 13,71 (+13,71) | 3,41 (−0,29) | 5,45 (+5,35) | 9,76 (+9,56) | 8,19 [6,62; 9,93] |
| U1 | B3 | 7,12 (+7,12) | 2,17 (−1,05) | 2,84 (+2,65) | 6,85 (+6,66) | 4,73 [3,80; 5,78] |
| U1 | B4 | 1,14 (+0,94) | 2,24 (−1,07) | 0,71 (+0,31) | 0,93 (+0,44) | **1,21** [0,95; 1,45] |
| U2 | B0 | 1,18 (+1,06) | 3,59 (−3,39) | 0,44 (−0,07) | 0,63 (+0,15) | 1,37 [0,95; 1,75] |
| U2 | B1 | 1,33 (+1,10) | 3,41 (−3,32) | 0,40 (−0,07) | 0,56 (+0,32) | 1,35 [0,92; 1,73] |
| U2 | B2 | 17,31 (+17,31) | 3,02 (+0,15) | 7,60 (+7,45) | 13,51 (+13,51) | 10,53 [8,46; 12,81] |
| U2 | B3 | 6,84 (+6,84) | 1,59 (−0,07) | 3,07 (+2,93) | 5,49 (+5,49) | 4,30 [3,50; 5,16] |
| U2 | B4 | 1,43 (+1,20) | 1,54 (−0,12) | 0,58 (+0,15) | 0,54 (+0,34) | **1,01** [0,80; 1,22] |

U1 ve U2'de B0 için de aynı kat dışı eşik/alan seçimi uygulanmıştır.

### 4.6 İz B — eşleştirilmiş fark B4 − B1, sayım MAE (`results/*/per_image.csv` üzerinden)

| Alt küme | GT | U1 | U2 |
|---|---|---|---|
| tümü | −0,11 [−0,35; 0,15] | −0,20 [−0,46; 0,05] | **−0,34** [−0,63; −0,04] |
| fibre_1 | **−1,27** [−1,98; −0,55] | **−1,32** [−2,00; −0,61] | **−1,88** [−2,68; −1,03] |
| bead | −0,06 [−0,24; 0,10] | +0,06 [0,00; 0,18] | +0,10 [0,00; 0,25] |
| fragment_1 | **+0,38** [0,17; 0,65] | **+0,25** [0,04; 0,55] | **+0,18** [0,04; 0,38] |
| fragment_2 | **+0,34** [0,14; 0,59] | 0,00 | −0,02 [−0,07; 0,00] |

B4 − B2 (tümü): GT −1,15 [−1,57; −0,79]; U1 −6,98 [−8,76; −5,40]; U2 −9,52 [−11,81; −7,48].
B4 − B3 (tümü): GT −0,83 [−1,27; −0,47]; U1 −3,52 [−4,54; −2,62]; U2 −3,29 [−4,13; −2,52].

### 4.7 Seçilen parametreler (`results/*/chosen_params.csv`, `results/unet*/mask_params.csv`)

| | GT (5 katta aynı) | U1 | U2 |
|---|---|---|---|
| B2 | h = 8 | h = 8 | h = 8 |
| B3 | max_turn 60, junction_scale 1,5, max_gap 0 | max_turn 60, junction_scale 1,5, max_gap 12 | aynı (U1 ile) |
| B4 | max_turn 60, junction_scale 1,5, max_gap 0, elong_thr 3, h 5 | junction_scale 1,5, max_gap 12, elong_thr 3; max_turn 30–60, h 2–5 | max_turn 60, junction_scale 1,5, max_gap 12, elong_thr 3; h 5 (bir katta 2) |
| maske, iz A | — | eşik 0,9 (bir katta 0,7), min_area 100 (bir katta 300) | eşik 0,9, min_area 100 (bir katta 300) |
| maske, iz B | — | eşik 0,7–0,9, min_area 6000 | eşik 0,9 (bir katta 0,7), min_area 6000 (bir katta 3000) |

### 4.8 Süre

İlk U1 değerlendirmesinde (makine boşken) görüntü başına: B1 3 / 15 ms, B2 77 / 510 ms,
B3 47 / 313 ms, B4 98 / 562 ms (512×512 kırpım / mikrograf). GT'de B1 2,5 / 10 ms,
B2 85 / 565 ms, B3 37 / 154 ms, B4 93 / 397 ms. Sonraki çalıştırmalar meşgul makinede ya da
Colab'da ölçüldü; karşılaştırmaya uygun değil (Colab'da B4 282 / 1399 ms).

### 4.9 Nitel gözlemler (`results/unet_v2/ornekler.png`)

- Kazanç örneklerinde (15-4, 21-1) B1 birbirine değen lifleri tek nesne sayarken B3/B4
  kesişimleri ayırıyor (doğru eşleşme 1 → 7, 2 → 7).
- Kayıp örneklerinde (17-2, 67-1) B3/B4, bir life teğet ya da Y biçiminde bağlanan lifi
  kavşakta fazladan bölüyor. Fazla bölünme artışının (4.3) görsel karşılığı budur.

## 5. Hipotezlerin değerlendirmesi

| Hipotez | GT | U1 | U2 | Karar |
|---|---|---|---|---|
| H1: B4, B2'ye göre örnek-F1'i artırır, sayım hatasını azaltır | ΔF1 +0,284; iz B ΔMAE −1,15 | ΔF1 +0,097; iz B ΔMAE −6,98 | ΔF1 +0,113; iz B ΔMAE −9,52 | destekleniyor (iz A sayım farkı yalnızca GT'de tutarlı) |
| H2: iskelet işlemleri lif hatalarını azaltır | birleşme 96 → 29, fazla bölünme 2 → 54 | 49 → 14, 18 → 53 | 73 → 9, 21 → 85 | kısmen: birleşme azalıyor, bölünme artıyor; net F1 kazancı her maskede var |
| H3: koşullu bölme kompakt parçacıkları korur | B2/B3'ten iyi; fragmanlarda B1'den +0,3–0,4 kötü | aynı | aynı; fragment_1'de B1'den +0,18 kötü | B2/B3'e karşı destekleniyor; B1'e karşı desteklenmiyor |
| H4: ek hesap maliyeti düşük | 512×512 için ~0,1 sn, mikrograf için ~0,4–0,6 sn | aynı | aynı | destekleniyor (U-Net çıkarımına göre küçük) |

## 6. Ön hazırlık raporundan sapmalar

| Sapma | Gerekçe |
|---|---|
| İskelet tabanlı kesişim çözme eklendi (B3, B4) | Denetim, baskın hatanın kesişen liflerin birleşmesi olduğunu gösterdi; planlanan köprüleme ve watershed bunu çözmüyor |
| Yazarların bölmesi yerine süper grup katları | Yazarların bölmesi ve mozaik örtüşmesi sızıntı üretiyor |
| İki iz (A: örnek, B: yalnız sayım) | Örnek maskesi yalnızca lif kırpımlarında var |
| B4 kuralında "dal başına uzanım" | Düz uzanım dallı fragmanları life benzetiyordu |
| U-Net maskesinde eşik ve en küçük alan seçimi sonradan eklendi | İlk çalıştırmada küçük yanlış bileşenler sayımı kullanılamaz yaptı (B1 bead MAE 33); o sonuçlar `results/unet_v1` içinde |
| İkinci U-Net (U2): kırpımlar eğitime katıldı, 60 epoch | U1'de darboğaz ince lifleri kaçıran semantik maskeydi |
| B5 (yazarların modeli) uygulanmadı | Kodu TensorFlow 1.14 gerektiriyor; ağırlıklar indirilmedi |
| CLAHE ablasyonu yapılmadı | Zaman |

## 7. Sınırlılıklar

- Örnek düzeyinde değerlendirme 13 bağımsız gruba dayanıyor; güven aralıkları geniş.
- Tek veri seti, tek laboratuvar, tek görüntüleme düzeni; dış geçerlilik sınanmadı.
- U2'de iki değişiklik (kırpımlar, epoch sayısı) birlikte yapıldı; katkıları ayrılmadı.
  Doğrulama Dice'ı son epoch'lara kadar artmaya devam etti; model doymuş değil.
- Boncuk segmentasyonu zayıf ve kararsız (Dice 0,72 ± 0,22); iyileştirmeler buna dokunmadı.
- İz B'de seçilen en küçük alan (6000 piksel) ızgaranın üst kenarında. Bu eşik küçük gerçek
  parçacıkları da eler; fibre_1'de B1'in eksik sayımı (yanlılık −3,3) kısmen bundan
  kaynaklanabilir. Sayım sonuçları büyük nesneli görüntüler için geçerlidir.
- `max_turn = 60` ve `junction_scale = 1,5` da ızgara kenarında.
- "Dal başına uzanım" özelliği ve B4 kuralının yapısı bütün veriye bakılarak tasarlandı;
  yalnızca eşikler kat dışı seçildi. Bu, B4 lehine iyimser bir yanlılık kaynağıdır.
- B4, lif kırpımlarında B3'ten ayırt edilemiyor (U2'de B3 lehine çok küçük ama tutarlı fark);
  koşullu seçimin katkısı karışık içerikte (boncuk, fragman) ortaya çıkıyor ve orada
  yalnızca sayımla ölçülebildi.
- İz B yer-gerçekliği yazarların sayım dosyalarıdır; etiketleyici tutarlılığı bilinmiyor.

## 8. Sonraki adımlar

1. Kavşakta fazla bölünmeyi azaltmak: teğet ve Y biçimli bağlantıları kesişimden ayıran
   bir ölçüt (ör. kavşaktaki dal açıları ve genişlik sürekliliği).
2. Semantik modeli daha uzun eğitmek ve kırpım/epoch katkılarını ayrı ölçmek; boncuk için
   ayrı bir çözüm (önceden eğitilmiş kodlayıcı, boncuk ağırlıklı örnekleme).
3. En küçük alan eşiğini görüntü ölçeğine (µm/piksel) bağlamak; kenara dayanan ızgaraları genişletmek.
4. B5 karşılaştırması ve ikinci bir veri seti.

## 9. Şekiller ve dosyalar

| Dosya | İçerik |
|---|---|
| `results/gt/ornekler.png` | kusursuz maskede B1–B4: en çok kazanç / ortanca / en çok kayıp |
| `results/unet/ornekler.png` | aynı düzen, U1 maskesiyle |
| `results/unet_v2/ornekler.png` | aynı düzen, U2 maskesiyle |
| `results/{gt,unet,unet_v2}/summary.md` | bütün tablolar, güven aralıklarıyla |
| `results/*/per_image.csv` | görüntü başına kat dışı sonuçlar |
| `results/*/chosen_params.csv`, `results/unet*/mask_params.csv` | seçilen parametreler |
| `results/unet_v1/` | maske ayarı öncesi U1 sonuçları |
| `runs/unet*/semantic.csv`, `runs/unet*/fold*/log.csv` | Dice/IoU ve eğitim eğrileri |
| `colab_egitim.log`, `colab_degerlendirme.log` | U2'nin Colab çıktıları |
| `reports/veri_denetimi.md`, `splits/folds.csv` | veri denetimi ve kat bölmesi |
| `colab/` | Colab not defteri, kod paketi, kullanım talimatı |
