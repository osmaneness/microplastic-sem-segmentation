# Veri denetimi — Microplastics_SEM v3

## 1. Arşiv bütünlüğü

| Arşiv | Boyut (bayt) | SHA256 | Mendeley ile aynı |
|---|---:|---|---|
| dataset1.zip | 758257083 | `3c41414e3783473a…` | evet |
| dataset2.zip | 113422586 | `4a59eb0fc9483b89…` | evet |
| dataset3.zip | 1023529791 | `26757117a14ca370…` | evet |

## 2. Envanter

- Semantik küme: 237 görüntü, 237 etiket, 237 eşleşen çift.
- Alt kümeler: {'bead': 51, 'fibre_1': 41, 'fibre_2': 49, 'fragment_1': 55, 'fragment_2': 41} (toplam 237).
- Tam küme = alt kümelerin birleşimi: evet.
- Görüntü biçimi tutarsız: aynı klasörde gri ve RGBA PNG, etiketlerde bool ve 0–255 karışık; boyutlar 900×1280, 898×1280, 899×1279 ve 1800×2560 (fragment_1).

## 3. Örnek (instance) etiketleri

- Örnek maskesi **yalnızca** `fibre_1crop` alt kümesinde var: 101 kırpım (512×512), 47 mikrograftan. Boncuk ve fragman için örnek maskesi yok; yalnızca görüntü başına sayım dosyası var (`fibre_2` için o da yok).
- Toplam 603 lif örneği; görüntü başına ortanca 6, en çok 16.
- Renk etiketinden çıkan örnek sayısı sayım dosyasıyla 98/101 kırpımda aynı.
- 219 örnek (36%) birden çok kopuk parçadan oluşuyor: altta kalan lif kesişimde bölünüyor ama tek lif sayılıyor.
- Yer-gerçekliği maskesinde düz bağlı bileşen sayımı yalnızca 22/101 kırpımda doğru; MAE 2.86, yanlılık -2.84. **Baskın hata kesişen liflerin tek nesneye birleşmesidir**; kusursuz bir semantik maske bile sayımı çözmez.

## 4. Sızıntı riskleri

- Yazarların train/val/test bölmesinde 47 mikrograftan 28 tanesinin kırpımları birden çok bölüme dağılmış. Bu bölme kullanılmayacak.
- Lif mikrografları bir tarama mozaiğinin örtüşen kareleri: farklı mikrograflardan gelen 46 kırpım çifti kaymaya dayanıklı çapraz korelasyonda 0.6 eşiğini aşıyor. Yalnızca mikrograf adına göre gruplamak yetmez.
- Örtüşen mikrograflar birleştirilince 47 mikrograf **13 süper gruba** iniyor (en büyüğü 24 kırpım). Eşik düşürülürse gruplar daha da birleşir; zayıf örtüşmeler kalmış olabilir.
- Diğer alt kümelerde neredeyse birebir kopya çiftleri (korelasyon > 0.95): Particle_2_No0014 ≈ Particle_2_No0015, Particle_No0003 ≈ Particle_No0011, PS_Isopropyl_Alcohol_Suspension_0081 ≈ PS_Isopropyl_Alcohol_Suspension_0082.
- Kırpımı olup 237'lik semantik kümede bulunmayan ebeveynler: polyester_13, polyester_15, polyester_17, polyester_19, polyester_21, polyester_23.

## 5. 5 katlı grup bölmesi

| Kat | bead | fibre_1 | fibre_2 | fragment_1 | fragment_2 | lif kırpımı |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 10 | 10 | 11 | 9 | 20 |
| 1 | 10 | 9 | 10 | 11 | 8 | 29 |
| 2 | 10 | 10 | 10 | 11 | 8 | 18 |
| 3 | 10 | 9 | 10 | 11 | 8 | 17 |
| 4 | 10 | 9 | 9 | 11 | 8 | 17 |

## 6. Rapordaki plana etkisi

- Örnek-F1 yalnızca lif kırpımlarında ölçülebilir (iz A). Boncuk ve fragmanda yalnızca sayım hatası ölçülebilir (iz B).
- Watershed kesişen lifleri ayıramaz; lifler için iskelet grafı üzerinden kesişim çözme işlemi eklendi. Rapordaki “kontrollü ayırma” fragman/boncuk kümeleri için geçerli kalıyor.
- Bağımsız grup sayısı az olduğu için güven aralıkları süper grup düzeyinde yeniden örneklemeyle hesaplanır ve geniş çıkması beklenir.
