# Colab'da eğitim: adım adım

## A. Drive'a yükleme (bir kerelik)

1. https://drive.google.com adresini aç.
2. Sol üstten **Yeni → Yeni klasör**, adını tam olarak `mikroplastik` yaz (küçük harf).
3. Klasörün içine gir ve şu 5 dosyayı sürükleyip bırak:
   - `data/raw/dataset1.zip`, `dataset2.zip`, `dataset3.zip`
   - `colab/mpseg_kod.zip`
   - `colab/mikroplastik_colab.ipynb`
4. Yüklemenin bitmesini bekle (sağ altta ilerleme görünür; toplam 1,8 GB).

## B. Çalıştırma

1. Drive'da `mikroplastik_colab.ipynb` dosyasına çift tıkla; Colab'da açılır.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → A100 GPU → Kaydet.**
3. Hücreleri yukarıdan aşağıya sırayla çalıştır (her hücrenin solundaki ▶).
   Bir hücre bitmeden sonrakine geçme; biten hücrenin solunda yeşil onay çıkar.
4. Sekmeyi açık bırak. Bilgisayar uykuya geçmesin.

## C. Bir şey ters giderse

- Sayfa yenilendi / bağlantı koptu: hücreleri 1'den başlayarak yeniden çalıştır.
  Çıktılar Drive'da olduğu için eğitim kaldığı yerden sürer.
- `CUDA yok` hatası: B.2 adımını yap, sonra 1. hücreden başla.
- `eksik dosya` hatası: Drive'daki klasör adını ve dosya adlarını denetle.
- Başka bir hata: hata metnini kopyalayıp Claude'a yapıştır.

## D. Bitince

1. Drive'da `mikroplastik/sonuc_v2.zip` dosyasını indir.
2. `Mikroplastik-Projesi` klasörüne koy.
3. Colab'da **Çalışma zamanı → Çalışma zamanının bağlantısını kes ve sil.**
