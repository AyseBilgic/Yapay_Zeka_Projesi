# dcgan_portrait_generation/main.py
import os
from src.train import train_dcgan
from config import GENERATED_IMAGES_DIR, CHECKPOINT_DIR, DATA_PATH

def main():
    print("DCGAN ile Portre Üretimi Projesi Başlatılıyor...")

    # Gerekli klasörlerin varlığını kontrol et ve oluştur
    os.makedirs(GENERATED_IMAGES_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # CelebA veri setinin hazır olup olmadığını kontrol et
    if not os.path.exists(os.path.join(DATA_PATH, "img_align_celeba")):
        print(f"HATA: CelebA veri seti '{os.path.join(DATA_PATH, 'img_align_celeba')}' yolunda bulunamadı.")
        print("Lütfen CelebA veri setini (özellikle 'img_align_celeba.zip') indirip,")
        print(f"'{DATA_PATH}' klasörünün içine extract ederek 'img_align_celeba' klasörünü oluşturmanız gerekmektedir.")
        print("Kaggle veya resmi CelebA sayfası üzerinden indirebilirsiniz.")
        return

    # Eğitim fonksiyonunu çağır
    train_dcgan()

    print("Proje tamamlandı.")

if __name__ == "__main__":
    main()