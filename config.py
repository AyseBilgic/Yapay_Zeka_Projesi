# dcgan_portrait_generation/config.py
import torch

# Veri Seti Ayarları
DATASET_NAME = "CelebA" # Kullanacağınız veri setinin adı (Şu an CelebA'yı varsayıyoruz)
DATA_PATH = "data/celeba" # CelebA veri setinin bulunduğu ana dizin
IMAGE_SIZE = 64 # Üretilecek/işlenecek resimlerin boyutu (64x64, GPU kullanımı için iyi bir başlangıç)
CHANNELS_IMG = 3 # Resimdeki kanal sayısı (RGB için 3)

# Model Ayarları
Z_DIM = 100 # Jeneratör için latent vektörün boyutu (gürültü vektörü)
FEATURES_DISC = 64 # Diskriminatördeki ilk katmanın feature map sayısı
FEATURES_GEN = 64 # Jeneratördeki ilk katmanın feature map sayısı

# Eğitim Ayarları
BATCH_SIZE = 64 # Her iterasyonda kullanılacak resim sayısı
NUM_EPOCHS = 50 # Eğitim yapılacak epoch sayısı (ilk denemeler için 50, daha iyi sonuçlar için artırılabilir)
LEARNING_RATE = 0.0002 # Optimizasyon için öğrenme oranı
BETA1 = 0.5 # Adam optimizatörü için beta1 parametresi (paperda önerildiği gibi)
LAMBDA_GP = 10 # Wasserstein GAN with Gradient Penalty (WGAN-GP) için gradient penalty çarpanı (isteğe bağlı, daha stabil eğitim için)

# Donanım Ayarları
DEVICE = "cuda" if torch.cuda.is_available() else "cpu" # GPU varsa CUDA, yoksa CPU kullan

# Çıkış ve Kayıt Ayarları
CHECKPOINT_DIR = "checkpoints" # Model checkpoint'lerinin kaydedileceği dizin
GENERATED_IMAGES_DIR = "generated_images" # Jeneratör tarafından üretilen örnek resimlerin kaydedileceği dizin
LOG_INTERVAL = 100 # Kaç iterasyonda bir loglama ve resim kaydetme yapılacağı
SAVE_MODEL_EVERY_EPOCH = 5 # Kaç epoch'ta bir modelin kaydedileceği