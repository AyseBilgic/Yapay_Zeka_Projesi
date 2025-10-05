# dcgan_portrait_generation/src/train.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import os
import matplotlib.pyplot as plt
from tqdm import tqdm # Eğitim sürecini görselleştirmek için
import numpy as np

from src.models.generator import Generator
from src.models.discriminator import Discriminator
from src.utils.data_loader import get_celeba_dataloader
from config import (
    DATA_PATH, IMAGE_SIZE, BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, BETA1,
    DEVICE, Z_DIM, CHANNELS_IMG, GENERATED_IMAGES_DIR, CHECKPOINT_DIR,
    LOG_INTERVAL, SAVE_MODEL_EVERY_EPOCH
)

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

def train_dcgan():
    # Gerekli klasörleri oluştur
    os.makedirs(GENERATED_IMAGES_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Veri yükleyiciyi al
    dataloader = get_celeba_dataloader(DATA_PATH, IMAGE_SIZE, BATCH_SIZE)

    # Jeneratör ve Diskriminatörü başlat
    netG = Generator().to(DEVICE)
    netD = Discriminator().to(DEVICE)

    # Ağırlıkları başlat
    netG.apply(weights_init)
    netD.apply(weights_init)

    print("--- Generator Modeli ---")
    print(netG)
    print("\n--- Discriminator Modeli ---")
    print(netD)

    # Optimizatörleri oluştur
    optimizerD = optim.Adam(netD.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))

    # Binary Cross Entropy Loss fonksiyonu
    criterion = nn.BCEWithLogitsLoss()

    # Eğitimde kullanılacak sabit bir gürültü vektörü (jeneratörün ilerlemesini gözlemlemek için)
    fixed_noise = torch.randn(64, Z_DIM, 1, 1, device=DEVICE) # 64 örnek resim için

    # Gerçek ve Sahte etiketler
    real_label = 1.0
    fake_label = 0.0

    # Eğitim döngüsü
    print("\nEğitime Başlanıyor...")
    G_losses = []
    D_losses = []
    img_list = []
    iters = 0

    for epoch in range(NUM_EPOCHS):
        # Data loader üzerinde bir progress bar kullan
        for i, data in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")):
            ############################
            # (1) Diskriminatörü Eğitme: Gerçek resimlerle
            ###########################
            netD.zero_grad()
            real_cpu = data[0].to(DEVICE)
            b_size = real_cpu.size(0)
            label = torch.full((b_size,), real_label, dtype=torch.float, device=DEVICE)

            output = netD(real_cpu).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            ############################
            # (2) Diskriminatörü Eğitme: Sahte resimlerle
            ###########################
            noise = torch.randn(b_size, Z_DIM, 1, 1, device=DEVICE)
            fake = netG(noise)
            label.fill_(fake_label)

            output = netD(fake.detach()).view(-1) # Jeneratörün gradyanlarını güncelleme
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            errD = errD_real + errD_fake
            optimizerD.step()

            ############################
            # (3) Jeneratörü Eğitme
            ###########################
            netG.zero_grad()
            label.fill_(real_label) # Jeneratörün amacı, diskriminatörü kandırıp sahte resimlerin gerçek olduğunu düşündürmek
            output = netD(fake).view(-1)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            optimizerG.step()

            # Kayıp değerlerini ve ilerlemeyi logla
            if iters % LOG_INTERVAL == 0 or ((epoch == NUM_EPOCHS-1) and (i == len(dataloader)-1)):
                print(f"[{epoch+1}/{NUM_EPOCHS}][{i}/{len(dataloader)}] "
                      f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} "
                      f"D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f} / {D_G_z2:.4f}")

                G_losses.append(errG.item())
                D_losses.append(errD.item())

                # Jeneratörün durumunu kontrol etmek için sabit gürültü ile resim oluştur
                with torch.no_grad():
                    fake = netG(fixed_noise).detach().cpu()
                img_list.append(vutils.make_grid(fake, padding=2, normalize=True))

                # Üretilen resimleri kaydet
                vutils.save_image(
                    vutils.make_grid(fake, padding=2, normalize=True),
                    f"{GENERATED_IMAGES_DIR}/epoch_{epoch}_iter_{i}.png"
                )

            iters += 1

        # Her X epoch'ta bir model checkpoint'i kaydet
        if (epoch % SAVE_MODEL_EVERY_EPOCH == 0) or (epoch == NUM_EPOCHS - 1):
            torch.save(netG.state_dict(), f"{CHECKPOINT_DIR}/netG_epoch_{epoch}.pth")
            torch.save(netD.state_dict(), f"{CHECKPOINT_DIR}/netD_epoch_{epoch}.pth")
            print(f"Modeller 'epoch_{epoch}' için kaydedildi.")

    print("Eğitim Tamamlandı!")

    # Kayıp grafiklerini çiz
    plt.figure(figsize=(10, 5))
    plt.title("Jeneratör ve Diskriminatör Kayıp Değerleri")
    plt.plot(G_losses, label="G")
    plt.plot(D_losses, label="D")
    plt.xlabel("İterasyonlar")
    plt.ylabel("Kayıp")
    plt.legend()
    plt.savefig(f"{GENERATED_IMAGES_DIR}/loss_plot.png")
    plt.show()

    # Eğitim sonunda üretilen son resimleri göster
    fig = plt.figure(figsize=(8, 8))
    plt.axis("off")
    ims = [[plt.imshow(np.transpose(i, (1, 2, 0)), animated=True)] for i in img_list]
    # import matplotlib.animation as animation
    # ani = animation.ArtistAnimation(fig, ims, interval=1000, repeat_delay=1000, blit=True)
    # plt.show()
    # Son imajı göstermek için, animasyon yerine sadece sonuncuyu çizelim
    plt.imshow(np.transpose(img_list[-1], (1, 2, 0)))
    plt.savefig(f"{GENERATED_IMAGES_DIR}/final_generated_images.png")
    plt.show()

    print(f"Oluşturulan resimler '{GENERATED_IMAGES_DIR}' dizinine kaydedildi.")
    print(f"Model checkpoint'leri '{CHECKPOINT_DIR}' dizinine kaydedildi.")