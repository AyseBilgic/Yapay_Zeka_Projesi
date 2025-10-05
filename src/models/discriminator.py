# dcgan_portrait_generation/src/models/discriminator.py
import torch
import torch.nn as nn
from config import FEATURES_DISC, CHANNELS_IMG, IMAGE_SIZE

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            # Giriş: CHANNELS_IMG x IMAGE_SIZE x IMAGE_SIZE resim
            nn.Conv2d(CHANNELS_IMG, FEATURES_DISC, kernel_size=4, stride=2, padding=1), # (N, FEATURES_DISC, 32, 32)
            nn.LeakyReLU(0.2), # İlk katmanda Batch Normalization yok

            self._block(FEATURES_DISC, FEATURES_DISC * 2, 4, 2, 1), # (N, FEATURES_DISC * 2, 16, 16)
            self._block(FEATURES_DISC * 2, FEATURES_DISC * 4, 4, 2, 1), # (N, FEATURES_DISC * 4, 8, 8)
            self._block(FEATURES_DISC * 4, FEATURES_DISC * 8, 4, 2, 1), # (N, FEATURES_DISC * 8, 4, 4)

            # Çıkış katmanı: (N, 1, 1, 1) - resmin gerçek mi sahte mi olduğunu gösteren skor
            nn.Conv2d(FEATURES_DISC * 8, 1, kernel_size=4, stride=1, padding=0),
            # nn.Sigmoid() # BCEWithLogitsLoss kullanacağımız için burada sigmoid kullanmıyoruz
        )

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False, # Batch Normalization ile bias'a gerek yok
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.net(x)

# Modelin doğru çalıştığını test etmek için
if __name__ == "__main__":
    img = torch.randn(1, CHANNELS_IMG, IMAGE_SIZE, IMAGE_SIZE)
    disc = Discriminator()
    output = disc(img)
    print(f"Discriminator output shape: {output.shape}")
    assert output.shape == (1, 1, 1, 1), "Discriminator output shape is incorrect!"