# dcgan_portrait_generation/src/models/generator.py
import torch
import torch.nn as nn
from config import FEATURES_GEN, Z_DIM, CHANNELS_IMG, IMAGE_SIZE

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            # Giriş: Z_DIM x 1 x 1 latent vektör
            self._block(Z_DIM, FEATURES_GEN * 8, 4, 1, 0), # (N, Z_DIM, 1, 1) -> (N, FEATURES_GEN * 8, 4, 4)
            self._block(FEATURES_GEN * 8, FEATURES_GEN * 4, 4, 2, 1), # (N, FEATURES_GEN * 4, 8, 8)
            self._block(FEATURES_GEN * 4, FEATURES_GEN * 2, 4, 2, 1), # (N, FEATURES_GEN * 2, 16, 16)
            self._block(FEATURES_GEN * 2, FEATURES_GEN, 4, 2, 1), # (N, FEATURES_GEN, 32, 32)
            # Çıkış katmanı: (N, CHANNELS_IMG, IMAGE_SIZE, IMAGE_SIZE)
            nn.ConvTranspose2d(FEATURES_GEN, CHANNELS_IMG, kernel_size=4, stride=2, padding=1),
            nn.Tanh() # Resim piksellerini [-1, 1] aralığına normalize eder
        )

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False, # Batch Normalization ile bias'a gerek yok
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)

# Modelin doğru çalıştığını test etmek için
if __name__ == "__main__":
    noise = torch.randn(1, Z_DIM, 1, 1)
    gen = Generator()
    img = gen(noise)
    print(f"Generator output shape: {img.shape}")
    assert img.shape == (1, CHANNELS_IMG, IMAGE_SIZE, IMAGE_SIZE), "Generator output shape is incorrect!"