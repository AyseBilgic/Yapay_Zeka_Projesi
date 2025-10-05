# dcgan_portrait_generation/src/utils/data_loader.py
import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np

def get_celeba_dataloader(data_path, image_size, batch_size, num_workers=2):
    """
    CelebA veri setini yükler ve DataLoader objesini döndürür.
    Görselleri [-1, 1] aralığına normalize eder.
    """
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), # Pikselleri [-1, 1] aralığına ölçekler
    ])

    # CelebA veri setinin 'img_align_celeba' klasörü içinde olduğu varsayılır.
    # Örneğin: data/celeba/img_align_celeba/000001.jpg
    dataset = datasets.ImageFolder(root=os.path.join(data_path, "img_align_celeba"),
                                   transform=transform)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    print(f"Loaded {len(dataset)} images from {os.path.join(data_path, 'img_align_celeba')}")
    return dataloader

def show_batch(dataloader, title=""):
    """DataLoader'dan bir batch görseli gösterir."""
    for i, (images, _) in enumerate(dataloader):
        plt.figure(figsize=(8, 8))
        plt.axis("off")
        plt.title(title)
        plt.imshow(np.transpose(vutils.make_grid(images[:64], padding=2, normalize=True).cpu(), (1, 2, 0)))
        plt.show()
        break # Sadece ilk batch'i göster

# Test etmek için
if __name__ == "__main__":
    from config import DATA_PATH, IMAGE_SIZE, BATCH_SIZE

    # Lütfen CelebA veri setini indirdiğinizden ve "data/celeba/img_align_celeba" yolunda olduğundan emin olun.
    # Eğer indirilmediyse, bu kod çalışmayacaktır.
    if os.path.exists(os.path.join(DATA_PATH, "img_align_celeba")):
        dataloader = get_celeba_dataloader(DATA_PATH, IMAGE_SIZE, BATCH_SIZE)
        print(f"Number of batches: {len(dataloader)}")
        # Bir örnek batch göster
        show_batch(dataloader, "Sample CelebA Images")
    else:
        print(f"HATA: CelebA veri seti bulunamadı. Lütfen '{os.path.join(DATA_PATH, 'img_align_celeba')}' dizinine indirin.")
        print("CelebA veri setini Kaggle'dan veya resmi siteden 'img_align_celeba.zip' dosyasını indirip,")
        print(f"'{DATA_PATH}' klasörünün içine extract ederek 'img_align_celeba' klasörünü oluşturmanız gerekmektedir.")