import os
import cv2
import numpy as np
import json
import matplotlib.pyplot as plt
# Gerekli kütüphaneleri yükledim

# Görüntülerin ve maskelerin klasör yollarını tanımladım.
image_folder = "C:/Users/MONSTER/Desktop/Projedosyasigoruntuisleme/data/suim-dataset/train/images"
mask_folder = "C:/Users/MONSTER/Desktop/Projedosyasigoruntuisleme/data/suim-dataset/train/masks"



# COCO formatındaki maskeleri JSON dosyasından yükledim/maskelerin boyutlarını belirledim.
def load_masks_from_coco_file(coco_file, image_size=(640, 640)):
    #Json dosyasını oku ve içeriğini data değişkenine yükledim.
    with open(coco_file, 'r') as f:
        data = json.load(f)
#Maskeleri saklamak için boş liste oluşturdum.
    masks = []
    for annotation in data['annotations']:
        # COCO formatındaki 'segmentation' bilgisiyle maskeleri çıkarın
        mask = np.zeros(image_size, dtype=np.uint8)  # Maskeyi sıfır şeklinde başlattım.
        #Maskenin çokgen koordinatlarını içerir.
        for segmentation in annotation['segmentation']:
            # Segmentation verilerini kullanarak maske oluşturur.
            polygon = np.array(segmentation).reshape(-1, 2)
            cv2.fillPoly(mask, [polygon], 255)
#Masks listesine ekle oluşturulan maskeyi
        masks.append(mask)

    return np.array(masks)

#tanımlanan load_masks_from_coco_file fonksiyonunu kullanarak maskeleri JSON dosyasından yükler.
coco_file = 'C:/Users/MONSTER/Desktop/Projedosyasigoruntuisleme/data/suim-dataset/train/masks/_annotations.coco.json'
masks = load_masks_from_coco_file(coco_file)
print(f"Toplam maskeler: {len(masks)}")

# İlk maskeyi gri tonlamalı görüntü olarak görselleştir, başlık ekler ve ekranda gösterir.
plt.imshow(masks[0], cmap='gray')
plt.title('İlk Maske')
plt.show()

# Görüntüleri 'images' klasöründen yükleriz.
def load_images_from_folder(folder):
    images = []
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path)
        if img is not None:
            images.append(img)
    return np.array(images)

# Maskeleri 'masks' klasöründen yükler
def load_masks_from_folder(folder):
    masks = []
    for filename in os.listdir(folder):
        mask_path = os.path.join(folder, filename)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # Maskeler genellikle tek kanal (grayscale) olur
        if mask is not None:
            masks.append(mask)
    return np.array(masks)
#Görüntü ve maske dosyalarını ayarlar ve görüntüleri ve json dosyasından maskeleri yükler.
if __name__ == "__main__":
    data_folder = "C:/Users/MONSTER/Desktop/Projedosyasigoruntuisleme/data/suim-dataset/train"
    images_folder = os.path.join(data_folder, "images")
    masks_folder = os.path.join(data_folder, "masks")

    # Görüntüleri yükleriz.
    images = load_images_from_folder(images_folder)

    # COCO formatındaki maskeleri yükleriz.
    coco_file = os.path.join(masks_folder, "_annotations.coco.json")
    masks = load_masks_from_coco_file(coco_file)


# Maskelerin sayısını ve ilk 5 maskeyi yazdırır.
mask_files = os.listdir(masks_folder)
print(f"Toplam maskeler: {len(mask_files)}")  # Maskelerin sayısını yazdırır.
print(f"Maske dosyalarının örnekleri: {mask_files[:5]}")  # İlk birkaç maskeyi yazdırır

# Görüntü ve maske dosyalarının eşleşmesini kontrol eder
image_files = sorted(os.listdir(image_folder))
mask_files = sorted(os.listdir(mask_folder))

# Dosyaların eşleşmesini kontrol et
for image_file, mask_file in zip(image_files, mask_files):
    image_name = os.path.splitext(image_file)[0]  # uzantıyı ayırır
    mask_name = os.path.splitext(mask_file)[0]   # Uzantıdan ayırır
    
  


        