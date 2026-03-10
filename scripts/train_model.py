import os
import cv2
import numpy as np
import json
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Flatten, Dense, Input, Conv2DTranspose, Reshape
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import Callback
import matplotlib.pyplot as plt
from pycocotools import mask as coco_mask

# Maskeleri yeniden boyutlandırmak için hedef boyut
TARGET_MASK_SIZE = (28, 28)

# Model tanımı
def create_model(input_shape, num_classes):
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape, pooling='avg')
    x = Dense(256, activation='relu')(base_model.output)
    x = Reshape((1, 1, 256))(x)  # Şekli yeniden düzenle
    x = Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(x)
    output = Conv2DTranspose(num_classes, (28, 28), padding='same', activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)

    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Callback: Model eğitiminin başladığını ve tamamlandığını yazdırır
class TrainingLogger(Callback):
    def on_train_begin(self, logs=None):
        print("Model eğitimi başladı!")

    def on_train_end(self, logs=None):
        print("Model eğitimi tamamlandı!")

# COCO formatındaki maskeleri JSON dosyasından yükler
def load_masks_from_coco_file(coco_file, image_size=(224, 224), mask_size=TARGET_MASK_SIZE):
    with open(coco_file, 'r') as f:
        data = json.load(f)

    masks = []
    for annotation in data['annotations']:
        if 'segmentation' not in annotation or not annotation['segmentation']:  # Eksik segmentation varsa atla
            continue

        # Eğer segmentation poligon formatında ise
        if isinstance(annotation['segmentation'], list):
            mask = np.zeros(image_size, dtype=np.uint8)
            for segmentation in annotation['segmentation']:
                polygon = np.array(segmentation).reshape(-1, 2)
                cv2.fillPoly(mask, [polygon.astype(int)], 255)

        # Eğer segmentation RLE formatında ise
        elif isinstance(annotation['segmentation'], dict):
            rle = annotation['segmentation']
            mask = coco_mask.decode(rle)  # RLE segmentasyonunu çöz

        # Maskeyi yeniden boyutlandır
        resized_mask = cv2.resize(mask, mask_size)
        masks.append(resized_mask)

    return np.array(masks)

# Görüntüleri ve maskeleri yükler
def load_images_and_masks(images_folder, coco_file):
    image_files = os.listdir(images_folder)
    images = []
    masks = load_masks_from_coco_file(coco_file)

    for image_file in image_files:
        image_path = os.path.join(images_folder, image_file)
        if image_file.lower().endswith(('.jpg', '.png', '.jpeg')):
            image = cv2.imread(image_path)
            if image is not None:
                image = cv2.resize(image, (224, 224))
                images.append(image)

    return np.array(images), masks

if __name__ == "__main__":
    images_folder = "C:/Users/MONSTER/Desktop/Projedosyasigoruntuisleme/data/suim-dataset/train/images"
    coco_file = "C:/Users/MONSTER/Desktop/Projedosyasigoruntuisleme/data/suim-dataset/train/masks/_annotations.coco.json"

    images, masks = load_images_and_masks(images_folder, coco_file)

    # Maskeleri normalize et ve kategorize hale getirir
    masks = masks / 255.0
    masks = to_categorical(masks, num_classes=2)  

    # Görüntüleri normalize ederiz
    images = images / 255.0

    # Modeli oluşturur
    model = create_model((224, 224, 3), 2)
    model.summary()

    # Maskeler ve görüntülerin boyutlarını kontrol edilir
    print(f"Görüntü sayısı: {images.shape[0]}")
    print(f"Maske sayısı: {masks.shape[0] if masks.size > 0 else 'Maskeler boş!'}")

    if masks.size == 0:
        raise ValueError("Maskeler JSON dosyasından doğru şekilde yüklenemedi. Lütfen dosyanın formatını kontrol edin.")

    # Eğitim
    history = model.fit(
        images,
        masks,
        batch_size=4,  # Daha küçük batch_size
        epochs=10,  # Eğitim süresini artır
        validation_split=0.2,
        verbose=1,
        callbacks=[TrainingLogger()]
    )

    # Eğitim tamamlandıktan sonra sonuçları görselleştirir
    plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
    plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
    plt.title('Eğitim ve Doğrulama Doğruluğu')
    plt.xlabel('Epoch')
    plt.ylabel('Doğruluk')
    plt.legend()
    plt.show()

    plt.plot(history.history['loss'], label='Eğitim Kaybı')
    plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
    plt.title('Eğitim ve Doğrulama Kaybı')
    plt.xlabel('Epoch')
    plt.ylabel('Kayıp')
    plt.legend()
    plt.show()

    print("Masks shape after loading:", masks.shape)
