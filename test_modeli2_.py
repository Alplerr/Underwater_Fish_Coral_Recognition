
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import tensorflow as tf
import os
import cv2
import numpy as np
import json
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D, GlobalAveragePooling2D, Reshape, Conv2DTranspose, Input
from tensorflow.keras.models import Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# Maskeler için hedef boyutu yazıyoruz.
TARGET_MASK_SIZE = (28, 28)

# ResNet50 tabanlı modelin oluşturuyoruz.
def create_resnet50_model(input_shape, num_classes):
    # ResNet50 modeli (include_top=False, son katmanlar hariç)
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)

    # Base model'in çıktısını alıyoruz
    x = base_model.output
    x = GlobalAveragePooling2D()(x)  # Boyutları küçültür

    # Boyutları uygun hale getirmek için reshape işlemi
    x = Reshape((1, 1, 2048))(x)  # 4D formata dönüştürme işlemi (batch_size, 1, 1, 2048)

    # Sonraki Conv2D katmanları
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D(size=(28, 28))(x)  # Boyutu arttırıyoruz (28x28)

    # Maskeler için son katman
    output = Conv2D(num_classes, (1, 1), activation='softmax', padding='same')(x)

    model = Model(inputs=base_model.input, outputs=output)

    # Modeli derliyoruz
    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# COCO formatındaki maskeleri JSON dosyasından yükleriz.
def load_masks_from_coco_file(coco_file, image_size=(224, 224), mask_size=TARGET_MASK_SIZE):
    with open(coco_file, 'r') as f:
        data = json.load(f)

    masks = []
    for annotation in data['annotations']:
        if not annotation.get('bbox'):  # Eksik bbox varsa atla bunu kullanmak zorunda kaldım çünkü json dosyasında eksiklik vardı.
            continue

        mask = np.zeros(image_size, dtype=np.uint8)
        
        # Bounding box kullanarak maskeyi oluşturuyoruz
        xmin, ymin, width, height = annotation['bbox']
        xmin, ymin, width, height = int(xmin), int(ymin), int(width), int(height)
        mask[ymin:ymin+height, xmin:xmin+width] = 255  # Bbox içindeki bölgeyi beyaz yap

        # Maskeyi yeniden boyutlandır
        resized_mask = cv2.resize(mask, mask_size)
        masks.append(resized_mask)

    return np.array(masks)

# Görüntüleri ve maskeleri yükleriz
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

    # Maskeleri normalize et ve kategorize hale getirir.
    masks = masks / 255.0
    masks = to_categorical(masks, num_classes=2)

    # Görüntüleri normalize edilir.
    images = images / 255.0

    # ResNet50 tabanlı model oluştururuz.
    model = create_resnet50_model((224, 224, 3), 2)
    model.summary()

    # Eğitim
    history = model.fit(
        images,
        masks,
        batch_size=4,  
        epochs=10,  
        validation_split=0.2,
        verbose=1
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


# Modeli test setiyle test edelim
# Yalnızca görüntüleri ve maskeleri test verisinden alıyoruz
test_images, test_masks = load_images_and_masks(test_images_folder, coco_file)

# Modeli test setiyle değerlendirelim
predictions = model.predict(test_images)

# Metriklerin hesaplanması
# Doğruluk (accuracy)
accuracy = np.mean(np.equal(test_masks, predictions))  # maskelerin eşitliği üzerinden doğruluk hesaplanır

# Hata oranı (Error rate)
error_rate = 1 - accuracy

# Precision, Recall, F1 Skoru
precision = precision_score(test_masks.flatten(), predictions.flatten())
recall = recall_score(test_masks.flatten(), predictions.flatten())
f1 = f1_score(test_masks.flatten(), predictions.flatten())

# IoU (Intersection over Union)
iou = np.sum(np.logical_and(test_masks, predictions)) / np.sum(np.logical_or(test_masks, predictions))

# Modeli kaydedelim
model.save("my_model.h5")

# Modelinizi test setiyle test edelim
# Yalnızca görüntüleri ve maskeleri test verisinden alıyoruz
test_images, test_masks = load_images_and_masks(test_images_folder, coco_file)

# Modeli test setiyle değerlendirelim
predictions = model.predict(test_images)

# Metriklerin hesaplanması
# Doğruluk (accuracy)
accuracy = np.mean(np.equal(test_masks, predictions))  # maskelerin eşitliği üzerinden doğruluk hesaplanır

# Hata oranı (Error rate)
error_rate = 1 - accuracy

# Precision, Recall, F1 Skoru
precision = precision_score(test_masks.flatten(), predictions.flatten())
recall = recall_score(test_masks.flatten(), predictions.flatten())
f1 = f1_score(test_masks.flatten(), predictions.flatten())

# IoU (Intersection over Union)
iou = np.sum(np.logical_and(test_masks, predictions)) / np.sum(np.logical_or(test_masks, predictions))

# Çıktıları yazdırma
print("Doğruluk (Accuracy):", accuracy)
print("Hata Oranı (Error Rate):", error_rate)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Skoru:", f1)
print("IoU:", iou)


