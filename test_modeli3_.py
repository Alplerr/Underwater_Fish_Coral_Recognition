
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import tensorflow as tf


model = tf.keras.models.load_model("my_model.h5")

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

