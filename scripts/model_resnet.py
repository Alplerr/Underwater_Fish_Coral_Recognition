from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import Adam

#1. `ResNet50` modeli oluşturuluyor, `imagenet` ağırlıkları kullanılıyor.
    #    - `weights='imagenet'`: Model, ImageNet veri setiyle önceden eğitilmiş ağırlıkları kullanacak.
    #    - `include_top=False`: Fully connected (tam bağlı) katmanlar çıkarılıyor; yalnızca özellik çıkarıcı kısmı kullanılacak.
    #    - `input_shape=input_shape`: Giriş veri boyutları tanımlanıyor. Örneğin, (224, 224, 3) giriş resimlerinin boyutudur


def create_model(input_shape, num_classes):
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
   #  ResNet50'nin çıktılarını düzleştirerek (flatten) tam bağlı katmana uygun hale getiriyoruz.
    x = Flatten()(base_model.output)
    x = Flatten()(base_model.output)
    x = Dense(256, activation='relu')(x)
    output = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    model = create_model((224, 224, 3), 2)  
    model.summary()




