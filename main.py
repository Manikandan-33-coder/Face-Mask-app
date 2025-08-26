import os
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ----------------------------
# Dataset configuration
# ----------------------------
dataset_path = r"C:\Users\smgop\Desktop\Task\Face Mask App\archive (19)\Dataset"   # <-- make sure this path is correct
target_size = (150, 150)
classes = ["mask_weared_incorrect", "with_mask", "without_mask"]

# ----------------------------
# Resize images (ensures uniform size)
# ----------------------------
def resize_images(base_path):
    for cls in classes:
        folder_path = os.path.join(base_path, cls)
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            try:
                img = Image.open(img_path)
                img = img.resize(target_size)
                img.save(img_path)
            except Exception as e:
                print(f"Couldn't process image: {img_path} | Error: {e}")

resize_images(dataset_path)

# ----------------------------
# Data Generators
# ----------------------------
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=target_size,
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=target_size,
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# ----------------------------
# CNN Model
# ----------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ----------------------------
# Train Model with EarlyStopping
# ----------------------------
es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=15,
    callbacks=[es]
)

# ----------------------------
# Save the trained model
# ----------------------------
model.save("face_mask_Detection_cnn_model.h5")
print("✅ Model saved successfully as face_mask_Detection_cnn_model.h5")
