import os
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# Dataset path
dataset_path = "dataset/PetImages"

print("Dataset Path:", dataset_path)

if os.path.exists(dataset_path):
    print("✅ Dataset Found")
else:
    print("❌ Dataset Not Found")

# ==========================
# Remove Corrupted Images
# ==========================

from PIL import Image

print("🔍 Checking for corrupted images...")

deleted = 0

for folder in ["Cat", "Dog"]:
    folder_path = os.path.join(dataset_path, folder)

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        try:
            with Image.open(file_path) as img:
                img.verify()
        except Exception:
            print("❌ Deleted:", file_path)
            os.remove(file_path)
            deleted += 1

print(f"✅ Finished! Removed {deleted} corrupted images.")

    # Data Augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# Training Data
train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

# Validation Data
validation_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)

print("✅ Data Loaded Successfully")

# Load Pretrained MobileNetV2
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# Add our classification layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
output = Dense(1, activation='sigmoid')(x)

# Final Model
model = Model(inputs=base_model.input, outputs=output)

# Compile Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("✅ Model Created Successfully")
model.summary()
# Train the Model
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=5
)

print("✅ Training Completed")
...
# Compile Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("✅ Model Created Successfully")
model.summary()

# ===========================
# Train the Model
# ===========================

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=5
)

print("✅ Training Completed")

# ===========================
# STEP 10 - Plot Accuracy
# ===========================

plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# ===========================
# Plot Loss
# ===========================

plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
# Save the model
os.makedirs("model", exist_ok=True)

model.save("model/cats_dogs_model.keras")

print("✅ Model Saved Successfully")