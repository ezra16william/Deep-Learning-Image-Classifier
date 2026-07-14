import tensorflow as tf
print(tf.__version__)
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("model/cats_dogs_model.keras")

# Image path
img_path = input("Enter image path: ")# Change this image when testing

# Load image
img = image.load_img(img_path, target_size=(224, 224))

# Convert image to array
img_array = image.img_to_array(img)

# Expand dimensions
img_array = np.expand_dims(img_array, axis=0)

# Normalize
img_array = img_array / 255.0

# Prediction
prediction = model.predict(img_array)

if prediction[0][0] > 0.5:
    print("🐶 Prediction : Dog")
    print("Confidence :", prediction[0][0] * 100, "%")
else:
    print("🐱 Prediction : Cat")
    print("Confidence :", (1 - prediction[0][0]) * 100, "%")