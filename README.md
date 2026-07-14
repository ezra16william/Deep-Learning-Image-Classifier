# 🐱🐶 Deep Learning Image Classifier

A Deep Learning based Image Classification project that classifies images as **Cat** or **Dog** using **TensorFlow**, **Keras**, and **MobileNetV2 (Transfer Learning)**.

---

## 📌 Project Overview

This project uses a pre-trained **MobileNetV2** model with Transfer Learning to classify cat and dog images. The model is trained on the PetImages dataset and can predict whether an input image is a **Cat** or a **Dog** with high accuracy.

---

## 🚀 Features

- Image Classification using Deep Learning
- MobileNetV2 Transfer Learning
- Data Augmentation
- Training & Validation Accuracy Graphs
- Predict Cat or Dog from a New Image
- Model Saved in `.keras` Format

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Pillow

---

## 📂 Dataset

Dataset Structure:

```
dataset/
└── PetImages/
    ├── Cat/
    └── Dog/
```

---

## 📁 Project Structure

```
Deep-Learning-Image-Classifier/
│
├── dataset/
│   └── PetImages/
│       ├── Cat/
│       └── Dog/
│
├── model/
│   └── cats_dogs_model.keras
│
├── test_images/
│   ├── cat.jpg
│   └── dog.jpg
│
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Deep-Learning-Image-Classifier.git
```

Move into the project folder:

```bash
cd Deep-Learning-Image-Classifier
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python train.py
```

The trained model will be saved as:

```
model/cats_dogs_model.keras
```

---

## 🔍 Predict an Image

Open `predict.py` and change the image path if needed.

Example:

```python
img_path = "test_images/dog.jpg"
```

Run:

```bash
python predict.py
```

Example Output:

```
🐶 Prediction : Dog
Confidence : 99.99%
```

or

```
🐱 Prediction : Cat
Confidence : 99.98%
```

---

## 📈 Model Performance

- Training Accuracy: ~98%
- Validation Accuracy: ~97%
- Binary Classification
- Loss Function: Binary Crossentropy
- Optimizer: Adam

---

## 🧠 Model Used

- MobileNetV2
- Transfer Learning
- GlobalAveragePooling2D
- Dense Layer (128)
- Sigmoid Output Layer

---

## 📷 Sample Predictions

✔ Dog Image → 🐶 Dog

✔ Cat Image → 🐱 Cat

---

## 👨‍💻 Author

**Ezra William**

Artificial Intelligence & Data Science Student

Panimalar Engineering College

---

## ⭐ If you like this project

Give this repository a ⭐ on GitHub.