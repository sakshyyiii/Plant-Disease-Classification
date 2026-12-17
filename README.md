# 🌿 Plant Disease Classification Using Deep Learning

An image-based plant disease classification project built using **TensorFlow, Keras, and MobileNetV2**. The model identifies plant leaf diseases from images and predicts the most likely class.

## 📌 Project Overview

Plant diseases can affect crop health and agricultural productivity. This project uses transfer learning with MobileNetV2 to classify plant leaf images into 15 different disease and healthy categories.

The project also includes a Streamlit web application where users can upload a leaf image and view the model's predictions.

## 🎯 Key Features

- Classifies plant leaves into 15 categories.
- Uses MobileNetV2 with ImageNet pretrained weights.
- Transfer learning for image classification.
- Image preprocessing and data augmentation.
- Displays Top-3 predictions.
- Interactive Streamlit web application.

## 🧠 Model Architecture

The model uses MobileNetV2 as its feature extraction backbone.

Architecture:

1. Input image: 224 × 224 × 3
2. MobileNetV2 (pretrained on ImageNet)
3. Global Average Pooling
4. Dropout (0.2)
5. Dense layer with 15 output classes and Softmax activation.

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 84.14% |
| Test Loss | 0.5246 |
| Number of Classes | 15 |
| Input Image Size | 224 × 224 |
| Model Architecture | MobileNetV2 |
| Optimizer | Adam |
These results are from the held-out test set. Performance on real-world leaf images may differ.

## 🗂️ Dataset

The project uses the PlantVillage dataset, containing images of healthy and diseased plant leaves.

- Dataset source: [Kaggle – Plant Disease Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)
- Number of classes used: 15
- Image format: RGB

The dataset is not included in this repository.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- NumPy
- Pillow
- Streamlit
- Scikit-learn
- Matplotlib

## 🚀 Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/sakshyyiii/Plant-Disease-Classification.git
cd Plant-Disease-Classification
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
python -m streamlit run app.py
```

Upload a plant leaf image to view the predictions.

## ⚠️ Limitations

- The model recognizes only the 15 classes included in training.
- PlantVillage images have relatively controlled backgrounds.
- Predictions on unfamiliar plants, backgrounds, or real-world conditions may be unreliable.
- Softmax scores are not calibrated probabilities and should not be treated as guaranteed diagnostic confidence.

This project is intended for educational and experimental purposes, not as a replacement for expert agricultural diagnosis.


## Application Preview

### Homepage
![App Homepage](screenshots/app_homepage.png)

### Prediction Result
![Prediction Result](screenshots/prediction_result.png)


## 👩‍💻 Author

**Sakshyyiii**

GitHub: [@sakshyyiii](https://github.com/sakshyyiii)