# 📦 Image Classification Project

This project focuses on building an image classification model using TensorFlow and MobileNetV2 to identify five classes of waste materials. It includes data augmentation, training with transfer learning, evaluation with a confusion matrix, and model export in multiple formats (SavedModel, TFLite, and TensorFlow.js).

## 📁 Dataset Garbage

- Source: https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2 Custom dataset split into `train`, `val`, and `test` directories.
- Selected Classes:
  - battery
  - biological
  - cardboard
  - clothes
  - glass

## 🧪 Environment Requirements

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

### `requirements.txt`

```
tensorflow
numpy
matplotlib
Pillow
scikit-learn
```

## 🚀 Project Workflow

1. **Data Preparation**:
   - Image resizing to 224x224
   - Data augmentation applied to training set
2. **Model Architecture**:
   - Transfer learning with `MobileNetV2`
   - Additional layers: GlobalAveragePooling, Dense, Dropout
3. **Training**:
   - EarlyStopping & ModelCheckpoint callbacks
   - Accuracy target >85%
4. **Evaluation**:
   - Confusion matrix visualization
   - Classification report
5. **Exporting Models**:
   - SavedModel: `model_saved/`
   - TFLite: `model.tflite`
   - TensorFlow.js: `tfjs_model/`

## 🧠 Inference Example (SavedModel)

```python
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np

model = load_model("model_saved")
image_path = "test_image.jpg"
img = load_img(image_path, target_size=(224, 224))
img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
preds = model.predict(img_array)
print("Predicted class:", np.argmax(preds), "with confidence:", np.max(preds))
```

## 📌 Notes

- TensorFlow version used: 2.15.0
- If using virtual environments, activate it before running the project.

## 📬 Author

- Created for Dicoding Final Submission Project
- By: Dian Pandu Syahfitra
