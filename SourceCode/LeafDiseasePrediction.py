import os
import numpy as np
import streamlit as st
from PIL import Image, ImageEnhance
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import Counter

IMAGE_SIZE = (32, 32)

# Define class merge logic
merge_dict = {
    "Grape___Black_rot": "Grape___Complex_Disease",
    "Grape___Esca_(Black_Measles)": "Grape___Complex_Disease",
    "Potato___Early_blight": "Potato___Blight",
    "Potato___Late_blight": "Potato___Blight",
    "Tomato___Early_blight": "Tomato___Blight",
    "Tomato___Late_blight": "Tomato___Blight",
    "Tomato___Bacterial_spot": "Tomato___Bacterial_Complex",
    "Tomato___Target_Spot": "Tomato___Bacterial_Complex",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato___Mite_or_Virus",
    "Tomato___Tomato_mosaic_virus": "Tomato___Mite_or_Virus"
}

# Validate image files
def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except:
        return False

# Extract features
def extract_features(image_path):
    img = Image.open(image_path).resize(IMAGE_SIZE).convert('RGB')
    return np.array(img).flatten().reshape(1, -1)

# Optional image augmentation
def augment_image(img):
    flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
    enhancer = ImageEnhance.Brightness(img)
    brighter = enhancer.enhance(1.2)
    return [img, flipped, brighter]

# Load dataset with merge + augmentation
def load_dataset(dataset_root, augment=False):
    image_data, labels = [], []
    label_map = {}
    label_counter = 0
    for root, _, files in os.walk(dataset_root):
        original_class = os.path.basename(root)
        if root == dataset_root:
            continue
        class_name = merge_dict.get(original_class, original_class)
        if class_name not in label_map:
            label_map[class_name] = label_counter
            label_counter += 1
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                path = os.path.join(root, file)
                if is_valid_image(path):
                    img = Image.open(path).resize(IMAGE_SIZE).convert('RGB')
                    variants = augment_image(img) if augment else [img]
                    for v in variants:
                        image_data.append(np.array(v).flatten())
                        labels.append(label_map[class_name])
    return image_data, labels, label_map

# Dataset paths
train_path = "C:\\Users\\amida_tbq6\\Downloads\\train"
test_path = 'c:\\Users\\amida_tbq6\\Downloads\\test'

# Load data with merged classes
train_data, train_labels, label_map = load_dataset(train_path, augment=True)
test_data, test_labels, _ = load_dataset(test_path)
inv_label_map = {v: k for k, v in label_map.items()}

# UI
st.title("🍂 Leaf Disease Classifier (Merged & Optimized)")

if not train_data or not test_data:
    st.error("Training or testing data is empty. Check your dataset paths.")
    st.stop()

# PCA
pca = PCA(n_components=100)
train_data = pca.fit_transform(train_data)
test_data = pca.transform(test_data)

# Handle class imbalance
class_counts = Counter(train_labels)
class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}

# Train model
model = RandomForestClassifier(n_estimators=100, class_weight=class_weights, random_state=42)
model.fit(train_data, train_labels)

# Predict
predictions = model.predict(test_data)

# Report
st.subheader("📊 Classification Report")
report = classification_report(
    test_labels,
    predictions,
    target_names=[inv_label_map[i] for i in sorted(inv_label_map)],
    output_dict=False
)
st.code(report)

# Confusion Matrix
st.subheader("🔍 Normalized Confusion Matrix")
cm = confusion_matrix(test_labels, predictions)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
fig, ax = plt.subplots(figsize=(12, 10))
labels_short = [f"{i} - {inv_label_map[i][:18]}" for i in sorted(inv_label_map)]
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap='coolwarm',
            xticklabels=labels_short, yticklabels=labels_short)
plt.xlabel('Predicted')
plt.ylabel('Actual')
st.pyplot(fig)

# Per-Class Accuracy
st.subheader("📈 Per-Class Accuracy")
per_class_accuracy = []
total = np.sum(cm)
for i in range(len(cm)):
    TP = cm[i][i]
    FN = np.sum(cm[i]) - TP
    FP = np.sum(cm[:, i]) - TP
    TN = total - (TP + FP + FN)
    acc = (TP + TN) / total
    per_class_accuracy.append(acc)
accuracy_table = pd.DataFrame({
    'Class': [inv_label_map[i] for i in range(len(cm))],
    'Accuracy': [f"{acc:.2f}" for acc in per_class_accuracy]
})
st.dataframe(accuracy_table)

# Image upload prediction
uploaded = st.file_uploader("📥 Upload a leaf image to classify", type=["jpg", "jpeg", "png"])
if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded Image", use_column_width=True)
    features = features = extract_features(uploaded)
    features = pca.transform(features)
    pred = model.predict(features)[0]
    st.success(f"Prediction: **{inv_label_map[pred]}**")