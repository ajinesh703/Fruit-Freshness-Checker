import tensorflow as tf
import numpy as np
import cv2
import os
import random
import matplotlib.pyplot as plt

IMG_SIZE = 224

# Load trained model
model = tf.keras.models.load_model("fruit_model.h5")

# Get class names from train folder
class_names = sorted(os.listdir("dataset/train"))

print("Classes:", class_names)

# Pick random class from validation folder
validation_path = "dataset/validation"
available_classes = os.listdir(validation_path)

random_class = random.choice(available_classes)
image_folder = os.path.join(validation_path, random_class)

# Pick random image
random_image = random.choice(os.listdir(image_folder))
image_path = os.path.join(image_folder, random_image)

print("Testing Image:", image_path)

# Read image
img = cv2.imread(image_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

# Normalize image (VERY IMPORTANT)
img_array = img_resized / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)
predicted_index = np.argmax(prediction)
predicted_class = class_names[predicted_index]
confidence = np.max(prediction) * 100

# Show image
plt.imshow(img_rgb)
plt.title(f"Actual: {random_class}\nPredicted: {predicted_class}\nConfidence: {confidence:.2f}%")
plt.axis("off")
plt.show()

print("Actual Class:", random_class)
print("Predicted Class:", predicted_class)
print("Confidence:", f"{confidence:.2f}%")