import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("fruit_model.keras")

IMG_SIZE = 224  # Must match training size

def predict_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    if not file_path:
        return

    # Open and preprocess image
    img = Image.open(file_path).convert("RGB")
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))

    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)[0][0]

    # Since {'fresh': 0, 'rotten': 1}
    if prediction >= 0.5:
        result = "Rotten"
        confidence = prediction
    else:
        result = "Fresh"
        confidence = 1 - prediction

    result_label.config(
        text=f"Prediction: {result}\nConfidence: {confidence*100:.2f}%"
    )

    # Display original image (not resized)
    img_display = img.resize((300, 300))
    img_tk = ImageTk.PhotoImage(img_display)
    image_label.config(image=img_tk)
    image_label.image = img_tk


# GUI setup
root = tk.Tk()
root.title("Banana Freshness Detector")
root.geometry("400x500")

btn = tk.Button(root, text="Upload Image", command=predict_image)
btn.pack(pady=20)

image_label = tk.Label(root)
image_label.pack()

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=20)

root.mainloop()