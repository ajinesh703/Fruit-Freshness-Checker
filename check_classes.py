import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(validation_split=0.2)

gen = datagen.flow_from_directory(
    "dataset",
    target_size=(224,224),
    class_mode="binary",
    subset="training"
)

print("Class Indices:", gen.class_indices)