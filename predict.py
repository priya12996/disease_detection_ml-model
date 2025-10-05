import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load your trained model
model = tf.keras.models.load_model("best_model.h5")

# Load class labels
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

# Function to predict disease from an image
def predict_disease(img_path):
    # Load and preprocess the image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # normalize

    # Get prediction
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])

    return labels[predicted_class], confidence

# Example usage
img_path = "test_leaf.jpg"  # replace with your image file
disease, conf = predict_disease(img_path)
print(f"Predicted Disease: {disease} (Confidence: {conf:.2f})")
