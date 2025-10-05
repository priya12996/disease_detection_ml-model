import tensorflow as tf
from tensorflow.keras.models import load_model

# Load your trained model
model = load_model("best_model.h5")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save TFLite model
with open("disease_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ TFLite model saved as disease_model.tflite")
