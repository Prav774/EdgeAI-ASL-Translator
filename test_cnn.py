import tensorflow as tf
import numpy as np

print("Loading model...")

model = tf.keras.models.load_model("asl_cnn_model.h5")

print("\nModel Loaded Successfully")
print("Input Shape :", model.input_shape)
print("Output Shape:", model.output_shape)

dummy = np.random.rand(1, 64, 64, 3).astype("float32")

prediction = model.predict(dummy)

print("\nPrediction Shape:", prediction.shape)
print("Max Confidence:", np.max(prediction))
print("Predicted Class Index:", np.argmax(prediction))