import tensorflow as tf

model = tf.keras.models.load_model("ovarian_model.keras")
print("✅ Model loaded successfully!")