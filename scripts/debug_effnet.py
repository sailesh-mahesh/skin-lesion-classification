
import tensorflow as tf

print(f"TensorFlow version: {tf.__version__}")

print("Attempting to load EfficientNetB0 with 3-channel input...")
try:
    tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(224, 224, 3)
    )
    print("\nSUCCESS: Successfully loaded EfficientNetB0 with 3-channel input.")
except ValueError as e:
    print(f"\nFAILURE: Failed to load EfficientNetB0.")
    print(f"Error: {e}")

