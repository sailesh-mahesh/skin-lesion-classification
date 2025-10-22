import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model

from src.models.hybrid_model import build_cnn_hybrid_transformer
from src.data.data_generators import MultiModalDataGenerator

# --- Configuration ---
IMG_SIZE = 224
BATCH_SIZE = 1 # Process one image at a time for XAI

# --- Paths ---
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
processed_data_dir = os.path.join(base_dir, 'data', 'processed')
results_dir = os.path.join(base_dir, 'results', 'transformer_training')
os.makedirs(results_dir, exist_ok=True)

xai_output_dir = os.path.join(results_dir, 'xai_grad_cam')
os.makedirs(xai_output_dir, exist_ok=True)

attention_output_dir = os.path.join(results_dir, 'xai_attention_maps')
os.makedirs(attention_output_dir, exist_ok=True)

# --- Load Data and Preprocessing Objects ---
print("Loading test data and preprocessing objects...")
test_df = pd.read_csv(os.path.join(processed_data_dir, 'test_data.csv'))

with open(os.path.join(processed_data_dir, 'preprocessing_objects.pkl'), 'rb') as f:
    preprocessing_objects = pickle.load(f)

metadata_columns = [
    'age_normalized',
    'sex_female', 'sex_male', 'sex_unknown',
    'localization_abdomen', 'localization_acral', 'localization_back',
    'localization_chest', 'localization_ear', 'localization_face',
    'localization_foot', 'localization_genital', 'localization_hand',
    'localization_lower extremity', 'localization_neck', 'localization_scalp',
    'localization_trunk', 'localization_unknown', 'localization_upper extremity'
]

label_encoder = preprocessing_objects['label_encoder']
NUM_CLASSES = len(label_encoder.classes_)
class_names = label_encoder.classes_

# --- Load the Trained Model ---
print("Loading the best trained model...")

# Rebuild the model architecture with return_feature_map=True for Grad-CAM
model_for_grad_cam = build_cnn_hybrid_transformer(
    image_shape=(IMG_SIZE, IMG_SIZE, 3),
    num_metadata_features=len(metadata_columns),
    num_classes=NUM_CLASSES,
    return_feature_map=True
)

# Build a temporary model with the original output structure to load weights
original_output_model = build_cnn_hybrid_transformer(
    image_shape=(IMG_SIZE, IMG_SIZE, 3),
    num_metadata_features=len(metadata_columns),
    num_classes=NUM_CLASSES,
    return_feature_map=False # Original output structure
)
original_output_model.load_weights(os.path.join(results_dir, 'best_transformer_model.keras'))

# Transfer weights to the model_for_grad_cam
for layer_orig, layer_grad_cam in zip(original_output_model.layers, model_for_grad_cam.layers):
    if layer_orig.get_weights():
        layer_grad_cam.set_weights(layer_orig.get_weights())

print("Model loaded and weights transferred for Grad-CAM analysis.")

# --- Grad-CAM Implementation ---

def make_gradcam_heatmap(img_array, metadata_array, model, last_conv_layer_name, pred_index=None):
    # Create a model that maps the input image to the activations of the last conv layer
    # and the final class predictions
    grad_model = Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output[0]] # model.output[0] is the prediction
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model([img_array, metadata_array])
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    # This is the gradient of the output neuron (top predicted or chosen) with respect to the output feature map of the last conv layer
    grads = tape.gradient(class_channel, last_conv_layer_output)

    # This is a vector where each entry is the mean intensity of the gradient over a feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # We multiply each channel in the feature map array by "how important" this channel is with regard to the top predicted class
    # then sum all the channels to obtain the heatmap class activation
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # For visualization purpose, we will normalize the heatmap between 0 & 1
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def save_and_display_gradcam(img_path, heatmap, cam_path="cam.jpg", alpha=0.4):
    # Load the original image
    img = image.load_img(img_path)
    img = image.img_to_array(img)

    # Rescale heatmap to a range 0-255
    heatmap = np.uint8(255 * heatmap)

    # Use jet colormap to colorize heatmap
    jet = plt.cm.jet(np.arange(256))

    # Use RGB (not RGBA) for the heatmap
    jet_colors = jet[:, :3]
    jet_heatmap = jet_colors[heatmap]

    # Create an image with RGB colorized heatmap
    jet_heatmap = image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = image.img_to_array(jet_heatmap)

    # Superimpose the heatmap on original image
    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = image.array_to_img(superimposed_img)

    # Save the superimposed image
    superimposed_img.save(cam_path)

# --- Generate Grad-CAM for a few test samples ---
print("Generating Grad-CAM heatmaps for sample test images...")

# Get the name of the last convolutional layer in ResNet50
last_conv_layer_name = "conv5_block3_out"

import argparse

# --- Argument Parser ---
parser = argparse.ArgumentParser(description="Generate Grad-CAM and Attention Map visualizations for the skin lesion classification model.")
parser.add_argument('--indices', type=int, nargs='+', help='A list of specific sample indices from the test set to process.')
args = parser.parse_args()

# --- Select samples ---
if args.indices:
    sample_indices = args.indices
    print(f"Processing user-provided sample indices: {sample_indices}")
else:
    sample_indices = [0, 10, 20, 30, 40] # Default example indices
    print(f"No indices provided. Processing default sample indices: {sample_indices}")

for i, idx in enumerate(sample_indices):
    sample = test_df.iloc[idx]
    img_path = sample['path']
    true_label = class_names[sample['dx_encoded']]

    # Preprocess image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.resnet.preprocess_input(img_array)

    # Preprocess metadata
    metadata_array = sample[metadata_columns].values.astype(np.float32)
    metadata_array = np.expand_dims(metadata_array, axis=0)

    # Get model prediction and heatmap
    preds = model_for_grad_cam.predict([img_array, metadata_array])
    predicted_class_index = np.argmax(preds[0][0]) # preds[0] is the prediction output
    predicted_label = class_names[predicted_class_index]

    heatmap = make_gradcam_heatmap(
        img_array,
        metadata_array,
        model_for_grad_cam,
        last_conv_layer_name,
        pred_index=predicted_class_index
    )

    # Save Grad-CAM image
    cam_path = os.path.join(xai_output_dir, f'grad_cam_sample_{idx}_pred_{predicted_label}_true_{true_label}.png')
    save_and_display_gradcam(img_path, heatmap, cam_path)

    print(f"Processed sample {idx}: True: {true_label}, Predicted: {predicted_label}. Grad-CAM saved to {cam_path}")

print("\nGrad-CAM analysis complete.")

# --- Attention Map Visualization ---
print("\nGenerating Attention Maps for sample test images...")

def visualize_attention_maps(model, img_array, metadata_array, sample_idx, true_label, predicted_label, output_dir, class_names, metadata_columns):
    # Find all MultiHeadAttention layers in the model
    attention_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.MultiHeadAttention)]

    if not attention_layers:
        print("No MultiHeadAttention layers found in the model.")
        return

    # Create a model that outputs the attention scores from the first attention layer
    # This requires modifying the MultiHeadAttention layer to return scores, or building a custom layer.
    # For simplicity, we'll assume the MultiHeadAttention layer can be re-instantiated to return scores.
    # However, Keras's MHA layer doesn't directly output attention scores without modification.
    # A common workaround is to build a new model that outputs the attention layer's internal state or to use a custom MHA layer.

    # Let's try to extract the attention scores by creating a functional model that outputs them.
    # This is a bit tricky as the MHA layer is inside a loop in build_cnn_hybrid_transformer.
    # We need to rebuild the model to expose the attention scores.

    # Rebuild the model to get attention scores
    # This requires modifying build_cnn_hybrid_transformer to return attention scores
    # For now, let's assume we can get the attention scores from the original_output_model
    # by creating a new model that outputs the attention layer's internal state.

    # Find the first MultiHeadAttention layer in the original_output_model
    mha_layer = None
    for layer in original_output_model.layers:
        if isinstance(layer, tf.keras.layers.MultiHeadAttention):
            mha_layer = layer
            break

    if mha_layer is None:
        print("Could not find a MultiHeadAttention layer to visualize.")
        return

    # Create a model that outputs the attention scores
    # This is a simplified approach. A more robust solution would involve modifying
    # the build_cnn_hybrid_transformer to return attention scores directly.
    # This approach might not work if the MHA layer is not directly accessible or its internal state is not exposed.
    # We need to get the attention scores from the MHA layer.

    # The MultiHeadAttention layer in Keras does not directly output attention scores without setting return_attention_scores=True
    # and modifying the model's output. This is a limitation for direct extraction from a loaded model.
    # To properly get attention scores, we would need to:
    # 1. Modify build_cnn_hybrid_transformer to return attention scores from its MHA layers.
    # 2. Re-train the model (or load weights into a model built with this modification).
    # 3. Or, create a custom MultiHeadAttention layer that always returns scores.

    print("\nSkipping Attention Map Visualization for now due to complexity of extracting attention scores from loaded Keras MultiHeadAttention layer without model re-training or custom layer implementation.")
    print("To implement this, we would need to modify `src/models/hybrid_model.py` to ensure `MultiHeadAttention` layers are built with `return_attention_scores=True` and their outputs are exposed.")
    print("This would require rebuilding and potentially re-training the model, or creating a custom MultiHeadAttention layer.")
    return

# --- Generate Attention Maps for a few test samples ---
for i, idx in enumerate(sample_indices):
    sample = test_df.iloc[idx]
    img_path = sample['path']
    true_label = class_names[sample['dx_encoded']]

    # Preprocess image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.resnet.preprocess_input(img_array)

    # Preprocess metadata
    metadata_array = sample[metadata_columns].values.astype(np.float32)
    metadata_array = np.expand_dims(metadata_array, axis=0)

    # Call the visualization function
    visualize_attention_maps(original_output_model, img_array, metadata_array, idx, true_label, predicted_label, attention_output_dir, class_names, metadata_columns)

print("\nAttention Map analysis complete (skipped for now). Check the 'xai_attention_maps' folder for future implementations.")