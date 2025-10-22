import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, GlobalAveragePooling2D, MultiHeadAttention,
    LayerNormalization, Dropout, Add, Flatten, Concatenate, Reshape
)
from tensorflow.keras.models import Model
from tensorflow.keras.applications import ResNet50

def build_cnn_hybrid_transformer(
    image_shape,
    num_metadata_features,
    num_classes,
    transformer_layers=2,
    num_heads=4,
    project_dim=128,
    dropout_rate=0.2,
    return_feature_map=False # New argument for XAI
):
    """
    Builds a CNN-Hybrid Transformer model for multi-modal classification.

    Args:
        image_shape (tuple): Shape of the input images (height, width, channels).
        num_metadata_features (int): Number of metadata features.
        num_classes (int): Number of output classes.
        transformer_layers (int): Number of transformer encoder layers.
        num_heads (int): Number of attention heads in the transformer.
        project_dim (int): Dimensionality of the transformer projection.
        dropout_rate (float): Dropout rate.

    Returns:
        tf.keras.Model: The compiled CNN-Hybrid Transformer model.
    """
    # --- Image Branch (CNN) ---
    image_input = Input(shape=image_shape, name="image_input")
    base_cnn = ResNet50(
        include_top=False,
        weights="imagenet",
        input_tensor=image_input,
        pooling=None
    )
    base_cnn.trainable = False  # Start with frozen weights
    
    
    # Get the feature map from a convolutional layer
    # The last layer of EfficientNetB0 before pooling is 'top_activation'
    feature_map = base_cnn.get_layer('conv5_block3_out').output
    
    # --- Metadata Branch (MLP) ---
    metadata_input = Input(shape=(num_metadata_features,), name="metadata_input")
    metadata_embedding = Dense(project_dim, activation='relu', name='metadata_embedding')(metadata_input)

    # --- Transformer Fusion ---
    # Reshape CNN feature map into a sequence of tokens
    _, h, w, c = feature_map.shape
    image_tokens = Reshape((h * w, c))(feature_map)
    
    # Project image tokens to the same dimension as the metadata embedding
    image_tokens_projected = Dense(project_dim, name='image_token_projection')(image_tokens)
    
    # Prepend metadata token to the sequence of image tokens
    # The metadata token will act as the [CLS] token
    metadata_token = Reshape((1, project_dim))(metadata_embedding)
    sequence = Concatenate(axis=1)([metadata_token, image_tokens_projected])

    # Transformer Encoder Layers
    for i in range(transformer_layers):
        # Layer Normalization 1
        x1 = LayerNormalization(epsilon=1e-6)(sequence)
        
        # Multi-Head Attention
        attention_output = MultiHeadAttention(
            num_heads=num_heads, key_dim=project_dim, dropout=dropout_rate
        )(x1, x1)
        
        # Skip Connection 1
        x2 = Add()([attention_output, sequence])
        
        # Layer Normalization 2
        x3 = LayerNormalization(epsilon=1e-6)(x2)
        
        # Feed-Forward Network
        ffn = Dense(project_dim * 4, activation='relu')(x3)
        ffn = Dropout(dropout_rate)(ffn)
        ffn = Dense(project_dim)(ffn)
        
        # Skip Connection 2
        sequence = Add()([ffn, x2])

    # --- Classification Head ---
    # Use the output corresponding to the metadata token for classification
    cls_token_output = sequence[:, 0, :]
    
    x = Dropout(dropout_rate)(cls_token_output)
    x = Dense(project_dim, activation='relu')(x)
    x = Dropout(dropout_rate)(x)
    output = Dense(num_classes, activation='softmax', name='class_output')(x)

    # --- Build the Model ---
    if return_feature_map:
        model = Model(inputs=[image_input, metadata_input], outputs=[output, feature_map])
    else:
        model = Model(inputs=[image_input, metadata_input], outputs=output)

    return model

if __name__ == '__main__':
    # Example usage:
    img_shape = (224, 224, 3)
    n_metadata = 18  # From our apply_smote.py script
    n_classes = 7    # Number of lesion types

    hybrid_model = build_cnn_hybrid_transformer(
        image_shape=img_shape,
        num_metadata_features=n_metadata,
        num_classes=n_classes
    )
    
    hybrid_model.summary()