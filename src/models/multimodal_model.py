import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pickle
import os

tfd = tfp.distributions


class MultiModalBayesianModel:
    """
    Multi-modal model combining image and metadata features with uncertainty quantification.
    
    Architecture:
    1. CNN branch: Processes skin lesion images
    2. MLP branch: Processes patient metadata (age, sex, localization)
    3. Fusion layer: Combines features from both branches
    4. Bayesian classification head: Provides uncertainty estimates
    """
    
    def __init__(self, image_shape=(224, 224, 3), num_metadata_features=24, num_classes=7,
                 dropout_rate=0.3, kl_divergence_weight=1e-5):
        self.image_shape = image_shape
        self.num_metadata_features = num_metadata_features
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.kl_divergence_weight = kl_divergence_weight
        self.model = None
        
    def _create_cnn_branch(self, input_tensor):
        """
        Create CNN branch for image processing.
        Uses a custom CNN architecture optimized for skin lesion classification.
        """
        x = input_tensor
        
        # First convolutional block
        x = layers.Conv2D(32, (3, 3), activation='relu', name='conv1_1')(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', name='conv1_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool1')(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        # Second convolutional block
        x = layers.Conv2D(64, (3, 3), activation='relu', name='conv2_1')(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', name='conv2_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool2')(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        # Third convolutional block
        x = layers.Conv2D(128, (3, 3), activation='relu', name='conv3_1')(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', name='conv3_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool3')(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        # Fourth convolutional block
        x = layers.Conv2D(256, (3, 3), activation='relu', name='conv4_1')(x)
        x = layers.Conv2D(256, (3, 3), activation='relu', name='conv4_2')(x)
        x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
        
        # CNN feature extraction layers
        x = layers.Dense(512, activation='relu', name='cnn_dense_1')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        cnn_features = layers.Dense(256, activation='relu', name='cnn_features')(x)
        
        return cnn_features
    
    def _create_mlp_branch(self, input_tensor):
        """
        Create MLP branch for metadata processing.
        """
        x = input_tensor
        
        # MLP layers for metadata
        x = layers.Dense(128, activation='relu', name='mlp_dense_1')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        x = layers.Dense(64, activation='relu', name='mlp_dense_2')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        mlp_features = layers.Dense(32, activation='relu', name='mlp_features')(x)
        
        return mlp_features
    
    def _create_fusion_layer(self, cnn_features, mlp_features):
        """
        Fuse CNN and MLP features using concatenation and attention-like weighting.
        """
        # Simple concatenation
        fused = layers.Concatenate(name='feature_fusion')([cnn_features, mlp_features])
        
        # Additional fusion processing
        x = layers.Dense(256, activation='relu', name='fusion_dense_1')(fused)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        fusion_features = layers.Dense(128, activation='relu', name='fusion_features')(x)
        
        return fusion_features
    
    def _create_uncertainty_head(self, input_tensor):
        """
        Create classification head with Monte Carlo Dropout for uncertainty quantification.
        This is simpler and more reliable than variational layers.
        """
        # Dense layers with dropout for uncertainty
        x = layers.Dense(128, activation='relu', name='uncertainty_dense_1')(input_tensor)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate, name='uncertainty_dropout_1')(x)
        
        x = layers.Dense(64, activation='relu', name='uncertainty_dense_2')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate, name='uncertainty_dropout_2')(x)
        
        # Final classification layer
        output = layers.Dense(self.num_classes, activation='softmax', name='classification_output')(x)
        
        return output
    
    def build_model(self):
        """
        Build the complete multi-modal model.
        """
        # Input layers
        image_input = layers.Input(shape=self.image_shape, name='image_input')
        metadata_input = layers.Input(shape=(self.num_metadata_features,), name='metadata_input')
        
        # Create branches
        cnn_features = self._create_cnn_branch(image_input)
        mlp_features = self._create_mlp_branch(metadata_input)
        
        # Fuse features
        fused_features = self._create_fusion_layer(cnn_features, mlp_features)
        
        # Classification head with uncertainty quantification
        output = self._create_uncertainty_head(fused_features)
        
        # Create model
        self.model = keras.Model(
            inputs=[image_input, metadata_input],
            outputs=output,
            name='MultiModalBayesianClassifier'
        )
        
        return self.model
    
    def compile_model(self, learning_rate=1e-4):
        """
        Compile the model with appropriate loss and metrics.
        """
        if self.model is None:
            raise ValueError("Model must be built before compilation. Call build_model() first.")
        
        # Compile with Adam optimizer and standard categorical crossentropy
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def get_model_summary(self):
        """Get model architecture summary."""
        if self.model is None:
            raise ValueError("Model must be built before getting summary.")
        return self.model.summary()
    
    def predict_with_uncertainty(self, images, metadata, num_samples=100):
        """
        Make predictions with uncertainty estimates using Monte Carlo Dropout.
        
        Args:
            images: Batch of images
            metadata: Batch of metadata features
            num_samples: Number of Monte Carlo samples for uncertainty estimation
            
        Returns:
            mean_predictions: Mean predictions across samples
            uncertainty: Uncertainty estimates (standard deviation)
            all_predictions: All predictions for further analysis
        """
        if self.model is None:
            raise ValueError("Model must be built and trained before prediction.")
        
        # Collect predictions from multiple forward passes with dropout enabled
        predictions = []
        for _ in range(num_samples):
            pred = self.model([images, metadata], training=True)  # training=True enables dropout
            predictions.append(pred.numpy())
        
        predictions = np.array(predictions)
        
        # Calculate mean predictions and uncertainty
        mean_predictions = np.mean(predictions, axis=0)
        
        # Calculate uncertainty as standard deviation across predictions
        uncertainty = np.std(predictions, axis=0)
        
        # Also calculate predictive entropy as another uncertainty measure
        predictive_entropy = -np.sum(mean_predictions * np.log(mean_predictions + 1e-8), axis=-1)
        
        return mean_predictions, uncertainty, predictive_entropy, predictions
    
    def save_model(self, filepath):
        """Save the trained model."""
        if self.model is None:
            raise ValueError("Model must be built before saving.")
        self.model.save(filepath)
    
    def load_model(self, filepath):
        """Load a trained model."""
        self.model = keras.models.load_model(filepath)
        return self.model


def create_baseline_cnn_model(image_shape=(224, 224, 3), num_classes=7, dropout_rate=0.3):
    """
    Create a baseline CNN-only model for comparison.
    This will help quantify the improvement from adding metadata.
    """
    # Input layer
    image_input = layers.Input(shape=image_shape, name='image_input')
    
    x = image_input
    
    # First convolutional block
    x = layers.Conv2D(32, (3, 3), activation='relu')(x)
    x = layers.Conv2D(32, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Second convolutional block
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Third convolutional block
    x = layers.Conv2D(128, (3, 3), activation='relu')(x)
    x = layers.Conv2D(128, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Fourth convolutional block
    x = layers.Conv2D(256, (3, 3), activation='relu')(x)
    x = layers.Conv2D(256, (3, 3), activation='relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Classification head
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Output layer
    output = layers.Dense(num_classes, activation='softmax', name='classification')(x)
    
    # Create model
    model = keras.Model(inputs=image_input, outputs=output, name='BaselineCNN')
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


if __name__ == "__main__":
    # Example usage
    print("Creating Multi-Modal Bayesian Model...")
    
    # Load preprocessing info
    base_dir = os.path.dirname(os.path.realpath(__file__))
    project_root = os.path.join(base_dir, '..', '..')
    processed_data_dir = os.path.join(project_root, 'data', 'processed')
    with open(os.path.join(processed_data_dir, 'preprocessing_objects.pkl'), 'rb') as f:
        preprocessing_objects = pickle.load(f)
    
    num_classes = preprocessing_objects['num_classes']
    num_metadata_features = len(preprocessing_objects['metadata_columns'])
    
    print(f"Number of classes: {num_classes}")
    print(f"Number of metadata features: {num_metadata_features}")
    
    # Create and build model
    multimodal_model = MultiModalBayesianModel(
        num_metadata_features=num_metadata_features,
        num_classes=num_classes
    )
    
    model = multimodal_model.build_model()
    multimodal_model.compile_model()
    
    print("\\nMulti-Modal Model Architecture:")
    multimodal_model.get_model_summary()
    
    print("\\n" + "="*50)
    print("Creating Baseline CNN Model...")
    baseline_model = create_baseline_cnn_model(num_classes=num_classes)
    
    print("\\nBaseline CNN Model Architecture:")
    baseline_model.summary()
    
    print("\\nModels created successfully!")