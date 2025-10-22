import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.utils import Sequence
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input

import os
import pickle
from sklearn.utils import shuffle
import cv2


class MultiModalDataGenerator(Sequence):
    """
    Custom data generator for multi-modal skin lesion classification.
    Handles both image data and metadata features simultaneously.
    """
    
    def __init__(self, dataframe, metadata_columns, batch_size=32, image_size=(224, 224),
                 shuffle=True, augment=False, preprocessing_objects=None):
        """
        Initialize the data generator.
        
        Args:
            dataframe: DataFrame containing image paths, metadata, and labels
            metadata_columns: List of columns to use as metadata features
            batch_size: Size of each batch
            image_size: Target size for images (height, width)
            shuffle: Whether to shuffle data after each epoch
            augment: Whether to apply data augmentation
            preprocessing_objects: Dictionary containing preprocessing objects
        """
        super().__init__()
        self.dataframe = dataframe.copy()
        self.metadata_columns = metadata_columns
        self.batch_size = batch_size
        self.image_size = image_size
        self.shuffle = shuffle
        self.augment = augment
        self.preprocessing_objects = preprocessing_objects
        
        # Extract necessary information
        self.image_paths = self.dataframe['path'].values
        self.labels = self.dataframe['dx_encoded'].values
        self.metadata = self.dataframe[metadata_columns].values.astype(np.float32)
        
        # Class information
        self.num_classes = len(np.unique(self.labels))
        self.indices = np.arange(len(self.dataframe))
        
        if self.shuffle:
            self.on_epoch_end()
    
    def __len__(self):
        """Return number of batches per epoch."""
        return int(np.ceil(len(self.dataframe) / self.batch_size))
    
    def __getitem__(self, index):
        """Generate one batch of data."""
        # Generate batch indices
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        
        # Generate data
        X_images, X_metadata, y = self._generate_batch(batch_indices)
        
        return {'image_input': X_images, 'metadata_input': X_metadata}, y
    
    def on_epoch_end(self):
        """Update indices after each epoch."""
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def _generate_batch(self, batch_indices):
        """Generate batch data."""
        batch_size = len(batch_indices)
        
        # Initialize arrays
        X_images = np.zeros((batch_size, *self.image_size, 3), dtype=np.float32)
        X_metadata = np.zeros((batch_size, len(self.metadata_columns)), dtype=np.float32)
        y = np.zeros(batch_size, dtype=np.int32)
        
        # Generate data for each sample
        for i, idx in enumerate(batch_indices):
            # Load and preprocess image
            X_images[i] = self._load_and_preprocess_image(self.image_paths[idx])
            
            # Get metadata
            X_metadata[i] = self.metadata[idx]
            
            # Get label
            y[i] = self.labels[idx]
        
        return X_images, X_metadata, y
    
    def _load_and_preprocess_image(self, image_path):
        """Load and preprocess a single image."""
        try:
            # Load image
            if not os.path.exists(image_path):
                print(f"Warning: Image not found: {image_path}")
                # Return a black image as fallback
                return np.zeros((*self.image_size, 3), dtype=np.float32)
            
            # Load using PIL through Keras
            img = load_img(image_path, target_size=self.image_size)
            img_array = img_to_array(img)
            
            # Apply augmentation if enabled
            if self.augment:
                img_array = self._apply_augmentation(img_array)
            
            # Preprocess input for EfficientNet
            img_array = preprocess_input(img_array)
            
            return img_array.astype(np.float32)
            
        except Exception as e:
            print(f"Error loading image {image_path}: {str(e)}")
            # Return a black image as fallback
            return np.zeros((*self.image_size, 3), dtype=np.float32)
    
    def _apply_augmentation(self, img_array):
        """Apply data augmentation to image."""
        # Convert to uint8 for OpenCV operations
        img = (img_array).astype(np.uint8)
        
        # Random horizontal flip
        if np.random.random() > 0.5:
            img = cv2.flip(img, 1)
        
        # Random rotation (-15 to 15 degrees)
        if np.random.random() > 0.5:
            angle = np.random.uniform(-15, 15)
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # Random brightness adjustment
        if np.random.random() > 0.5:
            brightness = np.random.uniform(0.8, 1.2)
            img = np.clip(img * brightness, 0, 255)
        
        # Random contrast adjustment
        if np.random.random() > 0.5:
            contrast = np.random.uniform(0.8, 1.2)
            img = np.clip((img - 128) * contrast + 128, 0, 255)
        
        # Random zoom (crop and resize)
        if np.random.random() > 0.7:
            zoom_factor = np.random.uniform(0.9, 1.1)
            h, w = img.shape[:2]
            new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
            
            if zoom_factor > 1.0:  # Zoom in
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                img = cv2.resize(img, (new_w, new_h))
                img = img[start_h:start_h+h, start_w:start_w+w]
            else:  # Zoom out
                img = cv2.resize(img, (new_w, new_h))
                img = cv2.resize(img, (w, h))
        
        return img.astype(np.float32)
    
    def get_class_weights(self):
        """Calculate class weights for handling class imbalance."""
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(self.labels)
        class_weights = compute_class_weight('balanced', classes=classes, y=self.labels)
        return dict(zip(classes, class_weights))


class BaselineCNNDataGenerator(Sequence):
    """
    Data generator for baseline CNN model (image-only).
    """
    
    def __init__(self, dataframe, batch_size=32, image_size=(224, 224),
                 shuffle=True, augment=False):
        """
        Initialize the baseline data generator.
        
        Args:
            dataframe: DataFrame containing image paths and labels
            batch_size: Size of each batch
            image_size: Target size for images (height, width)
            shuffle: Whether to shuffle data after each epoch
            augment: Whether to apply data augmentation
        """
        super().__init__()
        self.dataframe = dataframe.copy()
        self.batch_size = batch_size
        self.image_size = image_size
        self.shuffle = shuffle
        self.augment = augment
        
        # Extract necessary information
        self.image_paths = self.dataframe['path'].values
        self.labels = self.dataframe['dx_encoded'].values
        
        # Class information
        self.num_classes = len(np.unique(self.labels))
        self.indices = np.arange(len(self.dataframe))
        
        if self.shuffle:
            self.on_epoch_end()
    
    def __len__(self):
        """Return number of batches per epoch."""
        return int(np.ceil(len(self.dataframe) / self.batch_size))
    
    def __getitem__(self, index):
        """Generate one batch of data."""
        # Generate batch indices
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        
        # Generate data
        X_images, y = self._generate_batch(batch_indices)
        
        return X_images, y
    
    def on_epoch_end(self):
        """Update indices after each epoch."""
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def _generate_batch(self, batch_indices):
        """Generate batch data."""
        batch_size = len(batch_indices)
        
        # Initialize arrays
        X_images = np.zeros((batch_size, *self.image_size, 3), dtype=np.float32)
        y = np.zeros(batch_size, dtype=np.int32)
        
        # Generate data for each sample
        for i, idx in enumerate(batch_indices):
            # Load and preprocess image
            X_images[i] = self._load_and_preprocess_image(self.image_paths[idx])
            
            # Get label
            y[i] = self.labels[idx]
        
        return X_images, y
    
    def _load_and_preprocess_image(self, image_path):
        """Load and preprocess a single image."""
        try:
            # Load image
            if not os.path.exists(image_path):
                print(f"Warning: Image not found: {image_path}")
                return np.zeros((*self.image_size, 3), dtype=np.float32)
            
            # Load using PIL through Keras
            img = load_img(image_path, target_size=self.image_size)
            img_array = img_to_array(img)
            
            # Apply augmentation if enabled
            if self.augment:
                img_array = self._apply_augmentation(img_array)
            
            # Preprocess input for EfficientNet
            img_array = preprocess_input(img_array)
            
            return img_array.astype(np.float32)
            
        except Exception as e:
            print(f"Error loading image {image_path}: {str(e)}")
            return np.zeros((*self.image_size, 3), dtype=np.float32)
    
    def _apply_augmentation(self, img_array):
        """Apply data augmentation to image."""
        # Convert to uint8 for OpenCV operations
        img = (img_array).astype(np.uint8)
        
        # Random horizontal flip
        if np.random.random() > 0.5:
            img = cv2.flip(img, 1)
        
        # Random rotation (-15 to 15 degrees)
        if np.random.random() > 0.5:
            angle = np.random.uniform(-15, 15)
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # Random brightness adjustment
        if np.random.random() > 0.5:
            brightness = np.random.uniform(0.8, 1.2)
            img = np.clip(img * brightness, 0, 255)
        
        return img.astype(np.float32)
    
    def get_class_weights(self):
        """Calculate class weights for handling class imbalance."""
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(self.labels)
        class_weights = compute_class_weight('balanced', classes=classes, y=self.labels)
        return dict(zip(classes, class_weights))


def create_data_generators(batch_size=32, image_size=(224, 224), augment_train=True):
    """
    Create data generators for training, validation, and testing.
    
    Args:
        batch_size: Batch size for training
        image_size: Target image size
        augment_train: Whether to augment training data
        
    Returns:
        Dictionary containing generators and preprocessing objects
    """
    # Get base directory and project root
    base_dir = os.path.dirname(os.path.realpath(__file__))
    project_root = os.path.join(base_dir, '..', '..')
    processed_data_dir = os.path.join(project_root, 'data', 'processed')
    
    # Load preprocessing objects
    with open(os.path.join(processed_data_dir, 'preprocessing_objects.pkl'), 'rb') as f:
        preprocessing_objects = pickle.load(f)
    
    # Load datasets
    train_df = pd.read_csv(os.path.join(processed_data_dir, 'train_data.csv'))
    val_df = pd.read_csv(os.path.join(processed_data_dir, 'val_data.csv'))
    test_df = pd.read_csv(os.path.join(processed_data_dir, 'test_data.csv'))
    
    metadata_columns = preprocessing_objects['metadata_columns']
    
    print(f"Creating data generators...")
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {image_size}")
    print(f"Metadata features: {len(metadata_columns)}")
    
    # Create multi-modal generators
    train_generator = MultiModalDataGenerator(
        train_df, 
        metadata_columns, 
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True,
        augment=augment_train,
        preprocessing_objects=preprocessing_objects
    )
    
    val_generator = MultiModalDataGenerator(
        val_df,
        metadata_columns,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
        preprocessing_objects=preprocessing_objects
    )
    
    test_generator = MultiModalDataGenerator(
        test_df,
        metadata_columns,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
        preprocessing_objects=preprocessing_objects
    )
    
    # Create baseline CNN generators (image-only)
    train_generator_baseline = BaselineCNNDataGenerator(
        train_df,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True,
        augment=augment_train
    )
    
    val_generator_baseline = BaselineCNNDataGenerator(
        val_df,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False
    )
    
    test_generator_baseline = BaselineCNNDataGenerator(
        test_df,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False
    )
    
    # Calculate class weights
    class_weights = train_generator.get_class_weights()
    print(f"\\nClass weights: {class_weights}")
    
    return {
        'multimodal': {
            'train': train_generator,
            'validation': val_generator,
            'test': test_generator
        },
        'baseline': {
            'train': train_generator_baseline,
            'validation': val_generator_baseline,
            'test': test_generator_baseline
        },
        'class_weights': class_weights,
        'preprocessing_objects': preprocessing_objects,
        'metadata_columns': metadata_columns
    }


if __name__ == "__main__":
    # Test the data generators
    print("Testing data generators...")
    
    generators = create_data_generators(batch_size=8, augment_train=True)
    
    # Test multi-modal generator
    print("\\n" + "="*50)
    print("Testing Multi-Modal Generator")
    print("="*50)
    
    train_gen = generators['multimodal']['train']
    
    # Get a batch
    batch = train_gen[0]
    images, metadata = batch[0]
    labels = batch[1]
    
    print(f"Images shape: {images.shape}")
    print(f"Metadata shape: {metadata.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Image value range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"Sample labels: {labels[:5]}")
    
    # Test baseline generator
    print("\\n" + "="*50)
    print("Testing Baseline CNN Generator")
    print("="*50)
    
    train_gen_baseline = generators['baseline']['train']
    
    # Get a batch
    batch_baseline = train_gen_baseline[0]
    images_baseline = batch_baseline[0]
    labels_baseline = batch_baseline[1]
    
    print(f"Images shape: {images_baseline.shape}")
    print(f"Labels shape: {labels_baseline.shape}")
    print(f"Image value range: [{images_baseline.min():.3f}, {images_baseline.max():.3f}]")
    print(f"Sample labels: {labels_baseline[:5]}")
    
    print("\\nData generators created successfully!")