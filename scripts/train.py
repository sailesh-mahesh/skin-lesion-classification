import pandas as pd
import numpy as np
import os
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow_probability import distributions as tfd
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pickle
from tensorflow.keras import backend as K
from src.models.hybrid_model import HybridModel

@tf.keras.utils.register_keras_serializable()
class MultiHeadAttentionWrapper(tf.keras.layers.Layer):
    def __init__(self, num_heads, key_dim):
        super(MultiHeadAttentionWrapper, self).__init__()
        self.multi_head_attention = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)

    def call(self, inputs):
        print("Shape before MultiHeadAttention:", inputs.shape)
        return self.multi_head_attention(query=inputs, value=inputs, key=inputs)




# --- Constants and Parameters ---
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

# Define the base directory
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# --- Data Loading and Preparation ---

# Load the datasets
train_df = pd.read_csv(os.path.join(base_dir, 'data', 'processed', 'train_data.csv'))
val_df = pd.read_csv(os.path.join(base_dir, 'data', 'processed', 'val_data.csv'))
test_df = pd.read_csv(os.path.join(base_dir, 'data', 'processed', 'test_data.csv'))

NUM_CLASSES = train_df['dx_encoded'].nunique()

# --- tf.data Pipeline ---
def parse_function(image_path, label):
    # Load and preprocess the image
    image_string = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image_string, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.rot90(image, k=tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32))
    image = tf.keras.applications.resnet.preprocess_input(image)
    return image, label

def create_dataset(df):
    # Create a dataset from the dataframe
    dataset = tf.data.Dataset.from_tensor_slices(( 
        df['path'].values,
        df['dx_encoded'].values
    ))
    dataset = dataset.map(parse_function, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    return dataset

train_dataset = create_dataset(train_df)
val_dataset = create_dataset(val_df)
test_dataset = create_dataset(test_df)

# --- Class Weights ---
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(train_df['dx_encoded']),
    y=train_df['dx_encoded']
)
class_weight_dict = dict(enumerate(class_weights))

# --- Model Building ---
def build_model(num_classes):
    # Image Branch
    cnn_backbone = tf.keras.applications.ResNet50(
        include_top=False,
        weights='imagenet'
    )
    cnn_backbone.trainable = True
    for layer in cnn_backbone.layers[:-20]:
        layer.trainable = False

    # Transformer Encoder
    transformer_encoder = tf.keras.Sequential([
        MultiHeadAttentionWrapper(num_heads=2, key_dim=2),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Flatten(),
    ])

    # MLP Head
    mlp_head = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model = HybridModel(
        num_classes=num_classes,
        cnn_backbone=cnn_backbone,
        transformer_encoder=transformer_encoder,
        mlp_head=mlp_head
    )
    
    inputs = tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    outputs = model(inputs)
    return tf.keras.Model(inputs=inputs, outputs=outputs)

# Instantiate the model
model = build_model(NUM_CLASSES)

@tf.keras.utils.register_keras_serializable()
def focal_loss_fixed(y_true, y_pred, gamma=2., alpha=.25):
    y_true = tf.one_hot(tf.cast(y_true, tf.int32), NUM_CLASSES)
    pt_1 = tf.where(tf.equal(y_true, 1), y_pred, tf.ones_like(y_pred))
    pt_0 = tf.where(tf.equal(y_true, 0), y_pred, tf.zeros_like(y_pred))
    return -K.sum(alpha * K.pow(1. - pt_1, gamma) * K.log(pt_1)) - K.sum((1-alpha) * K.pow( pt_0, gamma) * K.log(1. - pt_0))

# Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=focal_loss_fixed,
    metrics=['sparse_categorical_accuracy']
)



# --- Training ---

# Callbacks
checkpoint_path = os.path.join(base_dir, 'results', 'best_model.keras')
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    save_best_only=True,
    monitor='val_sparse_categorical_accuracy',
    mode='max'
)
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_sparse_categorical_accuracy',
    patience=5, # Increased patience
    mode='max'
)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=2,
    min_lr=0.00001
)

print("\nStarting model training...")
history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=val_dataset,
    callbacks=[checkpoint, early_stopping, reduce_lr],
    verbose=1
)

print("\nModel training finished.")

# --- Evaluation ---
print("\nEvaluating the best model on the test set...")

# Load the best model
best_model = tf.keras.models.load_model(checkpoint_path, custom_objects={'focal_loss_fixed': focal_loss_fixed, 'HybridModel': HybridModel, 'MultiHeadAttentionWrapper': MultiHeadAttentionWrapper})

# --- Detailed Evaluation ---
print("\nPerforming detailed evaluation on the test set...")

# Get predictions
y_pred_proba = best_model.predict(test_dataset)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = test_df['dx_encoded'].values

with open(os.path.join(base_dir, 'data', 'processed', 'preprocessing_objects.pkl'), 'rb') as f:
    preprocessing_objects = pickle.load(f)
label_encoder = preprocessing_objects['label_encoder']


# Classification Report (Precision, Recall, F1-Score)
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))

# Confusion Matrix
print("\nConfusion Matrix:")
conf_matrix = confusion_matrix(y_true, y_pred)
print(conf_matrix)

# AUC Score
try:
    auc_score = roc_auc_score(y_true, y_pred_proba, multi_class='ovr')
    print(f"\nAUC Score: {auc_score:.4f}")
except ValueError as e:
    print(f"\nCould not calculate AUC score: {e}")

# Final Loss and Accuracy
loss, accuracy = best_model.evaluate(test_dataset, verbose=0)
print(f"\nTest Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")
