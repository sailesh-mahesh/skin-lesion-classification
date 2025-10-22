import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pickle
import json

# Import our custom modules
from ..models.multimodal_model import MultiModalBayesianModel, create_baseline_cnn_model
from ..data.data_generators import create_data_generators


class ModelTrainer:
    """
    Comprehensive trainer for both multi-modal and baseline models.
    Includes uncertainty-aware training and detailed logging.
    """
    
    def __init__(self, config=None):
        """
        Initialize the trainer with configuration.
        
        Args:
            config: Dictionary containing training configuration
        """
        self.config = config or self._get_default_config()
        self.results = {}
        
        # Create results directory
        self.results_dir = os.path.join(os.getcwd(), 'results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Setup logging
        self.setup_logging()
        
    def _get_default_config(self):
        """Get default training configuration."""
        return {
            'batch_size': 16,
            'image_size': (224, 224),
            'epochs': 50,
            'learning_rate': 1e-4,
            'early_stopping_patience': 10,
            'reduce_lr_patience': 5,
            'min_lr': 1e-7,
            'augment_training': True,
            'use_class_weights': True,
            'save_best_models': True,
            'uncertainty_samples': 100,
            'validation_split': 0.2
        }
    
    def setup_logging(self):
        """Setup logging for training progress."""
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = os.path.join(self.results_dir, f"training_{self.timestamp}")
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Save configuration
        with open(os.path.join(self.log_dir, 'config.json'), 'w') as f:
            json.dump(self.config, f, indent=2)
        
        print(f"Results will be saved in: {self.log_dir}")
    
    def prepare_data(self):
        """Prepare data generators and preprocessing objects."""
        print("\\n" + "="*60)
        print("PREPARING DATA GENERATORS")
        print("="*60)
        
        # Create data generators
        self.generators = create_data_generators(
            batch_size=self.config['batch_size'],
            image_size=self.config['image_size'],
            augment_train=self.config['augment_training']
        )
        
        # Extract useful information
        self.class_weights = self.generators['class_weights']
        self.preprocessing_objects = self.generators['preprocessing_objects']
        self.metadata_columns = self.generators['metadata_columns']
        
        print(f"Training samples: {len(self.generators['multimodal']['train'])}")
        print(f"Validation samples: {len(self.generators['multimodal']['validation'])}")
        print(f"Test samples: {len(self.generators['multimodal']['test'])}")
        print(f"Number of classes: {self.preprocessing_objects['num_classes']}")
        print(f"Metadata features: {len(self.metadata_columns)}")
        
    def create_callbacks(self, model_name):
        """Create callbacks for training."""
        callbacks = []
        
        # Early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=self.config['early_stopping_patience'],
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Reduce learning rate
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=self.config['reduce_lr_patience'],
            min_lr=self.config['min_lr'],
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # Model checkpoint
        if self.config['save_best_models']:
            checkpoint_path = os.path.join(self.log_dir, f'{model_name}_best.keras')
            checkpoint = keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
            callbacks.append(checkpoint)
        
        # TensorBoard logging
        tensorboard_dir = os.path.join(self.log_dir, 'tensorboard', model_name)
        tensorboard = keras.callbacks.TensorBoard(
            log_dir=tensorboard_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=False
        )
        callbacks.append(tensorboard)
        
        return callbacks
    
    def train_multimodal_model(self):
        """Train the multi-modal model."""
        print("\\n" + "="*60)
        print("TRAINING MULTI-MODAL MODEL")
        print("="*60)
        
        # Create model
        multimodal_model = MultiModalBayesianModel(
            image_shape=(*self.config['image_size'], 3),
            num_metadata_features=len(self.metadata_columns),
            num_classes=self.preprocessing_objects['num_classes'],
            dropout_rate=0.3
        )
        
        model = multimodal_model.build_model()
        multimodal_model.compile_model(learning_rate=self.config['learning_rate'])
        
        print("Multi-modal model architecture:")
        model.summary()
        
        # Prepare data generators
        train_gen = self.generators['multimodal']['train']
        val_gen = self.generators['multimodal']['validation']
        
        # Create callbacks
        callbacks = self.create_callbacks('multimodal')
        
        # Train model
        print(f"\\nStarting training for {self.config['epochs']} epochs...")
        
        # Workaround for TensorFlow 2.20.0 compatibility issue
        # Convert generators to tf.data.Dataset with proper signatures
        try:
            # Create tf.data.Dataset from generator with explicit signatures
            train_dataset = tf.data.Dataset.from_generator(
                lambda: train_gen,
                output_signature=(
                    (tf.TensorSpec(shape=(None, *self.config['image_size'], 3), dtype=tf.float32),
                     tf.TensorSpec(shape=(None, len(self.metadata_columns)), dtype=tf.float32)),
                    tf.TensorSpec(shape=(None,), dtype=tf.int32)
                )
            )
            
            val_dataset = tf.data.Dataset.from_generator(
                lambda: val_gen,
                output_signature=(
                    (tf.TensorSpec(shape=(None, *self.config['image_size'], 3), dtype=tf.float32),
                     tf.TensorSpec(shape=(None, len(self.metadata_columns)), dtype=tf.float32)),
                    tf.TensorSpec(shape=(None,), dtype=tf.int32)
                )
            )
            
            history = model.fit(
                train_dataset,
                epochs=self.config['epochs'],
                validation_data=val_dataset,
                callbacks=callbacks,
                class_weight=self.class_weights if self.config['use_class_weights'] else None,
                verbose=1
            )
            
        except Exception as e:
            print(f"Dataset approach failed: {e}")
            print("Falling back to manual training loop...")
            
            # Fallback: Manual training loop
            history_dict = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
            
            for epoch in range(self.config['epochs']):
                print(f"\\nEpoch {epoch + 1}/{self.config['epochs']}")
                
                # Training phase
                epoch_loss = 0
                epoch_acc = 0
                num_batches = len(train_gen)
                
                for i in range(num_batches):
                    X_batch, y_batch = train_gen[i]
                    batch_loss, batch_acc = model.train_on_batch(X_batch, y_batch, class_weight=self.class_weights if self.config['use_class_weights'] else None)
                    epoch_loss += batch_loss
                    epoch_acc += batch_acc
                    
                    if i % 50 == 0:
                        print(f"Batch {i}/{num_batches} - Loss: {batch_loss:.4f}, Accuracy: {batch_acc:.4f}")
                
                epoch_loss /= num_batches
                epoch_acc /= num_batches
                
                # Validation phase
                val_loss = 0
                val_acc = 0
                val_batches = len(val_gen)
                
                for i in range(val_batches):
                    X_val, y_val = val_gen[i]
                    batch_val_loss, batch_val_acc = model.test_on_batch(X_val, y_val)
                    val_loss += batch_val_loss
                    val_acc += batch_val_acc
                
                val_loss /= val_batches
                val_acc /= val_batches
                
                history_dict['loss'].append(epoch_loss)
                history_dict['accuracy'].append(epoch_acc)
                history_dict['val_loss'].append(val_loss)
                history_dict['val_accuracy'].append(val_acc)
                
                print(f"Epoch {epoch + 1} - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
                
                # Early stopping check
                if epoch > self.config['early_stopping_patience']:
                    recent_val_losses = history_dict['val_loss'][-self.config['early_stopping_patience']:]
                    if val_loss >= max(recent_val_losses):
                        print(f"Early stopping at epoch {epoch + 1}")
                        break
            
            # Create a mock history object
            class MockHistory:
                def __init__(self, history_dict):
                    self.history = history_dict
            
            history = MockHistory(history_dict)
        
        # Store results
        self.results['multimodal'] = {
            'model': multimodal_model,
            'history': history.history,
            'final_val_accuracy': max(history.history['val_accuracy']),
            'final_val_loss': min(history.history['val_loss'])
        }
        
        print(f"Multi-modal training completed!")
        print(f"Best validation accuracy: {self.results['multimodal']['final_val_accuracy']:.4f}")
        
    def train_baseline_model(self):
        """Train the baseline CNN model."""
        print("\\n" + "="*60)
        print("TRAINING BASELINE CNN MODEL")
        print("="*60)
        
        # Create baseline model
        baseline_model = create_baseline_cnn_model(
            image_shape=(*self.config['image_size'], 3),
            num_classes=self.preprocessing_objects['num_classes'],
            dropout_rate=0.3
        )
        
        print("Baseline CNN model architecture:")
        baseline_model.summary()
        
        # Prepare data generators
        train_gen = self.generators['baseline']['train']
        val_gen = self.generators['baseline']['validation']
        
        # Create callbacks
        callbacks = self.create_callbacks('baseline')
        
        # Train model
        print(f"\\nStarting training for {self.config['epochs']} epochs...")
        
        # Workaround for TensorFlow 2.20.0 compatibility issue
        try:
            # Create tf.data.Dataset from generator with explicit signatures
            train_dataset = tf.data.Dataset.from_generator(
                lambda: train_gen,
                output_signature=(
                    tf.TensorSpec(shape=(None, *self.config['image_size'], 3), dtype=tf.float32),
                    tf.TensorSpec(shape=(None,), dtype=tf.int32)
                )
            )
            
            val_dataset = tf.data.Dataset.from_generator(
                lambda: val_gen,
                output_signature=(
                    tf.TensorSpec(shape=(None, *self.config['image_size'], 3), dtype=tf.float32),
                    tf.TensorSpec(shape=(None,), dtype=tf.int32)
                )
            )
            
            history = baseline_model.fit(
                train_dataset,
                epochs=self.config['epochs'],
                validation_data=val_dataset,
                callbacks=callbacks,
                class_weight=self.class_weights if self.config['use_class_weights'] else None,
                verbose=1
            )
            
        except Exception as e:
            print(f"Dataset approach failed: {e}")
            print("Falling back to manual training loop...")
            
            # Fallback: Manual training loop
            history_dict = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
            
            for epoch in range(self.config['epochs']):
                print(f"\\nEpoch {epoch + 1}/{self.config['epochs']}")
                
                # Training phase
                epoch_loss = 0
                epoch_acc = 0
                num_batches = len(train_gen)
                
                for i in range(num_batches):
                    X_batch, y_batch = train_gen[i]
                    batch_loss, batch_acc = baseline_model.train_on_batch(X_batch, y_batch, class_weight=self.class_weights if self.config['use_class_weights'] else None)
                    epoch_loss += batch_loss
                    epoch_acc += batch_acc
                    
                    if i % 50 == 0:
                        print(f"Batch {i}/{num_batches} - Loss: {batch_loss:.4f}, Accuracy: {batch_acc:.4f}")
                
                epoch_loss /= num_batches
                epoch_acc /= num_batches
                
                # Validation phase
                val_loss = 0
                val_acc = 0
                val_batches = len(val_gen)
                
                for i in range(val_batches):
                    X_val, y_val = val_gen[i]
                    batch_val_loss, batch_val_acc = baseline_model.test_on_batch(X_val, y_val)
                    val_loss += batch_val_loss
                    val_acc += batch_val_acc
                
                val_loss /= val_batches
                val_acc /= val_batches
                
                history_dict['loss'].append(epoch_loss)
                history_dict['accuracy'].append(epoch_acc)
                history_dict['val_loss'].append(val_loss)
                history_dict['val_accuracy'].append(val_acc)
                
                print(f"Epoch {epoch + 1} - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
                
                # Early stopping check
                if epoch > self.config['early_stopping_patience']:
                    recent_val_losses = history_dict['val_loss'][-self.config['early_stopping_patience']:]
                    if val_loss >= max(recent_val_losses):
                        print(f"Early stopping at epoch {epoch + 1}")
                        break
            
            # Create a mock history object
            class MockHistory:
                def __init__(self, history_dict):
                    self.history = history_dict
            
            history = MockHistory(history_dict)
        
        # Store results
        self.results['baseline'] = {
            'model': baseline_model,
            'history': history.history,
            'final_val_accuracy': max(history.history['val_accuracy']),
            'final_val_loss': min(history.history['val_loss'])
        }
        
        print(f"Baseline training completed!")
        print(f"Best validation accuracy: {self.results['baseline']['final_val_accuracy']:.4f}")
    
    def evaluate_models(self):
        """Evaluate both models on test set."""
        print("\\n" + "="*60)
        print("EVALUATING MODELS ON TEST SET")
        print("="*60)
        
        test_gen_multimodal = self.generators['multimodal']['test']
        test_gen_baseline = self.generators['baseline']['test']
        
        # Evaluate multi-modal model
        if 'multimodal' in self.results:
            print("\\nEvaluating Multi-modal Model:")
            multimodal_model = self.results['multimodal']['model'].model
            multimodal_scores = multimodal_model.evaluate(test_gen_multimodal, verbose=1)
            
            self.results['multimodal']['test_loss'] = multimodal_scores[0]
            self.results['multimodal']['test_accuracy'] = multimodal_scores[1]
            
            print(f"Multi-modal Test Accuracy: {multimodal_scores[1]:.4f}")
            print(f"Multi-modal Test Loss: {multimodal_scores[0]:.4f}")
        
        # Evaluate baseline model
        if 'baseline' in self.results:
            print("\\nEvaluating Baseline CNN Model:")
            baseline_model = self.results['baseline']['model']
            baseline_scores = baseline_model.evaluate(test_gen_baseline, verbose=1)
            
            self.results['baseline']['test_loss'] = baseline_scores[0]
            self.results['baseline']['test_accuracy'] = baseline_scores[1]
            
            print(f"Baseline Test Accuracy: {baseline_scores[1]:.4f}")
            print(f"Baseline Test Loss: {baseline_scores[0]:.4f}")
    
    def plot_training_history(self):
        """Plot training history for both models."""
        print("\\n" + "="*60)
        print("PLOTTING TRAINING HISTORY")
        print("="*60)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History Comparison', fontsize=16)
        
        # Plot accuracy
        if 'multimodal' in self.results:
            multimodal_history = self.results['multimodal']['history']
            axes[0, 0].plot(multimodal_history['accuracy'], label='Multimodal Train', color='blue')
            axes[0, 0].plot(multimodal_history['val_accuracy'], label='Multimodal Val', color='blue', linestyle='--')
        
        if 'baseline' in self.results:
            baseline_history = self.results['baseline']['history']
            axes[0, 0].plot(baseline_history['accuracy'], label='Baseline Train', color='red')
            axes[0, 0].plot(baseline_history['val_accuracy'], label='Baseline Val', color='red', linestyle='--')
        
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot loss
        if 'multimodal' in self.results:
            axes[0, 1].plot(multimodal_history['loss'], label='Multimodal Train', color='blue')
            axes[0, 1].plot(multimodal_history['val_loss'], label='Multimodal Val', color='blue', linestyle='--')
        
        if 'baseline' in self.results:
            axes[0, 1].plot(baseline_history['loss'], label='Baseline Train', color='red')
            axes[0, 1].plot(baseline_history['val_loss'], label='Baseline Val', color='red', linestyle='--')
        
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Bar chart comparison
        model_names = []
        test_accuracies = []
        val_accuracies = []
        
        if 'multimodal' in self.results:
            model_names.append('Multi-modal')
            test_accuracies.append(self.results['multimodal'].get('test_accuracy', 0))
            val_accuracies.append(self.results['multimodal']['final_val_accuracy'])
        
        if 'baseline' in self.results:
            model_names.append('Baseline CNN')
            test_accuracies.append(self.results['baseline'].get('test_accuracy', 0))
            val_accuracies.append(self.results['baseline']['final_val_accuracy'])
        
        x = np.arange(len(model_names))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, val_accuracies, width, label='Validation', alpha=0.8)
        axes[1, 0].bar(x + width/2, test_accuracies, width, label='Test', alpha=0.8)
        axes[1, 0].set_title('Final Model Performance')
        axes[1, 0].set_xlabel('Model')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(model_names)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add performance improvement
        if 'multimodal' in self.results and 'baseline' in self.results:
            improvement = (self.results['multimodal'].get('test_accuracy', 0) - 
                         self.results['baseline'].get('test_accuracy', 0)) * 100
            axes[1, 1].text(0.5, 0.5, f'Multi-modal Improvement\\nover Baseline:\\n{improvement:.2f}%', 
                          ha='center', va='center', transform=axes[1, 1].transAxes,
                          fontsize=14, bbox=dict(boxstyle='round', facecolor='lightblue'))
            axes[1, 1].set_xlim(0, 1)
            axes[1, 1].set_ylim(0, 1)
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.log_dir, 'training_history.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Training history plot saved to: {plot_path}")
    
    def save_results(self):
        """Save training results."""
        print("\\n" + "="*60)
        print("SAVING RESULTS")
        print("="*60)
        
        # Prepare results for saving (excluding model objects)
        results_to_save = {}
        
        for model_name, result in self.results.items():
            results_to_save[model_name] = {
                'history': result['history'],
                'final_val_accuracy': result['final_val_accuracy'],
                'final_val_loss': result['final_val_loss'],
                'test_accuracy': result.get('test_accuracy'),
                'test_loss': result.get('test_loss')
            }
        
        # Add metadata
        results_to_save['metadata'] = {
            'timestamp': self.timestamp,
            'config': self.config,
            'num_classes': self.preprocessing_objects['num_classes'],
            'num_metadata_features': len(self.metadata_columns),
            'metadata_columns': self.metadata_columns
        }
        
        # Save results
        results_path = os.path.join(self.log_dir, 'training_results.json')
        with open(results_path, 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            # Deep convert
            import json
            json_str = json.dumps(results_to_save, default=convert_numpy, indent=2)
            f.write(json_str)
        
        print(f"Results saved to: {results_path}")
        
        # Print final summary
        print("\\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        
        if 'multimodal' in self.results and 'baseline' in self.results:
            mm_acc = self.results['multimodal'].get('test_accuracy', 0)
            bl_acc = self.results['baseline'].get('test_accuracy', 0)
            improvement = (mm_acc - bl_acc) * 100
            
            print(f"Baseline CNN Test Accuracy:    {bl_acc:.4f}")
            print(f"Multi-modal Test Accuracy:     {mm_acc:.4f}")
            print(f"Improvement from Metadata:     {improvement:.2f} percentage points")
            print(f"Relative Improvement:          {(improvement/bl_acc)*100:.1f}%")
    
    def run_full_training(self):
        """Run complete training pipeline."""
        print("🚀 Starting Multi-Modal Skin Lesion Classification Training")
        print("="*80)
        
        # Prepare data
        self.prepare_data()
        
        # Train both models
        self.train_multimodal_model()
        self.train_baseline_model()
        
        # Evaluate models
        self.evaluate_models()
        
        # Plot results
        self.plot_training_history()
        
        # Save results
        self.save_results()
        
        print("\\n🎉 Training completed successfully!")
        return self.results


if __name__ == "__main__":
    # Create trainer with custom configuration
    config = {
        'batch_size': 16,
        'image_size': (224, 224),
        'epochs': 30,  # Reduced for initial testing
        'learning_rate': 1e-4,
        'early_stopping_patience': 8,
        'reduce_lr_patience': 4,
        'min_lr': 1e-7,
        'augment_training': True,
        'use_class_weights': True,
        'save_best_models': True,
        'uncertainty_samples': 50  # Reduced for faster evaluation
    }
    
    # Create and run trainer
    trainer = ModelTrainer(config=config)
    results = trainer.run_full_training()