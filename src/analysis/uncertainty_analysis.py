import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.calibration import calibration_curve
import tensorflow as tf
from tensorflow import keras
import os
import pickle
from ..models.multimodal_model import MultiModalBayesianModel
from ..data.data_generators import create_data_generators


class UncertaintyAnalyzer:
    """
    Comprehensive uncertainty analysis for skin lesion classification models.
    
    Features:
    - Monte Carlo uncertainty estimation
    - Calibration analysis
    - Uncertainty-accuracy relationship
    - Out-of-distribution detection
    - Visualization tools
    """
    
    def __init__(self, model, generators, preprocessing_objects, results_dir=None):
        """
        Initialize uncertainty analyzer.
        
        Args:
            model: Trained MultiModalBayesianModel
            generators: Dictionary containing data generators
            preprocessing_objects: Preprocessing objects from training
            results_dir: Directory to save results
        """
        self.model = model
        self.generators = generators
        self.preprocessing_objects = preprocessing_objects
        self.results_dir = results_dir or './uncertainty_results'
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Class mapping
        self.class_mapping = preprocessing_objects['class_mapping']
        self.class_names = list(self.class_mapping.values())
        
    def compute_predictions_with_uncertainty(self, generator, num_samples=100):
        """
        Compute predictions with uncertainty estimates using Monte Carlo Dropout.
        
        Args:
            generator: Data generator to use
            num_samples: Number of MC samples for uncertainty estimation
            
        Returns:
            Dictionary containing predictions, uncertainties, and ground truth
        """
        print(f"Computing predictions with uncertainty using {num_samples} MC samples...")
        
        all_predictions = []
        all_uncertainties = []
        all_entropies = []
        all_labels = []
        all_images = []
        all_metadata = []
        
        # Process all batches
        for i in range(len(generator)):
            batch = generator[i]
            if len(batch) == 2:  # Multi-modal
                (batch_images, batch_metadata), batch_labels = batch
            else:  # Baseline
                batch_images, batch_labels = batch
                batch_metadata = None
            
            # Get uncertainty predictions
            if batch_metadata is not None:
                mean_preds, uncertainties, entropies, _ = self.model.predict_with_uncertainty(
                    batch_images, batch_metadata, num_samples=num_samples
                )
            else:
                # For baseline models, use standard prediction
                pred_probs = self.model.predict(batch_images)
                mean_preds = pred_probs
                uncertainties = np.std(pred_probs, axis=-1, keepdims=True)  # Placeholder
                entropies = -np.sum(pred_probs * np.log(pred_probs + 1e-8), axis=-1)
            
            # Store results
            all_predictions.append(mean_preds)
            all_uncertainties.append(uncertainties)
            all_entropies.append(entropies)
            all_labels.append(batch_labels)
            all_images.append(batch_images)
            if batch_metadata is not None:
                all_metadata.append(batch_metadata)
        
        # Concatenate all results
        predictions = np.vstack(all_predictions)
        uncertainties = np.vstack(all_uncertainties) if all_uncertainties[0].ndim > 1 else np.hstack(all_uncertainties)
        entropies = np.hstack(all_entropies)
        labels = np.hstack(all_labels)
        images = np.vstack(all_images)
        metadata = np.vstack(all_metadata) if all_metadata else None
        
        # Get predicted classes
        predicted_classes = np.argmax(predictions, axis=1)
        max_probs = np.max(predictions, axis=1)
        
        # Calculate accuracy
        accuracy = accuracy_score(labels, predicted_classes)
        
        print(f"Overall accuracy: {accuracy:.4f}")
        print(f"Mean uncertainty: {np.mean(uncertainties):.4f}")
        print(f"Mean entropy: {np.mean(entropies):.4f}")
        
        return {
            'predictions': predictions,
            'predicted_classes': predicted_classes,
            'max_probs': max_probs,
            'uncertainties': uncertainties,
            'entropies': entropies,
            'labels': labels,
            'images': images,
            'metadata': metadata,
            'accuracy': accuracy
        }
    
    def analyze_uncertainty_accuracy_relationship(self, results):
        """
        Analyze the relationship between uncertainty and prediction accuracy.
        
        Args:
            results: Dictionary from compute_predictions_with_uncertainty
        """
        print("\\nAnalyzing uncertainty-accuracy relationship...")
        
        predictions = results['predicted_classes']
        labels = results['labels']
        uncertainties = results['uncertainties']
        max_probs = results['max_probs']
        
        # Calculate correctness
        correct = (predictions == labels).astype(int)
        
        # Create bins for uncertainty analysis
        n_bins = 10
        uncertainty_bins = np.linspace(0, np.max(uncertainties), n_bins + 1)
        confidence_bins = np.linspace(0, 1, n_bins + 1)
        
        # Analyze uncertainty vs accuracy
        uncertainty_stats = []
        for i in range(n_bins):
            mask = (uncertainties >= uncertainty_bins[i]) & (uncertainties < uncertainty_bins[i+1])
            if np.sum(mask) > 0:
                bin_accuracy = np.mean(correct[mask])
                bin_uncertainty = np.mean(uncertainties[mask])
                uncertainty_stats.append({
                    'bin': i,
                    'uncertainty_range': f'[{uncertainty_bins[i]:.3f}, {uncertainty_bins[i+1]:.3f})',
                    'count': np.sum(mask),
                    'accuracy': bin_accuracy,
                    'mean_uncertainty': bin_uncertainty
                })
        
        # Analyze confidence vs accuracy
        confidence_stats = []
        for i in range(n_bins):
            mask = (max_probs >= confidence_bins[i]) & (max_probs < confidence_bins[i+1])
            if np.sum(mask) > 0:
                bin_accuracy = np.mean(correct[mask])
                bin_confidence = np.mean(max_probs[mask])
                confidence_stats.append({
                    'bin': i,
                    'confidence_range': f'[{confidence_bins[i]:.3f}, {confidence_bins[i+1]:.3f})',
                    'count': np.sum(mask),
                    'accuracy': bin_accuracy,
                    'mean_confidence': bin_confidence
                })
        
        return {
            'uncertainty_stats': uncertainty_stats,
            'confidence_stats': confidence_stats,
            'correlation_uncertainty_accuracy': np.corrcoef(uncertainties.flatten(), correct)[0, 1],
            'correlation_confidence_accuracy': np.corrcoef(max_probs, correct)[0, 1]
        }
    
    def evaluate_calibration(self, results, n_bins=10):
        """
        Evaluate model calibration using reliability diagrams.
        
        Args:
            results: Dictionary from compute_predictions_with_uncertainty
            n_bins: Number of bins for calibration analysis
        """
        print("\\nEvaluating model calibration...")
        
        predictions = results['predictions']
        labels = results['labels']
        max_probs = results['max_probs']
        
        # Calculate calibration for each class
        calibration_results = {}
        
        for class_idx in range(len(self.class_names)):
            class_name = self.class_names[class_idx]
            
            # Binary classification setup for current class
            binary_labels = (labels == class_idx).astype(int)
            class_probs = predictions[:, class_idx]
            
            if np.sum(binary_labels) > 0:  # Only if class exists in data
                # Calculate calibration curve
                fraction_pos, mean_pred_value = calibration_curve(
                    binary_labels, class_probs, n_bins=n_bins
                )
                
                # Calculate Expected Calibration Error (ECE)
                ece = self._calculate_ece(binary_labels, class_probs, n_bins)
                
                calibration_results[class_name] = {
                    'fraction_positive': fraction_pos,
                    'mean_predicted_value': mean_pred_value,
                    'ece': ece
                }
        
        # Overall calibration using max probability
        binary_correct = (results['predicted_classes'] == labels).astype(int)
        overall_fraction_pos, overall_mean_pred = calibration_curve(
            binary_correct, max_probs, n_bins=n_bins
        )
        overall_ece = self._calculate_ece(binary_correct, max_probs, n_bins)
        
        calibration_results['overall'] = {
            'fraction_positive': overall_fraction_pos,
            'mean_predicted_value': overall_mean_pred,
            'ece': overall_ece
        }
        
        print(f"Overall Expected Calibration Error: {overall_ece:.4f}")
        
        return calibration_results
    
    def _calculate_ece(self, y_true, y_prob, n_bins=10):
        """Calculate Expected Calibration Error."""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def analyze_failure_cases(self, results, top_k=20):
        """
        Analyze cases where the model fails with high confidence or low uncertainty.
        
        Args:
            results: Dictionary from compute_predictions_with_uncertainty
            top_k: Number of top failure cases to analyze
        """
        print(f"\\nAnalyzing top {top_k} failure cases...")
        
        predictions = results['predicted_classes']
        labels = results['labels']
        max_probs = results['max_probs']
        uncertainties = results['uncertainties']
        
        # Find incorrect predictions
        incorrect_mask = predictions != labels
        incorrect_indices = np.where(incorrect_mask)[0]
        
        if len(incorrect_indices) == 0:
            print("No incorrect predictions found!")
            return []
        
        # Sort by confidence (high confidence failures are most concerning)
        incorrect_confidences = max_probs[incorrect_indices]
        sorted_indices = np.argsort(incorrect_confidences)[::-1]
        
        failure_cases = []
        for i in range(min(top_k, len(sorted_indices))):
            idx = incorrect_indices[sorted_indices[i]]
            
            failure_case = {
                'index': idx,
                'true_class': self.class_names[labels[idx]],
                'predicted_class': self.class_names[predictions[idx]],
                'confidence': max_probs[idx],
                'uncertainty': uncertainties[idx].item() if uncertainties.ndim > 1 else uncertainties[idx],
                'prediction_probs': results['predictions'][idx]
            }
            failure_cases.append(failure_case)
        
        # Print summary
        print(f"Found {len(incorrect_indices)} incorrect predictions")
        print(f"Mean confidence of failures: {np.mean(max_probs[incorrect_indices]):.4f}")
        print(f"Mean uncertainty of failures: {np.mean(uncertainties[incorrect_indices]):.4f}")
        
        return failure_cases
    
    def create_uncertainty_visualizations(self, results, save_path=None):
        """
        Create comprehensive uncertainty visualization plots.
        
        Args:
            results: Dictionary from compute_predictions_with_uncertainty
            save_path: Path to save the plots
        """
        print("\\nCreating uncertainty visualizations...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Uncertainty Analysis Dashboard', fontsize=16)
        
        predictions = results['predicted_classes']
        labels = results['labels']
        uncertainties = results['uncertainties']
        max_probs = results['max_probs']
        entropies = results['entropies']
        
        # Calculate correctness
        correct = (predictions == labels)
        
        # 1. Uncertainty distribution
        axes[0, 0].hist(uncertainties[correct], alpha=0.7, bins=50, label='Correct', density=True)
        axes[0, 0].hist(uncertainties[~correct], alpha=0.7, bins=50, label='Incorrect', density=True)
        axes[0, 0].set_xlabel('Uncertainty')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].set_title('Uncertainty Distribution')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Confidence distribution
        axes[0, 1].hist(max_probs[correct], alpha=0.7, bins=50, label='Correct', density=True)
        axes[0, 1].hist(max_probs[~correct], alpha=0.7, bins=50, label='Incorrect', density=True)
        axes[0, 1].set_xlabel('Confidence (Max Probability)')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].set_title('Confidence Distribution')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Entropy distribution
        axes[0, 2].hist(entropies[correct], alpha=0.7, bins=50, label='Correct', density=True)
        axes[0, 2].hist(entropies[~correct], alpha=0.7, bins=50, label='Incorrect', density=True)
        axes[0, 2].set_xlabel('Predictive Entropy')
        axes[0, 2].set_ylabel('Density')
        axes[0, 2].set_title('Entropy Distribution')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Uncertainty vs Confidence scatter
        scatter = axes[1, 0].scatter(uncertainties.flatten(), max_probs, 
                                   c=correct.astype(int), alpha=0.6, cmap='RdYlGn')
        axes[1, 0].set_xlabel('Uncertainty')
        axes[1, 0].set_ylabel('Confidence')
        axes[1, 0].set_title('Uncertainty vs Confidence')
        plt.colorbar(scatter, ax=axes[1, 0])
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Calibration plot
        calibration_results = self.evaluate_calibration(results)
        overall_cal = calibration_results['overall']
        
        axes[1, 1].plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        axes[1, 1].plot(overall_cal['mean_predicted_value'], 
                       overall_cal['fraction_positive'], 
                       'o-', label=f'Model (ECE: {overall_cal["ece"]:.3f})')
        axes[1, 1].set_xlabel('Mean Predicted Probability')
        axes[1, 1].set_ylabel('Fraction of Positives')
        axes[1, 1].set_title('Calibration Plot')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Uncertainty by class
        class_uncertainties = []
        class_labels = []
        for class_idx in range(len(self.class_names)):
            class_mask = labels == class_idx
            if np.sum(class_mask) > 0:
                class_uncertainties.extend(uncertainties[class_mask].flatten())
                class_labels.extend([self.class_names[class_idx]] * np.sum(class_mask))
        
        if class_labels:
            df_uncertainty = pd.DataFrame({
                'Uncertainty': class_uncertainties,
                'Class': class_labels
            })
            sns.boxplot(data=df_uncertainty, x='Class', y='Uncertainty', ax=axes[1, 2])
            axes[1, 2].set_title('Uncertainty by Class')
            axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Uncertainty visualization saved to: {save_path}")
        
        plt.show()
        
        return fig
    
    def generate_uncertainty_report(self, results):
        """
        Generate comprehensive uncertainty analysis report.
        
        Args:
            results: Dictionary from compute_predictions_with_uncertainty
        """
        print("\\n" + "="*60)
        print("UNCERTAINTY ANALYSIS REPORT")
        print("="*60)
        
        # Basic statistics
        predictions = results['predicted_classes']
        labels = results['labels']
        uncertainties = results['uncertainties']
        max_probs = results['max_probs']
        entropies = results['entropies']
        accuracy = results['accuracy']
        
        correct = (predictions == labels)
        
        print(f"\\n📊 BASIC STATISTICS")
        print("-" * 30)
        print(f"Total samples: {len(labels)}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Mean uncertainty: {np.mean(uncertainties):.4f} (±{np.std(uncertainties):.4f})")
        print(f"Mean confidence: {np.mean(max_probs):.4f} (±{np.std(max_probs):.4f})")
        print(f"Mean entropy: {np.mean(entropies):.4f} (±{np.std(entropies):.4f})")
        
        # Uncertainty-accuracy relationship
        uncertainty_analysis = self.analyze_uncertainty_accuracy_relationship(results)
        
        print(f"\\n🔍 UNCERTAINTY-ACCURACY RELATIONSHIP")
        print("-" * 40)
        print(f"Correlation (uncertainty vs accuracy): {uncertainty_analysis['correlation_uncertainty_accuracy']:.4f}")
        print(f"Correlation (confidence vs accuracy): {uncertainty_analysis['correlation_confidence_accuracy']:.4f}")
        
        # High uncertainty samples
        high_uncertainty_threshold = np.percentile(uncertainties, 90)
        high_uncertainty_mask = uncertainties.flatten() >= high_uncertainty_threshold
        high_uncertainty_accuracy = np.mean(correct[high_uncertainty_mask])
        
        print(f"\\nHigh uncertainty samples (top 10%):")
        print(f"  Threshold: {high_uncertainty_threshold:.4f}")
        print(f"  Count: {np.sum(high_uncertainty_mask)}")
        print(f"  Accuracy: {high_uncertainty_accuracy:.4f}")
        
        # Low uncertainty samples
        low_uncertainty_threshold = np.percentile(uncertainties, 10)
        low_uncertainty_mask = uncertainties.flatten() <= low_uncertainty_threshold
        low_uncertainty_accuracy = np.mean(correct[low_uncertainty_mask])
        
        print(f"\\nLow uncertainty samples (bottom 10%):")
        print(f"  Threshold: {low_uncertainty_threshold:.4f}")
        print(f"  Count: {np.sum(low_uncertainty_mask)}")
        print(f"  Accuracy: {low_uncertainty_accuracy:.4f}")
        
        # Calibration analysis
        calibration_results = self.evaluate_calibration(results)
        overall_ece = calibration_results['overall']['ece']
        
        print(f"\\n📈 CALIBRATION ANALYSIS")
        print("-" * 30)
        print(f"Expected Calibration Error (ECE): {overall_ece:.4f}")
        
        if overall_ece < 0.05:
            print("✅ Well calibrated (ECE < 0.05)")
        elif overall_ece < 0.1:
            print("⚠️  Moderately calibrated (0.05 ≤ ECE < 0.1)")
        else:
            print("❌ Poorly calibrated (ECE ≥ 0.1)")
        
        # Failure analysis
        failure_cases = self.analyze_failure_cases(results, top_k=10)
        
        print(f"\\n🚨 FAILURE ANALYSIS")
        print("-" * 25)
        print(f"Total failures: {len(predictions) - np.sum(correct)}")
        print(f"Failure rate: {(1 - accuracy)*100:.2f}%")
        
        if failure_cases:
            print(f"\\nTop 5 high-confidence failures:")
            for i, case in enumerate(failure_cases[:5]):
                print(f"  {i+1}. True: {case['true_class']}, Pred: {case['predicted_class']}, "
                      f"Conf: {case['confidence']:.3f}, Unc: {case['uncertainty']:.3f}")
        
        # Per-class analysis
        print(f"\\n📋 PER-CLASS ANALYSIS")
        print("-" * 30)
        
        class_stats = []
        for class_idx in range(len(self.class_names)):
            class_name = self.class_names[class_idx]
            class_mask = labels == class_idx
            
            if np.sum(class_mask) > 0:
                class_accuracy = np.mean(correct[class_mask])
                class_uncertainty = np.mean(uncertainties[class_mask])
                class_count = np.sum(class_mask)
                
                class_stats.append({
                    'class': class_name,
                    'count': class_count,
                    'accuracy': class_accuracy,
                    'uncertainty': class_uncertainty
                })
                
                print(f"{class_name:10s}: Count={class_count:4d}, "
                      f"Acc={class_accuracy:.3f}, Unc={class_uncertainty:.3f}")
        
        return {
            'basic_stats': {
                'total_samples': len(labels),
                'accuracy': accuracy,
                'mean_uncertainty': np.mean(uncertainties),
                'mean_confidence': np.mean(max_probs),
                'mean_entropy': np.mean(entropies)
            },
            'uncertainty_analysis': uncertainty_analysis,
            'calibration': calibration_results,
            'failure_cases': failure_cases,
            'class_stats': class_stats
        }
    
    def run_complete_analysis(self, generator_name='test', num_mc_samples=100, save_visualizations=True):
        """
        Run complete uncertainty analysis on specified data.
        
        Args:
            generator_name: Which generator to use ('test', 'validation')
            num_mc_samples: Number of Monte Carlo samples for uncertainty
            save_visualizations: Whether to save visualization plots
        """
        print(f"🔍 Starting complete uncertainty analysis on {generator_name} set")
        print("="*70)
        
        # Get the appropriate generator
        if 'multimodal' in self.generators and generator_name in self.generators['multimodal']:
            generator = self.generators['multimodal'][generator_name]
        else:
            raise ValueError(f"Generator '{generator_name}' not found")
        
        # Step 1: Compute predictions with uncertainty
        results = self.compute_predictions_with_uncertainty(generator, num_mc_samples)
        
        # Step 2: Generate comprehensive report
        report = self.generate_uncertainty_report(results)
        
        # Step 3: Create visualizations
        if save_visualizations:
            viz_path = os.path.join(self.results_dir, f'uncertainty_analysis_{generator_name}.png')
            self.create_uncertainty_visualizations(results, save_path=viz_path)
        
        # Step 4: Save results
        results_path = os.path.join(self.results_dir, f'uncertainty_results_{generator_name}.pkl')
        with open(results_path, 'wb') as f:
            pickle.dump({
                'results': results,
                'report': report
            }, f)
        
        print(f"\\n💾 Analysis complete! Results saved to: {self.results_dir}")
        
        return results, report


if __name__ == "__main__":
    print("Uncertainty Analysis Demo")
    print("This module provides comprehensive uncertainty analysis tools.")
    print("To use:")
    print("1. Train a model using train_models.py")
    print("2. Load the trained model")
    print("3. Create an UncertaintyAnalyzer instance")
    print("4. Run uncertainty analysis")
    
    # Example usage would be:
    # analyzer = UncertaintyAnalyzer(trained_model, generators, preprocessing_objects)
    # results, report = analyzer.run_complete_analysis('test')