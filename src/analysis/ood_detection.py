import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
import cv2
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.imagenet_utils import preprocess_input
import tensorflow as tf
from ..models.multimodal_model import MultiModalBayesianModel
from ..data.data_generators import create_data_generators


class OODDetector:
    """
    Out-of-Distribution Detection evaluator for skin lesion classification models.
    
    Tests the model's ability to:
    1. Assign high uncertainty to non-skin images
    2. Detect when inputs are not from the training distribution
    3. Provide reliable uncertainty estimates for clinical safety
    """
    
    def __init__(self, model, generators, preprocessing_objects, results_dir=None):
        """
        Initialize OOD detector.
        
        Args:
            model: Trained MultiModalBayesianModel
            generators: Dictionary containing data generators
            preprocessing_objects: Preprocessing objects from training
            results_dir: Directory to save results
        """
        self.model = model
        self.generators = generators
        self.preprocessing_objects = preprocessing_objects
        self.results_dir = results_dir or './ood_results'
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Class mapping
        self.class_mapping = preprocessing_objects['class_mapping']
        self.class_names = list(self.class_mapping.values())
        
    def create_ood_samples(self, num_samples_per_type=100, image_size=(224, 224)):
        """
        Create out-of-distribution samples for testing.
        
        Args:
            num_samples_per_type: Number of samples to generate per OOD type
            image_size: Target image size
            
        Returns:
            Dictionary containing OOD samples and their types
        """
        print(f"Creating {num_samples_per_type} OOD samples per type...")
        
        ood_samples = {
            'images': [],
            'metadata': [],
            'types': [],
            'descriptions': []
        }
        
        # Get metadata template from training data (use mean values)
        train_gen = self.generators['multimodal']['train']
        sample_batch = train_gen[0]
        sample_metadata = sample_batch[0][1][0]  # First sample's metadata
        template_metadata = np.mean(sample_metadata.reshape(1, -1), axis=0)
        
        # Type 1: Random noise images
        print("Generating random noise images...")
        for i in range(num_samples_per_type):
            noise_image = np.random.rand(*image_size, 3).astype(np.float32)
            ood_samples['images'].append(noise_image)
            ood_samples['metadata'].append(template_metadata)
            ood_samples['types'].append('noise')
            ood_samples['descriptions'].append('Random noise')
        
        # Type 2: Uniform color images
        print("Generating uniform color images...")
        colors = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 
                  (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
        
        for i in range(num_samples_per_type):
            color = colors[i % len(colors)]
            uniform_image = np.full((*image_size, 3), color, dtype=np.float32)
            ood_samples['images'].append(uniform_image)
            ood_samples['metadata'].append(template_metadata)
            ood_samples['types'].append('uniform')
            ood_samples['descriptions'].append(f'Uniform {color}')
        
        # Type 3: High-frequency patterns
        print("Generating high-frequency pattern images...")
        for i in range(num_samples_per_type):
            x = np.arange(image_size[1])
            y = np.arange(image_size[0])
            X, Y = np.meshgrid(x, y)
            
            # Create checkerboard or stripe patterns
            if i % 2 == 0:
                pattern = ((X // 10) + (Y // 10)) % 2
            else:
                pattern = (np.sin(X * 0.5) * np.sin(Y * 0.5) + 1) / 2
            
            pattern_image = np.stack([pattern, pattern, pattern], axis=-1).astype(np.float32)
            ood_samples['images'].append(pattern_image)
            ood_samples['metadata'].append(template_metadata)
            ood_samples['types'].append('pattern')
            ood_samples['descriptions'].append('Geometric pattern')
        
        # Type 4: Blurred versions of skin images (mild OOD)
        print("Generating heavily blurred skin images...")
        test_gen = self.generators['multimodal']['test']
        sample_indices = np.random.choice(len(test_gen) * test_gen.batch_size, 
                                        size=min(num_samples_per_type, len(test_gen) * test_gen.batch_size), 
                                        replace=False)
        
        for i in range(min(num_samples_per_type, len(sample_indices))):
            batch_idx = sample_indices[i] // test_gen.batch_size
            sample_idx = sample_indices[i] % test_gen.batch_size
            
            try:
                batch = test_gen[batch_idx]
                original_image = batch[0][0][sample_idx]  # Get image from batch
                original_metadata = batch[0][1][sample_idx]  # Get metadata
                
                # Apply heavy blur
                blurred = cv2.GaussianBlur((original_image * 255).astype(np.uint8), (51, 51), 20)
                blurred_image = (blurred / 255.0).astype(np.float32)
                
                ood_samples['images'].append(blurred_image)
                ood_samples['metadata'].append(original_metadata)
                ood_samples['types'].append('blurred')
                ood_samples['descriptions'].append('Heavily blurred skin')
            except:
                # Fallback to template if sampling fails
                noise_image = np.random.rand(*image_size, 3).astype(np.float32) * 0.1
                ood_samples['images'].append(noise_image)
                ood_samples['metadata'].append(template_metadata)
                ood_samples['types'].append('blurred')
                ood_samples['descriptions'].append('Blurred fallback')
        
        # Convert to numpy arrays
        ood_samples['images'] = np.array(ood_samples['images'])
        ood_samples['metadata'] = np.array(ood_samples['metadata'])
        ood_samples['types'] = np.array(ood_samples['types'])
        
        print(f"Created {len(ood_samples['images'])} total OOD samples")
        print(f"Sample types: {np.unique(ood_samples['types'], return_counts=True)}")
        
        return ood_samples
    
    def get_id_samples(self, generator_name='test', num_samples=None):
        """
        Get in-distribution samples for comparison.
        
        Args:
            generator_name: Which generator to use
            num_samples: Number of samples to extract (None for all)
            
        Returns:
            Dictionary containing ID samples
        """
        print(f"Extracting in-distribution samples from {generator_name} set...")
        
        generator = self.generators['multimodal'][generator_name]
        
        id_samples = {
            'images': [],
            'metadata': [],
            'labels': [],
            'types': []
        }
        
        total_extracted = 0
        for i in range(len(generator)):
            if num_samples and total_extracted >= num_samples:
                break
                
            batch = generator[i]
            batch_images, batch_metadata = batch[0]
            batch_labels = batch[1]
            
            samples_to_take = len(batch_images)
            if num_samples:
                samples_to_take = min(samples_to_take, num_samples - total_extracted)
            
            id_samples['images'].extend(batch_images[:samples_to_take])
            id_samples['metadata'].extend(batch_metadata[:samples_to_take])
            id_samples['labels'].extend(batch_labels[:samples_to_take])
            id_samples['types'].extend(['id'] * samples_to_take)
            
            total_extracted += samples_to_take
        
        # Convert to numpy arrays
        id_samples['images'] = np.array(id_samples['images'])
        id_samples['metadata'] = np.array(id_samples['metadata'])
        id_samples['labels'] = np.array(id_samples['labels'])
        id_samples['types'] = np.array(id_samples['types'])
        
        print(f"Extracted {len(id_samples['images'])} in-distribution samples")
        
        return id_samples
    
    def compute_uncertainty_scores(self, images, metadata, num_mc_samples=50):
        """
        Compute uncertainty scores for given samples.
        
        Args:
            images: Batch of images
            metadata: Batch of metadata
            num_mc_samples: Number of MC samples
            
        Returns:
            Dictionary containing various uncertainty measures
        """
        print(f"Computing uncertainty scores with {num_mc_samples} MC samples...")
        
        mean_preds, uncertainties, entropies, all_predictions = \
            self.model.predict_with_uncertainty(images, metadata, num_mc_samples)
        
        # Additional uncertainty measures
        max_probs = np.max(mean_preds, axis=1)
        
        # Mutual Information (approximation)
        # I[y,θ|x] ≈ H[y|x] - E_θ[H[y|x,θ]]
        expected_entropies = []
        for i in range(len(all_predictions)):
            sample_entropies = []
            for pred in all_predictions[i]:
                entropy = -np.sum(pred * np.log(pred + 1e-8))
                sample_entropies.append(entropy)
            expected_entropies.append(np.mean(sample_entropies))
        
        expected_entropies = np.array(expected_entropies)
        mutual_info = entropies - expected_entropies
        
        return {
            'predictions': mean_preds,
            'uncertainties': uncertainties,
            'entropies': entropies,
            'max_probs': max_probs,
            'mutual_info': mutual_info,
            'prediction_variance': np.var(all_predictions, axis=0).mean(axis=1)
        }
    
    def evaluate_ood_detection(self, id_samples, ood_samples, num_mc_samples=50):
        """
        Evaluate OOD detection performance.
        
        Args:
            id_samples: In-distribution samples
            ood_samples: Out-of-distribution samples
            num_mc_samples: Number of MC samples for uncertainty
            
        Returns:
            Dictionary containing evaluation results
        """
        print("\\nEvaluating OOD detection performance...")
        
        # Compute uncertainty scores for ID samples
        print("Processing in-distribution samples...")
        id_scores = self.compute_uncertainty_scores(
            id_samples['images'], 
            id_samples['metadata'], 
            num_mc_samples
        )
        
        # Compute uncertainty scores for OOD samples
        print("Processing out-of-distribution samples...")
        ood_scores = self.compute_uncertainty_scores(
            ood_samples['images'], 
            ood_samples['metadata'], 
            num_mc_samples
        )
        
        # Create binary labels (0 = ID, 1 = OOD)
        id_labels = np.zeros(len(id_samples['images']))
        ood_labels = np.ones(len(ood_samples['images']))
        y_true = np.concatenate([id_labels, ood_labels])
        
        # Evaluate different uncertainty measures for OOD detection
        results = {}
        
        uncertainty_measures = {
            'uncertainty': 'Standard Deviation',
            'entropies': 'Predictive Entropy',
            'mutual_info': 'Mutual Information',
            'prediction_variance': 'Prediction Variance'
        }
        
        for measure_name, measure_desc in uncertainty_measures.items():
            print(f"Evaluating {measure_desc}...")
            
            # Combine ID and OOD scores
            id_measure_scores = id_scores[measure_name].flatten()
            ood_measure_scores = ood_scores[measure_name].flatten()
            y_scores = np.concatenate([id_measure_scores, ood_measure_scores])
            
            # Calculate AUROC
            try:
                auroc = roc_auc_score(y_true, y_scores)
                
                # Calculate AUPR
                precision, recall, _ = precision_recall_curve(y_true, y_scores)
                aupr = auc(recall, precision)
                
                # Calculate FPR at 95% TPR
                fpr95 = self._calculate_fpr_at_tpr(y_true, y_scores, tpr_threshold=0.95)
                
                results[measure_name] = {
                    'description': measure_desc,
                    'auroc': auroc,
                    'aupr': aupr,
                    'fpr95': fpr95,
                    'id_mean': np.mean(id_measure_scores),
                    'id_std': np.std(id_measure_scores),
                    'ood_mean': np.mean(ood_measure_scores),
                    'ood_std': np.std(ood_measure_scores)
                }
                
                print(f"  AUROC: {auroc:.4f}, AUPR: {aupr:.4f}, FPR95: {fpr95:.4f}")
                
            except Exception as e:
                print(f"  Error evaluating {measure_desc}: {e}")
                results[measure_name] = None
        
        # Confidence-based detection (using 1 - max_prob as OOD score)
        print("Evaluating confidence-based detection...")
        id_conf_scores = 1 - id_scores['max_probs']
        ood_conf_scores = 1 - ood_scores['max_probs']
        conf_y_scores = np.concatenate([id_conf_scores, ood_conf_scores])
        
        try:
            conf_auroc = roc_auc_score(y_true, conf_y_scores)
            conf_precision, conf_recall, _ = precision_recall_curve(y_true, conf_y_scores)
            conf_aupr = auc(conf_recall, conf_precision)
            conf_fpr95 = self._calculate_fpr_at_tpr(y_true, conf_y_scores, tpr_threshold=0.95)
            
            results['confidence'] = {
                'description': 'Confidence-based (1 - max_prob)',
                'auroc': conf_auroc,
                'aupr': conf_aupr,
                'fpr95': conf_fpr95,
                'id_mean': np.mean(id_conf_scores),
                'id_std': np.std(id_conf_scores),
                'ood_mean': np.mean(ood_conf_scores),
                'ood_std': np.std(ood_conf_scores)
            }
            
            print(f"  AUROC: {conf_auroc:.4f}, AUPR: {conf_aupr:.4f}, FPR95: {conf_fpr95:.4f}")
            
        except Exception as e:
            print(f"  Error evaluating confidence-based detection: {e}")
            results['confidence'] = None
        
        return {
            'results': results,
            'id_scores': id_scores,
            'ood_scores': ood_scores,
            'ood_types': ood_samples['types']
        }
    
    def _calculate_fpr_at_tpr(self, y_true, y_scores, tpr_threshold=0.95):
        """Calculate False Positive Rate at given True Positive Rate threshold."""
        from sklearn.metrics import roc_curve
        
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        
        # Find the threshold where TPR is closest to the desired threshold
        idx = np.argmin(np.abs(tpr - tpr_threshold))
        
        return fpr[idx]
    
    def create_ood_visualizations(self, evaluation_results, save_path=None):
        """
        Create comprehensive OOD detection visualizations.
        
        Args:
            evaluation_results: Results from evaluate_ood_detection
            save_path: Path to save the plots
        """
        print("\\nCreating OOD detection visualizations...")
        
        results = evaluation_results['results']
        id_scores = evaluation_results['id_scores']
        ood_scores = evaluation_results['ood_scores']
        ood_types = evaluation_results['ood_types']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Out-of-Distribution Detection Analysis', fontsize=16)
        
        # 1. Uncertainty distributions comparison
        measures = ['uncertainties', 'entropies', 'mutual_info']
        titles = ['Uncertainty (Std Dev)', 'Predictive Entropy', 'Mutual Information']
        
        for i, (measure, title) in enumerate(zip(measures, titles)):
            if measure in id_scores and measure in ood_scores:
                id_vals = id_scores[measure].flatten()
                ood_vals = ood_scores[measure].flatten()
                
                axes[0, i].hist(id_vals, alpha=0.7, bins=50, label='In-Distribution', density=True, color='blue')
                axes[0, i].hist(ood_vals, alpha=0.7, bins=50, label='Out-of-Distribution', density=True, color='red')
                axes[0, i].set_xlabel(title)
                axes[0, i].set_ylabel('Density')
                axes[0, i].set_title(f'{title} Distribution')
                axes[0, i].legend()
                axes[0, i].grid(True, alpha=0.3)
        
        # 2. Performance comparison bar chart
        measure_names = []
        aurocs = []
        auprs = []
        
        for measure, result in results.items():
            if result is not None:
                measure_names.append(result['description'])
                aurocs.append(result['auroc'])
                auprs.append(result['aupr'])
        
        x = np.arange(len(measure_names))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, aurocs, width, label='AUROC', alpha=0.8)
        axes[1, 0].bar(x + width/2, auprs, width, label='AUPR', alpha=0.8)
        axes[1, 0].set_xlabel('Uncertainty Measure')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_title('OOD Detection Performance')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(measure_names, rotation=45, ha='right')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 3. OOD type analysis
        if len(np.unique(ood_types)) > 1:
            ood_type_analysis = []
            unique_types = np.unique(ood_types)
            
            for ood_type in unique_types:
                type_mask = ood_types == ood_type
                type_uncertainties = ood_scores['uncertainties'][type_mask].flatten()
                ood_type_analysis.extend([(ood_type, unc) for unc in type_uncertainties])
            
            if ood_type_analysis:
                ood_df = pd.DataFrame(ood_type_analysis, columns=['Type', 'Uncertainty'])
                sns.boxplot(data=ood_df, x='Type', y='Uncertainty', ax=axes[1, 1])
                axes[1, 1].set_title('Uncertainty by OOD Type')
                axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 4. Summary statistics table
        summary_text = "OOD Detection Summary\\n\\n"
        for measure, result in results.items():
            if result is not None:
                summary_text += f"{result['description']}:\\n"
                summary_text += f"  AUROC: {result['auroc']:.3f}\\n"
                summary_text += f"  AUPR:  {result['aupr']:.3f}\\n"
                summary_text += f"  FPR95: {result['fpr95']:.3f}\\n\\n"
        
        axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes,
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"OOD detection visualization saved to: {save_path}")
        
        plt.show()
        
        return fig
    
    def generate_ood_report(self, evaluation_results):
        """
        Generate comprehensive OOD detection report.
        
        Args:
            evaluation_results: Results from evaluate_ood_detection
        """
        print("\\n" + "="*60)
        print("OUT-OF-DISTRIBUTION DETECTION REPORT")
        print("="*60)
        
        results = evaluation_results['results']
        id_scores = evaluation_results['id_scores']
        ood_scores = evaluation_results['ood_scores']
        ood_types = evaluation_results['ood_types']
        
        # Overall statistics
        total_id = len(id_scores['uncertainties'])
        total_ood = len(ood_scores['uncertainties'])
        
        print(f"\\n📊 DATASET STATISTICS")
        print("-" * 30)
        print(f"In-distribution samples: {total_id}")
        print(f"Out-of-distribution samples: {total_ood}")
        print(f"OOD types: {np.unique(ood_types, return_counts=True)}")
        
        # Performance summary
        print(f"\\n🎯 DETECTION PERFORMANCE")
        print("-" * 35)
        
        best_auroc = 0
        best_method = ""
        
        for measure, result in results.items():
            if result is not None:
                print(f"\\n{result['description']}:")
                print(f"  AUROC: {result['auroc']:.4f}")
                print(f"  AUPR:  {result['aupr']:.4f}")
                print(f"  FPR@95%TPR: {result['fpr95']:.4f}")
                print(f"  ID mean±std:  {result['id_mean']:.4f}±{result['id_std']:.4f}")
                print(f"  OOD mean±std: {result['ood_mean']:.4f}±{result['ood_std']:.4f}")
                
                if result['auroc'] > best_auroc:
                    best_auroc = result['auroc']
                    best_method = result['description']
        
        # Best method summary
        print(f"\\n🏆 BEST PERFORMING METHOD")
        print("-" * 35)
        print(f"Method: {best_method}")
        print(f"AUROC: {best_auroc:.4f}")
        
        if best_auroc >= 0.9:
            print("✅ Excellent OOD detection (AUROC ≥ 0.9)")
        elif best_auroc >= 0.8:
            print("✅ Good OOD detection (AUROC ≥ 0.8)")
        elif best_auroc >= 0.7:
            print("⚠️  Moderate OOD detection (AUROC ≥ 0.7)")
        else:
            print("❌ Poor OOD detection (AUROC < 0.7)")
        
        # Clinical implications
        print(f"\\n🏥 CLINICAL IMPLICATIONS")
        print("-" * 30)
        
        if best_auroc >= 0.8:
            print("• Model shows good ability to detect non-skin images")
            print("• Can potentially flag unusual inputs for human review")
            print("• Uncertainty estimates may be clinically useful")
        else:
            print("• Model may not reliably detect non-skin images")
            print("• Additional safety measures needed for clinical deployment")
            print("• Consider improving uncertainty quantification methods")
        
        # Recommendations
        print(f"\\n💡 RECOMMENDATIONS")
        print("-" * 25)
        
        if best_auroc < 0.8:
            print("• Consider deeper uncertainty quantification methods")
            print("• Explore ensemble methods for better uncertainty estimates")
            print("• Add more diverse training data")
        
        if 'mutual_info' in results and results['mutual_info'] is not None:
            if results['mutual_info']['auroc'] > 0.8:
                print("• Mutual information shows promise - consider as primary OOD metric")
            
        print("• Implement confidence thresholding for clinical safety")
        print("• Regular monitoring of prediction confidence in deployment")
        
        return {
            'summary': {
                'total_id_samples': total_id,
                'total_ood_samples': total_ood,
                'best_method': best_method,
                'best_auroc': best_auroc,
                'performance_level': 'excellent' if best_auroc >= 0.9 else
                                  'good' if best_auroc >= 0.8 else
                                  'moderate' if best_auroc >= 0.7 else 'poor'
            },
            'detailed_results': results,
            'recommendations': []
        }
    
    def run_complete_ood_evaluation(self, num_ood_samples=200, num_id_samples=500, 
                                   num_mc_samples=50, save_visualizations=True):
        """
        Run complete OOD detection evaluation.
        
        Args:
            num_ood_samples: Number of OOD samples to generate per type
            num_id_samples: Number of ID samples to use
            num_mc_samples: Number of MC samples for uncertainty
            save_visualizations: Whether to save visualization plots
        """
        print("🔍 Starting complete OOD detection evaluation")
        print("="*60)
        
        # Step 1: Create OOD samples
        ood_samples = self.create_ood_samples(
            num_samples_per_type=num_ood_samples // 4,  # 4 types
            image_size=(224, 224)
        )
        
        # Step 2: Get ID samples
        id_samples = self.get_id_samples('test', num_samples=num_id_samples)
        
        # Step 3: Evaluate OOD detection
        evaluation_results = self.evaluate_ood_detection(
            id_samples, ood_samples, num_mc_samples
        )
        
        # Step 4: Generate report
        report = self.generate_ood_report(evaluation_results)
        
        # Step 5: Create visualizations
        if save_visualizations:
            viz_path = os.path.join(self.results_dir, 'ood_detection_analysis.png')
            self.create_ood_visualizations(evaluation_results, save_path=viz_path)
        
        # Step 6: Save results
        results_path = os.path.join(self.results_dir, 'ood_detection_results.pkl')
        with open(results_path, 'wb') as f:
            pickle.dump({
                'evaluation_results': evaluation_results,
                'report': report,
                'ood_samples': ood_samples,
                'id_samples': id_samples
            }, f)
        
        print(f"\\n💾 OOD evaluation complete! Results saved to: {self.results_dir}")
        
        return evaluation_results, report


if __name__ == "__main__":
    print("Out-of-Distribution Detection Demo")
    print("This module evaluates the model's ability to detect non-skin images.")
    print("To use:")
    print("1. Train a model using train_models.py")
    print("2. Load the trained model")
    print("3. Create an OODDetector instance")
    print("4. Run OOD evaluation")
    
    # Example usage would be:
    # detector = OODDetector(trained_model, generators, preprocessing_objects)
    # results, report = detector.run_complete_ood_evaluation()