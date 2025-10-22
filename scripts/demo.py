#!/usr/bin/env python3
"""
Multi-Modal Skin Lesion Classification with Uncertainty Quantification
Complete Demonstration Script

This script demonstrates the full pipeline:
1. Data preprocessing
2. Model training (both multi-modal and baseline)
3. Uncertainty analysis
4. Out-of-distribution detection
5. Results visualization and reporting

Run this script to see the complete system in action!
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Import our custom modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.multimodal_model import MultiModalBayesianModel, create_baseline_cnn_model
from src.data.data_generators import create_data_generators
from src.utils.train_models import ModelTrainer
from src.analysis.uncertainty_analysis import UncertaintyAnalyzer
from src.analysis.ood_detection import OODDetector

class SkinLesionDemo:
    """
    Complete demonstration of the multi-modal skin lesion classification system.
    """
    
    def __init__(self, quick_demo=True):
        """
        Initialize the demo.
        
        Args:
            quick_demo: If True, use smaller parameters for faster execution
        """
        self.quick_demo = quick_demo
        self.results = {}
        
        if quick_demo:
            self.config = {
                'batch_size': 8,
                'image_size': (224, 224),
                'epochs': 3,  # Very few epochs for demo
                'learning_rate': 1e-4,
                'early_stopping_patience': 2,
                'reduce_lr_patience': 1,
                'min_lr': 1e-7,
                'augment_training': False,  # Faster without augmentation
                'use_class_weights': True,
                'save_best_models': True,
                'uncertainty_samples': 20,  # Fewer samples for speed
                'ood_samples': 50,  # Fewer OOD samples
                'id_samples': 200   # Fewer ID samples
            }
            print("🚀 Running QUICK DEMO mode (fast but less accurate results)")
        else:
            self.config = {
                'batch_size': 16,
                'image_size': (224, 224),
                'epochs': 20,  # More epochs for better results
                'learning_rate': 1e-4,
                'early_stopping_patience': 8,
                'reduce_lr_patience': 4,
                'min_lr': 1e-7,
                'augment_training': True,
                'use_class_weights': True,
                'save_best_models': True,
                'uncertainty_samples': 100,
                'ood_samples': 200,
                'id_samples': 500
            }
            print("🎯 Running FULL DEMO mode (slower but more accurate results)")
        
        print(f"Demo configuration: {self.config}")
        
    def run_complete_demo(self):
        """
        Run the complete demonstration pipeline.
        """
        print("\\n" + "="*80)
        print("🏥 MULTI-MODAL SKIN LESION CLASSIFICATION DEMO")
        print("="*80)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\\nThis demo showcases:")
        print("📊 Multi-modal learning (images + metadata)")
        print("🎯 Uncertainty quantification for clinical safety")
        print("🔍 Out-of-distribution detection")
        print("📈 Comprehensive evaluation and analysis")
        
        try:
            # Step 1: Data preprocessing
            self.step_1_preprocessing()
            
            # Step 2: Model training
            self.step_2_training()
            
            # Step 3: Uncertainty analysis
            self.step_3_uncertainty_analysis()
            
            # Step 4: OOD detection
            self.step_4_ood_detection()
            
            # Step 5: Final summary
            self.step_5_summary()
            
            print("\\n🎉 DEMO COMPLETED SUCCESSFULLY!")
            return self.results
            
        except Exception as e:
            print(f"\\n❌ Demo failed with error: {str(e)}")
            print("\\nTroubleshooting tips:")
            print("1. Check if all dependencies are installed")
            print("2. Verify HAM10000 dataset is present and accessible")
            print("3. Ensure sufficient disk space for results")
            print("4. Check Python environment and package versions")
            raise e
    
    def step_1_preprocessing(self):
        """Step 1: Data preprocessing and preparation."""
        print("\\n" + "="*60)
        print("STEP 1: DATA PREPROCESSING")
        print("="*60)
        
        print("Checking data availability...")
        
        # Check for required files
        data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
        required_files = [
            os.path.join(data_dir, 'full_dataset.csv'),
            os.path.join(data_dir, 'train_data.csv'),
            os.path.join(data_dir, 'val_data.csv'),
            os.path.join(data_dir, 'test_data.csv'),
            os.path.join(data_dir, 'preprocessing_objects.pkl')
        ]
        
        missing_files = []
        for file in required_files:
            if not os.path.exists(file):
                missing_files.append(file)
        
        if missing_files:
            print(f"⚠️  Missing files: {missing_files}")
            print("Running preprocessing...")
            
            # Import and run preprocessing
            import subprocess
            preprocess_script = os.path.join(os.path.dirname(__file__), '..', 'src', 'data', 'preprocess.py')
            result = subprocess.run(['python', preprocess_script], 
                                  capture_output=True, text=True)
            
            if result.returncode != 0:
                raise RuntimeError(f"Preprocessing failed: {result.stderr}")
            
            print("✅ Preprocessing completed successfully")
        else:
            print("✅ All data files found, preprocessing already completed")
        
        # Load and display data statistics
        df = pd.read_csv(os.path.join(data_dir, 'full_dataset.csv'))
        print(f"\\n📊 Dataset Statistics:")
        print(f"Total samples: {len(df):,}")
        print(f"Classes: {df['dx'].nunique()}")
        print(f"Class distribution:")
        print(df['dx'].value_counts())
        
        self.results['preprocessing'] = {
            'total_samples': len(df),
            'num_classes': df['dx'].nunique(),
            'class_distribution': df['dx'].value_counts().to_dict()
        }
    
    def step_2_training(self):
        """Step 2: Model training."""
        print("\\n" + "="*60)
        print("STEP 2: MODEL TRAINING")
        print("="*60)
        
        print("Initializing trainer...")
        trainer = ModelTrainer(config=self.config)
        
        print("Training models (this may take a while)...")
        training_results = trainer.run_full_training()
        
        # Store training results
        self.results['training'] = {
            'multimodal_accuracy': training_results['multimodal'].get('test_accuracy'),
            'baseline_accuracy': training_results['baseline'].get('test_accuracy'),
            'improvement': (training_results['multimodal'].get('test_accuracy', 0) - 
                          training_results['baseline'].get('test_accuracy', 0)) * 100
        }
        
        # Store models for further analysis
        self.trained_models = training_results
        self.generators = trainer.generators
        self.preprocessing_objects = trainer.preprocessing_objects
        
        print("\\n✅ Training completed!")
        print(f"Multi-modal accuracy: {self.results['training']['multimodal_accuracy']:.4f}")
        print(f"Baseline accuracy: {self.results['training']['baseline_accuracy']:.4f}")
        print(f"Improvement: {self.results['training']['improvement']:.2f} percentage points")
    
    def step_3_uncertainty_analysis(self):
        """Step 3: Uncertainty analysis."""
        print("\\n" + "="*60)
        print("STEP 3: UNCERTAINTY ANALYSIS")
        print("="*60)
        
        print("Setting up uncertainty analyzer...")
        multimodal_model = self.trained_models['multimodal']['model']
        
        analyzer = UncertaintyAnalyzer(
            model=multimodal_model,
            generators=self.generators,
            preprocessing_objects=self.preprocessing_objects,
            results_dir='./demo_uncertainty_results'
        )
        
        print("Running uncertainty analysis...")
        uncertainty_results, uncertainty_report = analyzer.run_complete_analysis(
            'test', 
            num_mc_samples=self.config['uncertainty_samples'],
            save_visualizations=True
        )
        
        # Store uncertainty results
        basic_stats = uncertainty_report['basic_stats']
        self.results['uncertainty'] = {
            'accuracy': basic_stats['accuracy'],
            'mean_uncertainty': basic_stats['mean_uncertainty'],
            'mean_confidence': basic_stats['mean_confidence'],
            'calibration_ece': uncertainty_report['calibration']['overall']['ece']
        }
        
        print("\\n✅ Uncertainty analysis completed!")
        print(f"Overall accuracy: {basic_stats['accuracy']:.4f}")
        print(f"Mean uncertainty: {basic_stats['mean_uncertainty']:.4f}")
        print(f"Calibration ECE: {uncertainty_report['calibration']['overall']['ece']:.4f}")
    
    def step_4_ood_detection(self):
        """Step 4: Out-of-distribution detection."""
        print("\\n" + "="*60)
        print("STEP 4: OUT-OF-DISTRIBUTION DETECTION")
        print("="*60)
        
        print("Setting up OOD detector...")
        multimodal_model = self.trained_models['multimodal']['model']
        
        detector = OODDetector(
            model=multimodal_model,
            generators=self.generators,
            preprocessing_objects=self.preprocessing_objects,
            results_dir='./demo_ood_results'
        )
        
        print("Running OOD detection evaluation...")
        ood_results, ood_report = detector.run_complete_ood_evaluation(
            num_ood_samples=self.config['ood_samples'],
            num_id_samples=self.config['id_samples'],
            num_mc_samples=self.config['uncertainty_samples'],
            save_visualizations=True
        )
        
        # Store OOD results
        summary = ood_report['summary']
        self.results['ood_detection'] = {
            'best_method': summary['best_method'],
            'best_auroc': summary['best_auroc'],
            'performance_level': summary['performance_level']
        }
        
        print("\\n✅ OOD detection analysis completed!")
        print(f"Best method: {summary['best_method']}")
        print(f"Best AUROC: {summary['best_auroc']:.4f}")
        print(f"Performance: {summary['performance_level']}")
    
    def step_5_summary(self):
        """Step 5: Final summary and conclusions."""
        print("\\n" + "="*60)
        print("STEP 5: FINAL SUMMARY & CONCLUSIONS")
        print("="*60)
        
        # Create summary visualization
        self.create_summary_visualization()
        
        print("\\n📋 RESEARCH FINDINGS SUMMARY:")
        print("-" * 40)
        
        # Multi-modal vs Baseline
        improvement = self.results['training']['improvement']
        print(f"\\n🔬 MULTI-MODAL LEARNING:")
        print(f"  • Baseline CNN accuracy: {self.results['training']['baseline_accuracy']:.4f}")
        print(f"  • Multi-modal accuracy:  {self.results['training']['multimodal_accuracy']:.4f}")
        print(f"  • Metadata improvement:  {improvement:.2f} percentage points")
        
        if improvement > 0:
            print(f"  ✅ Metadata provides measurable benefit!")
        else:
            print(f"  ⚠️  Metadata benefit unclear (may need more training)")
        
        # Uncertainty Quality
        ece = self.results['uncertainty']['calibration_ece']
        print(f"\\n🎯 UNCERTAINTY QUANTIFICATION:")
        print(f"  • Mean uncertainty: {self.results['uncertainty']['mean_uncertainty']:.4f}")
        print(f"  • Mean confidence:  {self.results['uncertainty']['mean_confidence']:.4f}")
        print(f"  • Calibration ECE:  {ece:.4f}")
        
        if ece < 0.05:
            print(f"  ✅ Well calibrated model (ECE < 0.05)")
        elif ece < 0.1:
            print(f"  ⚠️  Moderately calibrated (ECE < 0.1)")
        else:
            print(f"  ❌ Poorly calibrated (ECE ≥ 0.1)")
        
        # OOD Detection
        ood_auroc = self.results['ood_detection']['best_auroc']
        print(f"\\n🔍 OUT-OF-DISTRIBUTION DETECTION:")
        print(f"  • Best method: {self.results['ood_detection']['best_method']}")
        print(f"  • Best AUROC:  {ood_auroc:.4f}")
        print(f"  • Performance: {self.results['ood_detection']['performance_level']}")
        
        if ood_auroc >= 0.8:
            print(f"  ✅ Good OOD detection capability")
        else:
            print(f"  ⚠️  OOD detection needs improvement")
        
        # Clinical Implications
        print(f"\\n🏥 CLINICAL IMPLICATIONS:")
        print("-" * 30)
        
        if improvement > 0 and ece < 0.1 and ood_auroc >= 0.7:
            print("✅ Model shows promise for clinical deployment:")
            print("  • Metadata improves accuracy")
            print("  • Uncertainty estimates are reasonably calibrated")
            print("  • Can detect some non-skin images")
            print("  • Recommend further validation on diverse datasets")
        else:
            print("⚠️  Model needs further development before clinical use:")
            if improvement <= 0:
                print("  • Metadata benefit unclear - investigate feature engineering")
            if ece >= 0.1:
                print("  • Uncertainty poorly calibrated - consider calibration methods")
            if ood_auroc < 0.7:
                print("  • OOD detection insufficient - improve uncertainty methods")
        
        # Research Contributions
        print(f"\\n📈 RESEARCH CONTRIBUTIONS:")
        print("-" * 35)
        print("✅ Implemented multi-modal learning for skin lesion classification")
        print("✅ Quantified metadata contribution to classification performance")
        print("✅ Comprehensive uncertainty quantification framework")
        print("✅ Out-of-distribution detection evaluation")
        print("✅ Clinical safety analysis and recommendations")
        
        # Next Steps
        print(f"\\n🚧 RECOMMENDED NEXT STEPS:")
        print("-" * 35)
        print("1. Train with more epochs for better performance")
        print("2. Experiment with advanced architectures (EfficientNet, Vision Transformers)")
        print("3. Implement ensemble methods for better uncertainty")
        print("4. Collect more diverse training data")
        print("5. Validate on external datasets")
        print("6. Clinical validation studies")
        
        print(f"\\n📁 RESULTS SAVED TO:")
        print("-" * 25)
        print(f"• Training results: ./results/")
        print(f"• Uncertainty analysis: ./demo_uncertainty_results/")
        print(f"• OOD detection: ./demo_ood_results/")
        print(f"• Summary plot: ./demo_summary.png")
    
    def create_summary_visualization(self):
        """Create a comprehensive summary visualization."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Multi-Modal Skin Lesion Classification Demo Results', fontsize=16)
        
        # 1. Model Performance Comparison
        models = ['Baseline CNN', 'Multi-Modal']
        accuracies = [
            self.results['training']['baseline_accuracy'],
            self.results['training']['multimodal_accuracy']
        ]
        
        bars = axes[0, 0].bar(models, accuracies, color=['red', 'blue'], alpha=0.7)
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Model Performance Comparison')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{acc:.3f}', ha='center', va='bottom')
        
        # 2. Uncertainty Statistics
        uncertainty_metrics = ['Mean Uncertainty', 'Mean Confidence', 'Calibration ECE']
        uncertainty_values = [
            self.results['uncertainty']['mean_uncertainty'],
            self.results['uncertainty']['mean_confidence'],
            self.results['uncertainty']['calibration_ece']
        ]
        
        axes[0, 1].bar(uncertainty_metrics, uncertainty_values, color='green', alpha=0.7)
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].set_title('Uncertainty Quality Metrics')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Performance Summary
        metrics = ['Metadata\\nImprovement', 'Calibration\\nQuality', 'OOD Detection\\nAUROC']
        values = [
            max(0, self.results['training']['improvement'] / 5.0),  # Scale to 0-1
            1 - self.results['uncertainty']['calibration_ece'],  # Invert ECE
            self.results['ood_detection']['best_auroc']
        ]
        colors = ['purple', 'orange', 'brown']
        
        bars = axes[1, 0].bar(metrics, values, color=colors, alpha=0.7)
        axes[1, 0].set_ylabel('Normalized Score')
        axes[1, 0].set_title('Overall System Performance')
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add value labels
        raw_values = [
            self.results['training']['improvement'],
            self.results['uncertainty']['calibration_ece'],
            self.results['ood_detection']['best_auroc']
        ]
        labels = [f'{val:.2f}pp', f'{val:.3f}', f'{val:.3f}']
        
        for bar, label in zip(bars, labels):
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           label, ha='center', va='bottom', fontsize=10)
        
        # 4. Summary Text
        summary_text = f"""DEMO SUMMARY
        
Dataset: HAM10000 ({self.results['preprocessing']['total_samples']:,} samples)
Classes: {self.results['preprocessing']['num_classes']}

Multi-Modal vs Baseline:
• Improvement: {self.results['training']['improvement']:.2f}pp
• Status: {'✅ Beneficial' if self.results['training']['improvement'] > 0 else '⚠️ Unclear'}

Uncertainty Quality:
• Calibration ECE: {self.results['uncertainty']['calibration_ece']:.3f}
• Status: {'✅ Good' if self.results['uncertainty']['calibration_ece'] < 0.1 else '⚠️ Poor'}

OOD Detection:
• Best AUROC: {self.results['ood_detection']['best_auroc']:.3f}
• Status: {'✅ Good' if self.results['ood_detection']['best_auroc'] >= 0.8 else '⚠️ Moderate' if self.results['ood_detection']['best_auroc'] >= 0.7 else '❌ Poor'}
Configuration: {'Quick Demo' if self.quick_demo else 'Full Demo'}
        """
        
        axes[1, 1].text(0.05, 0.95, summary_text, transform=axes[1, 1].transAxes,
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('./demo_summary.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Main function to run the demo."""
    print("Multi-Modal Skin Lesion Classification Demo")
    print("=" * 50)
    
    # Check for quick demo mode
    quick_mode = '--quick' in sys.argv or '-q' in sys.argv
    
    if quick_mode:
        print("Running in QUICK mode (use --full for complete demo)")
    else:
        print("Running in FULL mode (use --quick for faster demo)")
        
    # Run the demo
    demo = SkinLesionDemo(quick_demo=quick_mode)
    results = demo.run_complete_demo()
    
    return results


if __name__ == "__main__":
    results = main()