#!/usr/bin/env python3
"""
Quick verification script to test the reorganized project structure.
"""

import sys
import os

# Add the project root to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def test_imports():
    """Test that all modules can be imported correctly."""
    try:
        print("Testing imports...")
        
        # Test model imports
        from src.models.multimodal_model import MultiModalBayesianModel, create_baseline_cnn_model
        print("✅ Model imports successful")
        
        # Test data imports
        from src.data.data_generators import create_data_generators
        print("✅ Data generator imports successful")
        
        # Test utils imports
        from src.utils.train_models import ModelTrainer
        print("✅ Training utilities imports successful")
        
        # Test analysis imports
        from src.analysis.uncertainty_analysis import UncertaintyAnalyzer
        from src.analysis.ood_detection import OODDetector
        print("✅ Analysis tools imports successful")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def check_file_structure():
    """Check that the expected file structure exists."""
    print("\nChecking file structure...")
    
    project_root = os.path.join(os.path.dirname(__file__), '..')
    
    expected_structure = {
        'src': ['__init__.py'],
        'src/models': ['__init__.py', 'multimodal_model.py'],
        'src/data': ['__init__.py', 'preprocess.py', 'data_generators.py'],
        'src/utils': ['__init__.py', 'train_models.py'],
        'src/analysis': ['__init__.py', 'uncertainty_analysis.py', 'ood_detection.py'],
        'scripts': ['demo.py', 'verify_structure.py'],
        'data/raw': [],
        'data/processed': [],
        'data/results': []
    }
    
    all_good = True
    
    for dir_path, expected_files in expected_structure.items():
        full_path = os.path.join(project_root, dir_path)
        
        if not os.path.exists(full_path):
            print(f"❌ Directory missing: {dir_path}")
            all_good = False
            continue
        
        print(f"✅ Directory exists: {dir_path}")
        
        for file in expected_files:
            file_path = os.path.join(full_path, file)
            if not os.path.exists(file_path):
                print(f"  ❌ File missing: {dir_path}/{file}")
                all_good = False
            else:
                print(f"  ✅ File exists: {dir_path}/{file}")
    
    return all_good

def check_data_files():
    """Check if processed data files exist."""
    print("\nChecking data files...")
    
    project_root = os.path.join(os.path.dirname(__file__), '..')
    processed_dir = os.path.join(project_root, 'data', 'processed')
    
    expected_files = [
        'full_dataset.csv',
        'train_data.csv',
        'val_data.csv', 
        'test_data.csv',
        'preprocessing_objects.pkl'
    ]
    
    all_exist = True
    
    for file in expected_files:
        file_path = os.path.join(processed_dir, file)
        if os.path.exists(file_path):
            print(f"✅ Data file exists: {file}")
        else:
            print(f"⚠️  Data file missing: {file} (run preprocessing first)")
            all_exist = False
    
    return all_exist

def main():
    """Run all verification checks."""
    print("🔍 VERIFYING PROJECT STRUCTURE")
    print("=" * 50)
    
    # Check file structure
    structure_ok = check_file_structure()
    
    # Check imports
    imports_ok = test_imports()
    
    # Check data files
    data_ok = check_data_files()
    
    print("\n" + "=" * 50)
    print("VERIFICATION SUMMARY")
    print("=" * 50)
    
    if structure_ok and imports_ok:
        print("✅ Project structure is clean and working!")
        print("✅ All modules can be imported successfully!")
        
        if not data_ok:
            print("⚠️  Data files missing - run preprocessing:")
            print("   python src/data/preprocess.py")
        else:
            print("✅ All data files present!")
            
        print("\n🚀 Ready to run:")
        print("   python scripts/demo.py --quick")
        
    else:
        print("❌ Issues found with project structure")
        
        if not structure_ok:
            print("  - Missing files or directories")
        if not imports_ok:
            print("  - Import errors - check Python path")

if __name__ == "__main__":
    main()