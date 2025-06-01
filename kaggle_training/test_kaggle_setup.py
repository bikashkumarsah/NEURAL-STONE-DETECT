#!/usr/bin/env python3
"""
Test script to debug Kaggle environment and dataset structure
Run this first to understand your environment before training
"""

import os
import sys

def explore_kaggle_environment():
    """Explore the Kaggle environment structure"""
    print("KAGGLE ENVIRONMENT EXPLORER")
    print("=" * 50)
    
    # Check if we're in Kaggle
    if os.path.exists('/kaggle'):
        print("✅ Running in Kaggle environment")
        
        # Explore input directories
        print("\n📁 Input directories:")
        input_path = '/kaggle/input'
        if os.path.exists(input_path):
            for item in os.listdir(input_path):
                item_path = os.path.join(input_path, item)
                if os.path.isdir(item_path):
                    print(f"  📂 {item}/")
                    # Show contents of each input directory
                    try:
                        contents = os.listdir(item_path)[:10]  # Show first 10 items
                        for content in contents:
                            content_path = os.path.join(item_path, content)
                            if os.path.isdir(content_path):
                                print(f"    📂 {content}/")
                            else:
                                print(f"    📄 {content}")
                        if len(os.listdir(item_path)) > 10:
                            print(f"    ... and {len(os.listdir(item_path)) - 10} more items")
                    except PermissionError:
                        print("    ❌ Permission denied")
                else:
                    print(f"  📄 {item}")
        
        # Working directory
        print(f"\n💼 Working directory: /kaggle/working")
        working_contents = os.listdir('/kaggle/working')
        print(f"   Contents: {working_contents}")
        
    else:
        print("❌ Not running in Kaggle environment")
        print(f"Current directory: {os.getcwd()}")
        print(f"Directory contents: {os.listdir('.')}")

def find_dataset():
    """Find the dataset in the environment"""
    print("\n🔍 DATASET SEARCH")
    print("=" * 50)
    
    # Look for common dataset indicators
    dataset_indicators = ['train', 'valid', 'test', 'data.yaml', 'images', 'labels']
    found_datasets = []
    
    if os.path.exists('/kaggle/input'):
        for root, dirs, files in os.walk('/kaggle/input'):
            for indicator in dataset_indicators:
                if indicator in dirs or indicator in files:
                    found_datasets.append(root)
                    break
    else:
        # Local environment
        for root, dirs, files in os.walk('.'):
            if any(indicator in dirs or indicator in files for indicator in dataset_indicators):
                found_datasets.append(root)
    
    # Remove duplicates and show results
    found_datasets = list(set(found_datasets))
    
    if found_datasets:
        print("✅ Potential dataset locations found:")
        for dataset_path in found_datasets:
            print(f"  📍 {dataset_path}")
            
            # Show structure of each potential dataset
            try:
                contents = os.listdir(dataset_path)
                train_found = 'train' in contents
                valid_found = 'valid' in contents or 'validation' in contents
                test_found = 'test' in contents
                yaml_found = any(f.endswith('.yaml') or f.endswith('.yml') for f in contents)
                
                print(f"    📊 Structure analysis:")
                print(f"      - train/ folder: {'✅' if train_found else '❌'}")
                print(f"      - valid/ folder: {'✅' if valid_found else '❌'}")
                print(f"      - test/ folder: {'✅' if test_found else '❌'}")
                print(f"      - YAML config: {'✅' if yaml_found else '❌'}")
                
                # If train folder exists, check its structure
                if train_found:
                    train_path = os.path.join(dataset_path, 'train')
                    train_contents = os.listdir(train_path)
                    images_found = 'images' in train_contents
                    labels_found = 'labels' in train_contents
                    print(f"      - train/images/: {'✅' if images_found else '❌'}")
                    print(f"      - train/labels/: {'✅' if labels_found else '❌'}")
                    
                    if images_found:
                        images_path = os.path.join(train_path, 'images')
                        image_count = len([f for f in os.listdir(images_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                        print(f"      - Image count in train: {image_count}")
                    
                    if labels_found:
                        labels_path = os.path.join(train_path, 'labels')
                        label_count = len([f for f in os.listdir(labels_path) if f.endswith('.txt')])
                        print(f"      - Label count in train: {label_count}")
                        
            except Exception as e:
                print(f"    ❌ Error analyzing {dataset_path}: {e}")
    else:
        print("❌ No dataset locations found")

def check_python_environment():
    """Check Python environment and dependencies"""
    print("\n🐍 PYTHON ENVIRONMENT")
    print("=" * 50)
    
    print(f"Python version: {sys.version}")
    print(f"Platform: {sys.platform}")
    
    # Check key dependencies
    dependencies = ['torch', 'torchvision', 'cv2', 'PIL', 'numpy', 'pandas', 'sklearn', 'matplotlib']
    
    for dep in dependencies:
        try:
            __import__(dep)
            print(f"✅ {dep} - available")
        except ImportError:
            print(f"❌ {dep} - missing")

def show_gpu_info():
    """Show GPU information if available"""
    print("\n🖥️  GPU INFORMATION")
    print("=" * 50)
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA available")
            print(f"GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
        else:
            print("❌ CUDA not available - will use CPU")
    except ImportError:
        print("❌ PyTorch not available")

def main():
    """Main function to run all tests"""
    print("🧪 KAGGLE SETUP TESTER")
    print("=" * 60)
    
    explore_kaggle_environment()
    find_dataset()
    check_python_environment()
    show_gpu_info()
    
    print("\n" + "=" * 60)
    print("✅ Setup test completed!")
    print("If you see your dataset above, you're ready to run train_models.py")
    print("=" * 60)

if __name__ == "__main__":
    main() 