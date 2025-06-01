#!/usr/bin/env python3
"""
Comprehensive training script for Kidney Stone Detection
Trains both R-CNN and AlexNet models and saves results for web deployment
KAGGLE-COMPATIBLE VERSION
"""

import os
import sys
import json
import time
from pathlib import Path

# Import our custom modules
from data_preprocessing import DataPreprocessor
from rcnn_model import main as train_rcnn
from alexnet_model import main as train_alexnet

def detect_environment():
    """Detect if running in Kaggle and set appropriate paths"""
    if os.path.exists('/kaggle'):
        print("Detected Kaggle environment")
        # In Kaggle, input data is in /kaggle/input and we write to /kaggle/working
        
        # Find the actual dataset directory by looking for YOLO structure
        data_path = None
        for root, dirs, files in os.walk('/kaggle/input'):
            # Look for YOLO dataset structure (train, valid, test folders + data.yaml)
            if all(folder in dirs for folder in ['train', 'valid', 'test']) and \
               any(f.endswith('.yaml') or f.endswith('.yml') for f in files):
                data_path = root
                print(f"Found YOLO dataset at: {data_path}")
                break
        
        if not data_path:
            # Fallback: look for any directory with train/valid/test
            for root, dirs, files in os.walk('/kaggle/input'):
                if 'train' in dirs and ('valid' in dirs or 'validation' in dirs):
                    data_path = root
                    print(f"Found dataset (fallback) at: {data_path}")
                    break
        
        if not data_path:
            # Last resort: use first subdirectory
            input_dirs = [d for d in os.listdir('/kaggle/input') if os.path.isdir(f'/kaggle/input/{d}')]
            if input_dirs:
                data_path = f'/kaggle/input/{input_dirs[0]}'
                print(f"Using first input directory: {data_path}")
            else:
                data_path = '/kaggle/input'
                print(f"Using default input path: {data_path}")
        
        output_path = '/kaggle/working'
        working_dir = '/kaggle/working'
    else:
        print("Detected local environment")
        data_path = '.'
        output_path = '.'
        working_dir = '.'
    
    print(f"Data path: {data_path}")
    print(f"Output path: {output_path}")
    print(f"Working directory: {working_dir}")
    
    return data_path, output_path, working_dir

def setup_environment():
    """Setup the training environment"""
    print("Setting up training environment...")
    
    # Create necessary directories in the current working directory
    directories = [
        'processed_data',
        'models',
        'results',
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {os.path.abspath(directory)}")
    
    print("Environment setup completed!")

def preprocess_data(data_path, output_path):
    """Preprocess the kidney stone dataset"""
    print("\n" + "="*50)
    print("STEP 1: DATA PREPROCESSING")
    print("="*50)
    
    processed_data_path = os.path.join(output_path, 'processed_data')
    
    if os.path.exists(processed_data_path) and len(os.listdir(processed_data_path)) > 0:
        print("Processed data already exists. Skipping preprocessing...")
        return True
    
    try:
        # Initialize data preprocessor
        preprocessor = DataPreprocessor(
            data_path=data_path,  # Dataset location
            output_path=processed_data_path
        )
        
        # Process all data formats
        preprocessor.process_all()
        
        print("Data preprocessing completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error in data preprocessing: {e}")
        import traceback
        traceback.print_exc()
        return False

def train_rcnn_model(working_dir):
    """Train the R-CNN model"""
    print("\n" + "="*50)
    print("STEP 2: R-CNN MODEL TRAINING")
    print("="*50)
    
    try:
        # Change to working directory
        original_dir = os.getcwd()
        os.chdir(working_dir)
        
        print("Starting R-CNN training...")
        start_time = time.time()
        
        # Train R-CNN model
        train_rcnn()
        
        training_time = time.time() - start_time
        print(f"R-CNN training completed in {training_time:.2f} seconds!")
        
        # Move results to appropriate directories
        models_dir = os.path.join(working_dir, 'models')
        results_dir = os.path.join(working_dir, 'results')
        
        if os.path.exists('best_rcnn_model.pth'):
            os.rename('best_rcnn_model.pth', os.path.join(models_dir, 'best_rcnn_model.pth'))
        if os.path.exists('final_rcnn_model.pth'):
            os.rename('final_rcnn_model.pth', os.path.join(models_dir, 'final_rcnn_model.pth'))
        if os.path.exists('rcnn_training_history.json'):
            os.rename('rcnn_training_history.json', os.path.join(results_dir, 'rcnn_training_history.json'))
        if os.path.exists('rcnn_training_curves.png'):
            os.rename('rcnn_training_curves.png', os.path.join(results_dir, 'rcnn_training_curves.png'))
        
        # Change back to original directory
        os.chdir(original_dir)
        
        return True
        
    except Exception as e:
        print(f"Error in R-CNN training: {e}")
        import traceback
        traceback.print_exc()
        # Ensure we change back to original directory
        os.chdir(original_dir)
        return False

def train_alexnet_model(working_dir):
    """Train the AlexNet model"""
    print("\n" + "="*50)
    print("STEP 3: ALEXNET MODEL TRAINING")
    print("="*50)
    
    try:
        # Change to working directory
        original_dir = os.getcwd()
        os.chdir(working_dir)
        
        print("Starting AlexNet training...")
        start_time = time.time()
        
        # Train AlexNet model
        train_alexnet()
        
        training_time = time.time() - start_time
        print(f"AlexNet training completed in {training_time:.2f} seconds!")
        
        # Move results to appropriate directories
        models_dir = os.path.join(working_dir, 'models')
        results_dir = os.path.join(working_dir, 'results')
        
        if os.path.exists('best_alexnet_model.pth'):
            os.rename('best_alexnet_model.pth', os.path.join(models_dir, 'best_alexnet_model.pth'))
        if os.path.exists('final_alexnet_model.pth'):
            os.rename('final_alexnet_model.pth', os.path.join(models_dir, 'final_alexnet_model.pth'))
        if os.path.exists('alexnet_training_history.json'):
            os.rename('alexnet_training_history.json', os.path.join(results_dir, 'alexnet_training_history.json'))
        if os.path.exists('alexnet_training_curves.png'):
            os.rename('alexnet_training_curves.png', os.path.join(results_dir, 'alexnet_training_curves.png'))
        if os.path.exists('alexnet_confusion_matrix.png'):
            os.rename('alexnet_confusion_matrix.png', os.path.join(results_dir, 'alexnet_confusion_matrix.png'))
        
        # Change back to original directory
        os.chdir(original_dir)
        
        return True
        
    except Exception as e:
        print(f"Error in AlexNet training: {e}")
        import traceback
        traceback.print_exc()
        # Ensure we change back to original directory
        os.chdir(original_dir)
        return False

def create_model_comparison(working_dir):
    """Create comparison report between models"""
    print("\n" + "="*50)
    print("STEP 4: MODEL COMPARISON")
    print("="*50)
    
    try:
        results_dir = os.path.join(working_dir, 'results')
        
        # Load training histories
        rcnn_history = {}
        alexnet_history = {}
        
        rcnn_history_path = os.path.join(results_dir, 'rcnn_training_history.json')
        if os.path.exists(rcnn_history_path):
            with open(rcnn_history_path, 'r') as f:
                rcnn_history = json.load(f)
        
        alexnet_history_path = os.path.join(results_dir, 'alexnet_training_history.json')
        if os.path.exists(alexnet_history_path):
            with open(alexnet_history_path, 'r') as f:
                alexnet_history = json.load(f)
        
        # Create comparison report
        comparison = {
            'dataset_info': {
                'total_images': 1300,
                'train_split': '70%',
                'validation_split': '15%',
                'test_split': '15%',
                'annotation_format': 'YOLO v8'
            },
            'models': {
                'rcnn': {
                    'type': 'Faster R-CNN with ResNet-50 backbone',
                    'task': 'Object Detection',
                    'input_format': 'Full images with bounding box annotations',
                    'final_val_metrics': rcnn_history.get('val_metrics', [])[-1] if rcnn_history.get('val_metrics') else {},
                    'training_epochs': len(rcnn_history.get('train_losses', [])),
                    'best_val_loss': min(rcnn_history.get('val_losses', [float('inf')])) if rcnn_history.get('val_losses') else None
                },
                'alexnet': {
                    'type': 'Modified AlexNet for Classification',
                    'task': 'Binary Classification',
                    'input_format': 'Cropped image patches (positive/negative)',
                    'final_val_metrics': alexnet_history.get('val_metrics', [])[-1] if alexnet_history.get('val_metrics') else {},
                    'training_epochs': len(alexnet_history.get('train_losses', [])),
                    'best_val_accuracy': max(alexnet_history.get('val_accuracies', [0])) if alexnet_history.get('val_accuracies') else None
                }
            },
            'architecture_details': {
                'rcnn': {
                    'backbone': 'ResNet-50 with Feature Pyramid Network (FPN)',
                    'region_proposal_network': 'RPN with anchor-based detection',
                    'roi_pooling': 'ROI Align for precise feature extraction',
                    'classifier': 'Fast R-CNN head with bounding box regression',
                    'advantages': [
                        'End-to-end object detection',
                        'Precise localization with bounding boxes',
                        'State-of-the-art detection performance',
                        'Pre-trained backbone for transfer learning'
                    ],
                    'disadvantages': [
                        'Higher computational complexity',
                        'Slower inference speed',
                        'Requires more GPU memory'
                    ]
                },
                'alexnet': {
                    'architecture': '8 layers (5 convolutional + 3 fully connected)',
                    'input_size': '224x224 RGB images',
                    'convolution_layers': [
                        'Conv1: 96 filters, 11x11 kernel, stride 4',
                        'Conv2: 256 filters, 5x5 kernel',
                        'Conv3: 384 filters, 3x3 kernel',
                        'Conv4: 384 filters, 3x3 kernel',
                        'Conv5: 256 filters, 3x3 kernel'
                    ],
                    'fully_connected': [
                        'FC1: 4096 neurons',
                        'FC2: 4096 neurons',
                        'FC3: 2 neurons (binary classification)'
                    ],
                    'advantages': [
                        'Fast inference speed',
                        'Lower computational requirements',
                        'Simple and interpretable',
                        'Good for binary classification tasks'
                    ],
                    'disadvantages': [
                        'No localization information',
                        'Requires pre-processing to extract regions',
                        'Less sophisticated than modern architectures',
                        'Potential loss of spatial information'
                    ]
                }
            },
            'training_details': {
                'hardware_requirements': 'GPU recommended (CUDA compatible)',
                'training_time': 'R-CNN: ~2-3 hours, AlexNet: ~1-2 hours (on modern GPU)',
                'memory_requirements': 'R-CNN: 8GB+ VRAM, AlexNet: 4GB+ VRAM',
                'optimization': 'AdamW for R-CNN, Adam for AlexNet',
                'data_augmentation': 'RandomHorizontalFlip, RandomRotation, ColorJitter for AlexNet'
            }
        }
        
        # Save comparison report
        comparison_path = os.path.join(results_dir, 'model_comparison.json')
        with open(comparison_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        
        print("Model comparison report created!")
        return True
        
    except Exception as e:
        print(f"Error creating model comparison: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_deployment_package(working_dir):
    """Create package for web deployment"""
    print("\n" + "="*50)
    print("STEP 5: DEPLOYMENT PACKAGE")
    print("="*50)
    
    try:
        results_dir = os.path.join(working_dir, 'results')
        models_dir = os.path.join(working_dir, 'models')
        
        # Create deployment info
        deployment_info = {
            'models_available': [],
            'model_files': {},
            'performance_data': {},
            'deployment_date': time.strftime('%Y-%m-%d %H:%M:%S'),
            'framework': 'PyTorch',
            'python_version': f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        }
        
        # Check available models
        rcnn_model_path = os.path.join(models_dir, 'best_rcnn_model.pth')
        if os.path.exists(rcnn_model_path):
            deployment_info['models_available'].append('rcnn')
            deployment_info['model_files']['rcnn'] = rcnn_model_path
        
        alexnet_model_path = os.path.join(models_dir, 'best_alexnet_model.pth')
        if os.path.exists(alexnet_model_path):
            deployment_info['models_available'].append('alexnet')
            deployment_info['model_files']['alexnet'] = alexnet_model_path
        
        # Load performance data
        rcnn_history_path = os.path.join(results_dir, 'rcnn_training_history.json')
        if os.path.exists(rcnn_history_path):
            with open(rcnn_history_path, 'r') as f:
                deployment_info['performance_data']['rcnn'] = json.load(f)
        
        alexnet_history_path = os.path.join(results_dir, 'alexnet_training_history.json')
        if os.path.exists(alexnet_history_path):
            with open(alexnet_history_path, 'r') as f:
                deployment_info['performance_data']['alexnet'] = json.load(f)
        
        # Save deployment info
        deployment_path = os.path.join(results_dir, 'deployment_info.json')
        with open(deployment_path, 'w') as f:
            json.dump(deployment_info, f, indent=2)
        
        print(f"Deployment package created with {len(deployment_info['models_available'])} models!")
        return True
        
    except Exception as e:
        print(f"Error creating deployment package: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main training pipeline"""
    print("KIDNEY STONE DETECTION - MODEL TRAINING PIPELINE")
    print("="*60)
    
    start_time = time.time()
    
    # Detect environment and set paths
    data_path, output_path, working_dir = detect_environment()
    
    # Change to working directory
    os.chdir(working_dir)
    
    # Setup environment
    setup_environment()
    
    # Track training results
    training_results = {
        'rcnn': {'trained': False, 'time': 0, 'metrics': {}},
        'alexnet': {'trained': False, 'time': 0, 'metrics': {}},
        'comparison': {}
    }
    
    print("\n" + "=" * 50)
    print("STEP 1: DATA PREPROCESSING")
    print("=" * 50)
    
    # Check if we need to run preprocessing
    processed_data_exists = os.path.exists('processed_data')
    need_preprocessing = True
    
    if processed_data_exists:
        # Check if processed data actually contains samples
        rcnn_images = os.path.join('processed_data', 'rcnn_data', 'images')
        alexnet_pos = os.path.join('processed_data', 'alexnet_data', 'positive')
        alexnet_neg = os.path.join('processed_data', 'alexnet_data', 'negative')
        
        has_rcnn_data = os.path.exists(rcnn_images) and len(os.listdir(rcnn_images)) > 0
        has_alexnet_data = (os.path.exists(alexnet_pos) and len(os.listdir(alexnet_pos)) > 0) or \
                          (os.path.exists(alexnet_neg) and len(os.listdir(alexnet_neg)) > 0)
        
        if has_rcnn_data and has_alexnet_data:
            print("Processed data already exists with samples. Skipping preprocessing...")
            need_preprocessing = False
        else:
            print("Processed data exists but contains no samples. Re-running preprocessing...")
            need_preprocessing = True
    
    if need_preprocessing:
        print("Starting data preprocessing...")
        try:
            preprocessor = DataPreprocessor(data_path, 'processed_data')
            preprocessor.process_all()
            print("✅ Data preprocessing completed successfully!")
        except Exception as e:
            print(f"❌ Data preprocessing failed: {e}")
            return False
    
    # Step 2: Train R-CNN model
    if not train_rcnn_model(working_dir):
        print("R-CNN training failed! Continuing with AlexNet...")
    
    # Step 3: Train AlexNet model
    if not train_alexnet_model(working_dir):
        print("AlexNet training failed!")
    
    # Step 4: Create model comparison
    create_model_comparison(working_dir)
    
    # Step 5: Create deployment package
    create_deployment_package(working_dir)
    
    # Calculate total time
    total_time = time.time() - start_time
    
    print("\n" + "="*60)
    print("TRAINING PIPELINE COMPLETED!")
    print(f"Total training time: {total_time:.2f} seconds ({total_time/60:.1f} minutes)")
    print("="*60)
    
    # Summary
    models_dir = os.path.join(working_dir, 'models')
    results_dir = os.path.join(working_dir, 'results')
    
    model_count = len([f for f in os.listdir(models_dir) if f.endswith('.pth')]) if os.path.exists(models_dir) else 0
    
    print("\nSUMMARY:")
    print(f"- Models trained: {model_count}")
    print(f"- Results saved in: {results_dir}")
    print(f"- Models saved in: {models_dir}")
    print("- Ready for web deployment!")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 