# Kidney Stone Detection - Updated Model Architecture

## Overview
Updated the AI model training pipeline to include:
1. **AlexNet Counting Model**: Predicts the number of kidney stones instead of binary classification
2. **Sequential Training**: AlexNet trains for 100 epochs first, then VIT-DETR training begins
3. **Removed**: Old VIT model and binary classification AlexNet model

## Changes Made

### 1. New AlexNet Counting Model (`alexnet_counting_model.py`)
- **Task**: Regression to count kidney stones (0, 1, 2, 3, etc.)
- **Dataset**: Reads YOLO annotation files and counts the number of annotations per image
- **Architecture**: Modified AlexNet with ReLU output layer to ensure non-negative counts
- **Loss Function**: MSE Loss for regression
- **Metrics**: Mean Absolute Error (MAE) and Root Mean Square Error (RMSE)
- **Training**: 100 epochs with learning rate scheduling
- **Output**: Single value representing predicted count of kidney stones

### 2. Updated Training Pipeline (`train_models.py`)
- **Sequential Training Order**:
  1. AlexNet Counting: 100 epochs
  2. VIT-DETR: 50 epochs  
  3. Faster R-CNN: 20 epochs (optional)
- **Environment Detection**: Automatic Kaggle vs local environment setup
- **Error Handling**: Continue training even if one model fails
- **Results Tracking**: Comprehensive JSON output with timing and status

### 3. Removed Files
- `vit_model.py` - Old VIT model
- `alexnet_model.py` - Old binary classification AlexNet

### 4. Frontend Updates (`ModelDetection.js`)
- **Display**: Shows kidney stone count instead of binary classification
- **UI**: Updated chip to show "X Kidney Stones Detected"
- **Details**: Shows both raw prediction and rounded count
- **Mock Data**: Updated for development testing

### 5. Backend Updates (`app.py`)
- **AlexNet Endpoint**: Modified to handle counting output
- **Response Format**: Added `count` field alongside `confidence`
- **Cross-Validation**: Compares R-CNN detections with AlexNet count
- **Debug Info**: Enhanced logging for counting predictions

### 6. Updated Dependencies (`requirements.txt`)
- Added transformers for VIT-DETR
- Added timm for vision transformer models
- Updated versions for compatibility

## Model Specifications

### AlexNet Counting
```python
Input: 256x256 RGB images
Output: Single float value (count of kidney stones)
Loss: MSE Loss
Optimizer: Adam with weight decay
Epochs: 100
Batch Size: 16
Learning Rate: 0.001 with step scheduling
```

### VIT-DETR
```python
Model: Vision Transformer with DETR object detection head
Task: Object detection with bounding boxes
Input: Variable size images (resized to fit)
Output: Bounding boxes + confidence scores
Epochs: 50
Batch Size: 4 (Kaggle) / 8 (Local)
Learning Rate: 1e-4
```

### Training Sequence
1. **Phase 1**: AlexNet Counting (100 epochs)
   - Learns to count kidney stones from annotation files
   - Provides overall count estimation
   
2. **Phase 2**: VIT-DETR (50 epochs)  
   - Learns precise localization
   - Provides bounding box predictions
   
3. **Phase 3**: Faster R-CNN (20 epochs, optional)
   - Alternative object detection approach
   - Comparison baseline

## Dataset Processing
- **Counting Labels**: Automatically generated from YOLO annotation files
- **Count Range**: Capped at 10 stones maximum for normalization
- **Augmentations**: Random rotation, flip, color jitter for AlexNet
- **Validation**: Cross-validation between R-CNN detections and AlexNet counts

## Usage

### Kaggle Training
```bash
python train_models.py
```

### Local Training  
```bash
python train_models.py
```

### Model Inference
```python
# AlexNet Counting
count = alexnet_model(image_tensor)
predicted_count = max(0, count.item())

# Results comparison
rcnn_detections = len(rcnn_results['detections'])
alexnet_count = round(predicted_count)
```

## Results Format

### API Response
```json
{
  "results": {
    "rcnn": {
      "detected": true,
      "confidence": 0.87,
      "detections": [...],
      "processingTime": 1.2
    },
    "alexnet": {
      "detected": true,
      "confidence": 2.3,
      "count": 2,
      "processingTime": 0.3
    }
  }
}
```

### Frontend Display
- **R-CNN**: Bounding boxes with detection numbers
- **AlexNet**: "2 Kidney Stones Detected" with raw prediction value
- **Legend**: Numbered circles for each detection
- **Comparison**: Both localization and counting information

## Key Benefits
1. **Complementary Information**: Location (R-CNN) + Count (AlexNet)
2. **Robust Validation**: Two different approaches for verification
3. **Clinical Relevance**: Doctors need both location and quantity
4. **Efficient Training**: Sequential rather than parallel training
5. **Scalable**: Easy to add more counting classes or modify ranges

## Next Steps
1. Train on Kaggle with full dataset
2. Evaluate counting accuracy vs manual annotations  
3. Fine-tune count prediction thresholds
4. Consider ensemble methods for final predictions
5. Add confidence intervals for count predictions 