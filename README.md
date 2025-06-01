# Kidney Stone Detection with AI

A comprehensive machine learning project for kidney stone detection using advanced computer vision models. This project implements and compares two different approaches: **R-CNN** for object detection and **AlexNet** for binary classification, along with a modern React web application for model deployment and performance visualization.

## 📊 Dataset Overview

- **Total Images**: 1,300 medical images
- **Annotation Format**: YOLO v8
- **Dataset Split**: 70% Train / 15% Validation / 15% Test
- **Classes**: Kidney Stone detection with bounding box annotations

## 🏗️ Project Structure

```
kidney-stone-detection/
├── kaggle_training/                 # Training scripts for Kaggle
│   ├── data_preprocessing.py        # Data format conversion
│   ├── rcnn_model.py               # R-CNN implementation
│   ├── alexnet_model.py            # AlexNet implementation
│   ├── train_models.py             # Comprehensive training pipeline
│   └── requirements.txt            # Python dependencies
├── kidney-stone-detection-app/     # React frontend application
│   ├── src/
│   │   ├── components/            # Reusable React components
│   │   ├── pages/                 # Application pages
│   │   └── App.js                 # Main application component
│   └── package.json               # Node.js dependencies
├── backend/                        # Flask API server
│   └── app.py                     # Model serving and inference
└── README.md                      # This file
```

## 🤖 AI Models

### 1. Faster R-CNN with ResNet-50 Backbone
- **Architecture**: Two-stage object detection
- **Task**: Object detection with bounding box localization
- **Backbone**: ResNet-50 with Feature Pyramid Network (FPN)
- **Features**:
  - End-to-end object detection
  - Precise localization with bounding boxes
  - State-of-the-art detection performance
  - Pre-trained backbone for transfer learning

### 2. Modified AlexNet
- **Architecture**: 8 layers (5 convolutional + 3 fully connected)
- **Task**: Binary classification (Kidney Stone / No Kidney Stone)
- **Input Size**: 224×224 RGB images
- **Features**:
  - Fast inference speed
  - Lower computational requirements
  - Good for binary classification tasks
  - Simple and interpretable architecture

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Node.js 14+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM
- 4GB+ VRAM (for GPU training)

### 1. Training Models on Kaggle

## 🚀 Training on Kaggle

### Step 1: Upload Dataset
1. Upload your YOLO dataset to Kaggle as a dataset
2. Ensure it has the structure:
   ```
   kidney-stone-dataset/
   ├── train/
   │   ├── images/
   │   └── labels/
   ├── valid/
   │   ├── images/
   │   └── labels/
   ├── test/
   │   ├── images/
   │   └── labels/
   └── data.yaml
   ```

### Step 2: Create Kaggle Notebook
1. Create a new Kaggle notebook
2. Add your dataset as input data
3. Upload all training files from `kaggle_training/` folder:
   - `data_preprocessing.py`
   - `rcnn_model.py`
   - `alexnet_model.py`
   - `train_models.py`
   - `test_kaggle_setup.py`
   - `requirements.txt`

### Step 3: Install Dependencies
```bash
!pip install -r requirements.txt
```

### Step 4: Test Environment (Optional but Recommended)
```bash
!python test_kaggle_setup.py
```
This will help you verify:
- ✅ Dataset structure is correct
- ✅ Environment paths are properly detected
- ✅ All folders contain expected files

### Step 5: Train Models
```bash
!python train_models.py
```

### Step 6: Download Results
After training completes, download these folders:
- `/kaggle/working/models/` - Contains trained model files
- `/kaggle/working/results/` - Contains training metrics and visualizations
- `/kaggle/working/processed_data/` - Contains processed dataset (optional)

### 🔧 Troubleshooting

**Issue: "No training or validation data found!"**
- **Cause**: Dataset path detection failed or data preprocessing was skipped
- **Solution**: The updated script automatically detects YOLO dataset structure
- **Manual Fix**: Run `!python test_kaggle_setup.py` to verify dataset location

**Issue: "Read-only file system" error**
- **Cause**: Trying to write to `/kaggle/input/` instead of `/kaggle/working/`
- **Solution**: Updated script automatically uses correct paths

**Issue: GPU memory error**
- **Reduce batch size** in model training files
- **Enable GPU** in Kaggle notebook settings

**Issue: Training time too long**
- **Reduce epochs** (set to 5-10 for testing)
- **Use smaller subset** of data for initial testing

### 2. Setting Up the Backend

1. **Navigate to the backend directory**:
   ```bash
   cd backend
   ```

2. **Install Python dependencies**:
   ```bash
   pip install flask flask-cors torch torchvision opencv-python pillow numpy
   ```

3. **Place your trained models**:
   - Copy `best_rcnn_model.pth` to `kaggle_training/models/`
   - Copy `best_alexnet_model.pth` to `kaggle_training/models/`
   - Copy training results to `kaggle_training/results/`

4. **Start the Flask server**:
   ```bash
   python app.py
   ```

   The API will be available at `http://localhost:5005`

### 3. Setting Up the Frontend

1. **Navigate to the React app directory**:
   ```bash
   cd kidney-stone-detection-app
   ```

2. **Install Node.js dependencies**:
   ```bash
   npm install
   ```

3. **Start the development server**:
   ```bash
   npm start
   ```

   The application will be available at `http://localhost:3000`

## 🌐 Web Application Features

### Home Page
- Project overview and dataset statistics
- Feature highlights
- Call-to-action buttons

### Model Detection
- Upload medical images for analysis
- Real-time inference with both models
- Visual results with bounding boxes (R-CNN)
- Confidence scores and predictions

### Model Comparison
- Side-by-side comparison of R-CNN vs AlexNet
- Performance metrics comparison
- Architecture differences
- Use case recommendations

### Architecture Details
- Detailed model architectures
- Layer-by-layer breakdown
- Training specifications
- Implementation details

### Performance Analytics
- Training curves and metrics
- Confusion matrices
- Precision, Recall, F1-score
- Model comparison charts

### About
- Project information
- Technical documentation
- Contact information

## 📊 API Endpoints

### Health Check
```http
GET /api/health
```

### R-CNN Prediction
```http
POST /api/predict/rcnn
Content-Type: multipart/form-data

{
  "image": <image_file>,
  "threshold": 0.5
}
```

### AlexNet Prediction
```http
POST /api/predict/alexnet
Content-Type: multipart/form-data

{
  "image": <image_file>
}
```

### Model Information
```http
GET /api/model-info
```

### Performance Data
```http
GET /api/performance-data
```

### Training Images
```http
GET /api/training-images?type=rcnn_curves
```

## 🔧 Model Performance

### R-CNN Results
- **Precision**: [Will be populated after training]
- **Recall**: [Will be populated after training]
- **F1-Score**: [Will be populated after training]
- **mAP**: [Will be populated after training]

### AlexNet Results
- **Accuracy**: [Will be populated after training]
- **Precision**: [Will be populated after training]
- **Recall**: [Will be populated after training]
- **F1-Score**: [Will be populated after training]

## 🔬 Technical Details

### Data Preprocessing
- **YOLO to Pascal VOC**: Conversion for R-CNN training
- **Patch Extraction**: Creating positive/negative samples for AlexNet
- **Data Augmentation**: RandomHorizontalFlip, RandomRotation, ColorJitter
- **Normalization**: ImageNet statistics

### Training Configuration
- **R-CNN**: AdamW optimizer, StepLR scheduler, 20 epochs
- **AlexNet**: Adam optimizer, StepLR scheduler, 50 epochs
- **Batch Size**: 4 (R-CNN), 32 (AlexNet)
- **Learning Rate**: 0.0001 (R-CNN), 0.001 (AlexNet)

### Deployment
- **Backend**: Flask with PyTorch model serving
- **Frontend**: React with Material-UI components
- **Real-time**: WebSocket support for live inference
- **Scalability**: Docker containerization ready

## 📁 File Descriptions

### Training Scripts
- `data_preprocessing.py`: Converts YOLO annotations to different formats
- `rcnn_model.py`: Faster R-CNN implementation and training
- `alexnet_model.py`: AlexNet implementation and training
- `train_models.py`: Complete training pipeline

### Web Application
- `App.js`: Main React application with routing
- `Navbar.js`: Navigation component
- `Home.js`: Landing page with features
- `ModelDetection.js`: Image upload and inference
- `ModelComparison.js`: Model comparison page
- `Architecture.js`: Technical details page
- `Performance.js`: Analytics and metrics
- `About.js`: Project information

### Backend
- `app.py`: Flask API server with model endpoints

## 🚀 Deployment Options

### Local Development
1. Run Flask backend on port 5000
2. Run React frontend on port 3000
3. Models served from local files

### Production Deployment
1. **Docker Containerization**:
   ```dockerfile
   # Build production-ready containers
   docker build -t kidney-stone-backend ./backend
   docker build -t kidney-stone-frontend ./kidney-stone-detection-app
   ```

2. **Cloud Deployment**:
   - AWS EC2/ECS for backend
   - AWS S3 + CloudFront for frontend
   - AWS SageMaker for model serving

3. **Kubernetes**:
   ```yaml
   # Deploy with Kubernetes for scalability
   kubectl apply -f k8s-deployment.yaml
   ```

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce batch size
   - Use CPU instead of GPU
   - Implement gradient accumulation

2. **Model Loading Errors**:
   - Check file paths
   - Verify model compatibility
   - Ensure PyTorch version compatibility

3. **CORS Issues**:
   - Verify Flask-CORS configuration
   - Check frontend proxy settings
   - Validate API endpoints

### Performance Optimization

1. **Model Optimization**:
   - Model quantization
   - ONNX conversion
   - TensorRT optimization

2. **Frontend Optimization**:
   - Code splitting
   - Image compression
   - Lazy loading

3. **Backend Optimization**:
   - Model caching
   - Batch inference
   - Load balancing

## 📈 Future Enhancements

1. **Model Improvements**:
   - YOLO v8 implementation
   - Vision Transformer integration
   - Ensemble methods

2. **Features**:
   - Real-time video analysis
   - Batch processing
   - Mobile app version

3. **Deployment**:
   - Edge computing support
   - API rate limiting
   - Advanced monitoring

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review the troubleshooting guide

## 🙏 Acknowledgments

- Dataset provided by Roboflow
- PyTorch and torchvision communities
- React and Material-UI teams
- Medical imaging research community

---

**Note**: This project is for educational and research purposes. Always consult with medical professionals for actual medical diagnosis and treatment. 

## 🔧 **Kaggle Compatibility Fixes**

### 1. **Environment Detection**
- Added automatic detection of Kaggle vs local environment
- Uses `/kaggle/working` for outputs and `/kaggle/input` for dataset reading
- Properly handles path differences between environments

### 2. **Path Management**
- Fixed all hardcoded paths to use dynamic path detection
- Updated data preprocessing to write to correct output directories
- Modified model training scripts to use environment-appropriate paths

### 3. **Error Handling**
- Added comprehensive error handling with traceback
- Better logging and debugging information
- Graceful handling of missing files or directories

### 4. **Resource Optimization**
- Reduced `num_workers` to 0 for Kaggle (avoids multiprocessing issues)
- Added data validation checks before training starts
- Better memory management for Kaggle's constraints

## 📋 **How to Use in Kaggle**

### **Step 1: Test Your Environment**
First, run the test script to verify your setup:
```python
!python test_kaggle_setup.py
```

This will show you:
- Your dataset location and structure
- Available Python packages
- GPU information
- Environment details

### **Step 2: Install Dependencies**
```python
!pip install -r requirements.txt
```

### **Step 3: Run the Training Pipeline**
```python
!python train_models.py
```

The pipeline will now:
1. ✅ Automatically detect it's running in Kaggle
2. ✅ Find your dataset in `/kaggle/input`
3. ✅ Create output directories in `/kaggle/working`
4. ✅ Process data and train both models
5. ✅ Save results for download

## 🎯 **Key Improvements**

- **Automatic Path Detection**: No manual path configuration needed
- **Better Error Messages**: Clear feedback when things go wrong
- **Environment Validation**: Checks dataset structure before training
- **Resource Awareness**: Optimized for Kaggle's computational constraints
- **Complete Logging**: Detailed progress information throughout training

## 📁 **Expected Output Structure**
After successful training, you'll have:
```
/kaggle/working/
├── processed_data/          # Converted dataset formats
├── models/                  # Trained model files (.pth)
├── results/                # Training metrics and plots
│   ├── rcnn_training_history.json
│   ├── alexnet_training_history.json
│   ├── model_comparison.json
│   ├── deployment_info.json
│   └── *.png              # Training curves and plots
└── logs/                   # Training logs
```

## 🚀 **ViT-DETR Key Features**

### **Architecture Innovation:**
1. **Vision Transformer Backbone**: Replaces traditional CNN with ViT for feature extraction
2. **DETR Framework**: Direct set prediction without NMS (Non-Maximum Suppression)
3. **Hungarian Matching**: Optimal assignment between predictions and ground truth
4. **Object Queries**: 100 learnable queries for detecting up to 100 objects
5. **End-to-End Training**: No hand-crafted components like anchors

### **Model Components:**
- **Patch Embedding**: 224×224 → 16×16 patches (196 patches)
- **Transformer Encoder**: 6 layers for feature extraction
- **Transformer Decoder**: 6 layers with cross-attention
- **Dual Heads**: Classification + Bounding box regression
- **Hungarian Matcher**: Optimal matching algorithm
- **Set Criterion**: Combined classification and bbox loss

### **Training Configuration:**
- **Batch Size**: 4 (optimized for transformer memory requirements)
- **Epochs**: 50
- **Optimizer**: AdamW with gradient clipping
- **Learning Rate**: 1e-4 with step scheduling
- **Loss Weights**: Classification (1) + BBox (5)

### **Advanced Features:**
1. **Hungarian Algorithm**: Bipartite matching for optimal assignment
2. **GIoU Loss**: Generalized Intersection over Union
3. **Set-based Loss**: No duplicate predictions
4. **Attention Mechanisms**: Self and cross-attention
5. **End-to-End**: No post-processing needed

### **Advantages over Faster R-CNN:**
1. **No Anchors**: Eliminates anchor design complexity
2. **No NMS**: Direct set prediction without post-processing
3. **Global Context**: Transformer captures long-range dependencies
4. **Parallelizable**: More efficient than sequential CNN processing
5. **Interpretable**: Attention maps show what model focuses on

### **Output Files:**
- `best_vit_detr_model.pth` - Best performing model
- `final_vit_detr_model.pth` - Final trained model
- `vit_detr_training_history.json` - Training metrics
- `vit_detr_training_curves.png` - Performance visualization

### **Model Specifications:**
- **Parameters**: ~120M (larger than ViT-Base due to decoder)
- **Input**: 224×224 RGB images
- **Output**: Up to 100 object detections per image
- **Classes**: Background + Kidney Stone
- **Format**: Normalized center coordinates (cx, cy, w, h)

### **Why ViT-DETR for Medical Imaging?**
1. **Global Context**: Captures entire image relationships
2. **Attention Visualization**: Can show what regions matter
3. **No Hand-crafted Features**: Learns optimal representations
4. **State-of-the-Art**: Often outperforms traditional detectors
5. **End-to-End**: Simplified training pipeline

This ViT-DETR implementation provides you with the most modern object detection approach available, combining the power of Vision Transformers with the elegance of DETR's set-based detection framework. It should provide excellent kidney stone detection performance!

**To run the training:**
```python
!python vit_detr_model.py
```

You now have three powerful object detection approaches:
1. **Faster R-CNN**: Traditional CNN-based detection
2. **ViT-DETR**: Modern transformer-based detection
3. **AlexNet**: Classification baseline

The ViT-DETR should provide the most advanced and potentially best-performing solution for your kidney stone detection task!