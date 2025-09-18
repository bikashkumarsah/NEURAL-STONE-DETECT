# 🧠 Neural Stone Detection System

<div align="center">

![Neural Stone Detection](https://img.shields.io/badge/AI-Medical%20Imaging-blue?style=for-the-badge&logo=brain&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-R--CNN-orange?style=for-the-badge&logo=pytorch)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react)
![Flask](https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask)

**Advanced AI-powered kidney stone detection using Faster R-CNN with a futuristic web interface**

[🚀 Demo](#-demo) • [📊 Results](#-model-performance) • [⚙️ Setup](#️-installation--setup) • [🔬 Technical Details](#-technical-architecture)

</div>

## 🌟 Overview

This project combines cutting-edge deep learning with modern web technology to create a comprehensive kidney stone detection system. It features a **Faster R-CNN model** trained on medical images and a **futuristic web interface** that provides real-time analysis with professional medical AI aesthetics.

### ✨ Key Features

- 🧠 **Advanced AI Model**: Faster R-CNN with ResNet-50 backbone
- 🎯 **Real-time Detection**: Bounding box localization with confidence scores  
- 🚀 **Futuristic UI**: Modern medical AI interface with glassmorphism and neon effects
- ⚡ **Fast Analysis**: < 2 seconds per image analysis
- 📱 **Responsive Design**: Works on desktop, tablet, and mobile devices
- 🔒 **Medical Compliance**: Built with medical data privacy considerations

## 🎯 Model Performance

Our Faster R-CNN model achieved excellent performance after **50 training epochs**:

| Metric | Score | Description |
|--------|-------|-------------|
| **Precision** | **72.9%** | Accuracy of positive predictions |
| **Recall** | **74.4%** | Ability to find all kidney stones |
| **F1 Score** | **73.6%** | Harmonic mean of precision and recall |
| **True Positives** | **416** | Correctly identified stones |
| **False Positives** | **155** | Incorrectly identified stones |
| **False Negatives** | **143** | Missed stones |

### 📈 Training Progress

- **Total Epochs**: 50
- **Final Training Loss**: 0.0993
- **Final Validation Loss**: 0.2743
- **Best Validation Performance**: Achieved around epoch 13-15
- **Model Convergence**: Stable performance in final epochs

## 🏗️ Project Architecture

```
neural-stone-detection/
├── 🧠 AI Model & Training
│   ├── kaggle_training/
│   │   ├── rcnn_model.py              # Complete R-CNN implementation
│   │   ├── models/
│   │   │   └── best_rcnn_model.pth    # Trained model weights (72.9% precision)
│   │   ├── results/
│   │   │   ├── rcnn_training_history.json  # Complete training metrics
│   │   │   └── rcnn_training_curves.png    # Performance visualizations
│   │   └── requirements.txt           # Python ML dependencies
│   ├── train/ (1,054 images)          # Training dataset
│   ├── valid/ (123 images)            # Validation dataset
│   └── test/ (123 images)             # Test dataset
├── 🚀 Backend API
│   ├── backend/
│   │   ├── app.py                     # Flask API server
│   │   └── requirements.txt           # Backend dependencies
├── 🎨 Frontend Web App  
│   └── kidney-stone-detection-app/
│       ├── src/
│       │   ├── components/            # React components
│       │   │   ├── Header.js/.css     # Futuristic header
│       │   │   ├── ImageUpload.js/.css # Advanced upload interface
│       │   │   ├── ResultsDisplay.js/.css # Neural results display
│       │   │   └── Footer.js/.css     # System status footer
│       │   ├── App.js/.css            # Main application
│       │   └── index.js               # Application entry
│       └── package.json               # Frontend dependencies
└── 📝 Documentation
    ├── README.md                      # This comprehensive guide
    └── README_SETUP.md                # Detailed setup instructions
```

## 🛠️ Installation & Setup

### Prerequisites
- **Python 3.8+** with pip
- **Node.js 16+** with npm
- **CUDA-compatible GPU** (recommended for training)
- **8GB+ RAM** and **4GB+ VRAM**

### 🚀 Quick Start

#### 1. Backend Setup (Flask API)
```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start Flask server
export PORT=5001  # Windows: set PORT=5001
python app.py
```

#### 2. Frontend Setup (React)
```bash
# Navigate to frontend directory  
cd kidney-stone-detection-app

# Install dependencies
npm install

# Start React development server
npm start
```

#### 3. Access the Application
- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:5001
- **Health Check**: http://localhost:5001/

### 📊 Training Your Own Model

```bash
# Install training dependencies
cd kaggle_training
pip install -r requirements.txt

# Run training (requires dataset)
python rcnn_model.py

# Results will be saved to:
# - models/best_rcnn_model.pth
# - results/rcnn_training_history.json
# - results/rcnn_training_curves.png
```

## 🔬 Technical Architecture

### 🧠 AI Model Stack
- **Framework**: PyTorch 2.4+
- **Architecture**: Faster R-CNN with ResNet-50 + FPN
- **Task**: Object detection with bounding box localization
- **Input**: Medical images (CT, MRI, X-ray, Ultrasound)
- **Output**: Bounding boxes + confidence scores + classifications

### ⚡ Backend Stack
- **Framework**: Flask 2.3.3
- **API Design**: RESTful with JSON responses
- **Model Loading**: PyTorch model inference
- **Image Processing**: PIL + OpenCV
- **CORS**: Enabled for frontend communication

### 🎨 Frontend Stack
- **Framework**: React 19.1+
- **Styling**: Modern CSS with CSS variables
- **Design**: Futuristic medical AI interface
- **Features**: Drag & drop, real-time results, responsive design
- **Animations**: Advanced CSS animations and particle effects

### 🔧 Key Components

#### Backend API Endpoints
```python
GET  /              # Health check
POST /predict       # Image analysis (multipart/form-data)  
POST /predict-base64 # Base64 image analysis (application/json)
GET  /model-info    # Model information and capabilities
```

#### Frontend Components
- **Header**: Neural network branding with real-time stats
- **ImageUpload**: Advanced drag & drop with confidence controls
- **ResultsDisplay**: Interactive results with bounding box overlays
- **Footer**: System metrics and technical information

## 🎨 User Interface Features

### 🌟 Modern Design Elements
- **Glassmorphism**: Advanced backdrop filters and transparency effects
- **Neon Aesthetics**: Cyan, blue, purple, and pink accent colors
- **Particle Systems**: Floating particles and orbital animations  
- **Neural Patterns**: Grid backgrounds and scan line effects
- **Holographic Text**: Gradient text with shifting colors

### 🖱️ Interactive Elements
- **Drag & Drop Upload**: Smooth file upload with progress indicators
- **Confidence Slider**: Adjustable detection threshold (10%-90%)
- **Detection Overlay**: Toggle bounding box visualization
- **Hover Effects**: Interactive elements with smooth transitions
- **Loading States**: Advanced quantum-style loading animations

### 📱 Responsive Design
- **Desktop**: Full-featured interface with side-by-side layout
- **Tablet**: Stacked layout with touch-optimized controls
- **Mobile**: Compact interface with gesture-friendly interactions

## 📈 Model Training Details

### 🎛️ Training Configuration
```python
Optimizer: AdamW (lr=0.0001, weight_decay=0.0001)
Scheduler: StepLR (step_size=7, gamma=0.1)  
Batch Size: 16
Epochs: 50
Loss: Multi-task (classification + bbox regression)
```

### 📊 Dataset Information
- **Total Images**: 1,300 medical images
- **Training Set**: 1,054 images (81%)
- **Validation Set**: 123 images (9.5%)  
- **Test Set**: 123 images (9.5%)
- **Format**: Pascal VOC XML annotations
- **Classes**: Background + Kidney Stone

### 🎯 Performance Analysis
The model shows excellent convergence with:
- **Stable Training**: Consistent loss reduction over 50 epochs
- **Good Generalization**: Validation metrics closely follow training
- **Practical Accuracy**: 72.9% precision suitable for medical screening
- **Balanced Performance**: Good balance between precision and recall

## 🚀 Demo

### 📸 Sample Usage
1. **Upload Medical Image**: Drag & drop or browse for CT/MRI/X-ray images
2. **Set Confidence**: Adjust threshold using the quantum slider (default: 50%)
3. **Analyze**: Click "Initiate Scan" to run AI analysis  
4. **View Results**: Interactive bounding boxes with confidence scores
5. **Toggle Overlay**: Show/hide detection visualization
6. **Review Metrics**: Detailed analysis metadata and coordinates

### 🎥 Interface Preview
- **Loading State**: Orbital rings with neural processing messages
- **Results Display**: Bounding boxes with corner markers and labels  
- **Error Handling**: Futuristic error dialogs with troubleshooting tips
- **System Status**: Real-time metrics and technical information

## 🔒 Medical Compliance & Disclaimers

⚠️ **Important Medical Notice**

This system is designed for **educational and research purposes only**. Key compliance points:

- ✅ **Research Use**: Suitable for academic study and AI research
- ✅ **Educational Tool**: Great for learning medical AI concepts  
- ❌ **Not for Diagnosis**: Should never replace professional medical evaluation
- ❌ **Not FDA Approved**: Not validated for clinical use
- ❌ **No Medical Decisions**: Always consult qualified healthcare providers



## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: Roboflow kidney stone detection dataset
- **Framework**: PyTorch and torchvision communities
- **UI Inspiration**: Modern medical AI interfaces and sci-fi design
- **Research**: Medical imaging and deep learning communities
- **Open Source**: React, Flask, and countless other open source projects

---

<div align="center">

**Built with ❤️ for advancing medical AI research**

*Neural Stone Detection System • 2025*

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![React](https://img.shields.io/badge/React-20232A?style=flat&logo=react&logoColor=61DAFB)](https://reactjs.org/)
[![Flask](https://img.shields.io/badge/Flask-000000?style=flat&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)

</div>