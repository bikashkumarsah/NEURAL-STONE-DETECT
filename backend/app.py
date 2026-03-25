import base64
import io
import os
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
UPLOADS_DIR = BASE_DIR / 'uploads'
MODEL_PATH = PROJECT_ROOT / 'kaggle_training' / 'models' / 'best_rcnn_model.pth'
ALLOWED_IMAGE_MIME_PREFIX = 'image/'

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB upload limit
CORS(app)  # Enable CORS for React frontend

class FasterRCNNKidneyStone(nn.Module):
    def __init__(self, num_classes=2):  # background + kidney stone
        super().__init__()
        # Initialize Faster R-CNN with ResNet-50 backbone WITHOUT downloading pretrained weights
        # This avoids network downloads and works offline. If you want pretrained weights,
        # load them explicitly or rely on your custom trained checkpoint below.
        try:
            # Newer torchvision API (0.13+)
            from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
            self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                weights=None,
                weights_backbone=None
            )
        except Exception:
            # Fallback for older API
            self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
        
        # Replace classifier head
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, num_classes
        )
    
    def forward(self, images, targets=None):
        return self.model(images, targets)

class KidneyStoneDetector:
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = FasterRCNNKidneyStone(num_classes=2).to(self.device)
        self.model_path = str(model_path) if model_path else None
        self.model_loaded = False
        
        # Load the trained model if available
        if model_path and os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"Loaded trained model from {model_path}")
                self.model_loaded = True
            except Exception as e:
                print(f"Warning: Could not load model from {model_path}. Error: {e}")
                print("Using pre-trained backbone only")
        else:
            print("No trained model found. Using randomly initialized weights (no pretrained downloads)")
        
        self.model.eval()
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Create uploads directory
        UPLOADS_DIR.mkdir(exist_ok=True)
    
    def preprocess_image(self, image):
        """Preprocess image for model inference"""
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply transforms
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        return image_tensor
    
    def detect_kidney_stones(self, image, confidence_threshold=0.5):
        """Detect kidney stones in the image"""
        try:
            # Preprocess image
            image_tensor = self.preprocess_image(image)
            
            # Get predictions
            with torch.no_grad():
                predictions = self.model(image_tensor)
            
            # Process results
            results = self.process_predictions(predictions[0], confidence_threshold, image.size)
            return results
            
        except Exception as e:
            print(f"Error during detection: {e}")
            return {"error": str(e), "detections": []}
    
    def process_predictions(self, prediction, confidence_threshold, image_size):
        """Process model predictions into readable format"""
        boxes = prediction['boxes'].cpu().numpy()
        scores = prediction['scores'].cpu().numpy()
        labels = prediction['labels'].cpu().numpy()
        
        # Filter by confidence threshold
        confident_detections = scores > confidence_threshold
        boxes = boxes[confident_detections]
        scores = scores[confident_detections]
        labels = labels[confident_detections]
        
        detections = []
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            # Convert to relative coordinates
            x1, y1, x2, y2 = box
            width, height = image_size
            
            detection = {
                'id': i,
                'label': 'kidney_stone' if label == 1 else 'background',
                'confidence': float(score),
                'bbox': {
                    'x1': float(x1),
                    'y1': float(y1),
                    'x2': float(x2),
                    'y2': float(y2)
                },
                'bbox_normalized': {
                    'x1': float(x1 / width),
                    'y1': float(y1 / height),
                    'x2': float(x2 / width),
                    'y2': float(y2 / height)
                }
            }
            detections.append(detection)
        
        return {
            'num_detections': len(detections),
            'detections': detections,
            'has_kidney_stones': len(detections) > 0,
            'max_confidence': float(max(scores)) if len(scores) > 0 else 0.0
        }

def parse_confidence_threshold(raw_value, default=0.5):
    """Parse and validate the requested confidence threshold."""
    if raw_value in (None, ''):
        return default

    try:
        confidence_threshold = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError('Confidence must be a number between 0.0 and 1.0.')

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError('Confidence must be between 0.0 and 1.0.')

    return confidence_threshold

def build_prediction_response(results, image, original_size, confidence_threshold):
    """Build a consistent response payload for prediction endpoints."""
    return {
        'success': True,
        'timestamp': datetime.now().isoformat(),
        'image_info': {
            'width': original_size[0],
            'height': original_size[1],
            'format': image.format or 'Unknown'
        },
        'model_info': {
            'confidence_threshold': confidence_threshold,
            'device': str(detector.device),
            'model_loaded': detector.model_loaded
        },
        'results': results
    }

def load_image_from_upload(file_storage):
    """Validate and load an uploaded image file."""
    if file_storage.filename == '':
        raise ValueError('No image selected')

    if file_storage.mimetype and not file_storage.mimetype.startswith(ALLOWED_IMAGE_MIME_PREFIX):
        raise ValueError('Unsupported file type. Please upload an image.')

    try:
        image = Image.open(file_storage.stream)
        image.load()
    except Exception as exc:
        raise ValueError(f'Invalid image file: {exc}') from exc

    return image, image.size

def load_image_from_base64(encoded_image):
    """Decode and load a base64 image string."""
    if not encoded_image:
        raise ValueError('No image data provided')

    try:
        image_payload = encoded_image.split(',', 1)[1] if ',' in encoded_image else encoded_image
        image_data = base64.b64decode(image_payload)
        image = Image.open(io.BytesIO(image_data))
        image.load()
    except Exception as exc:
        raise ValueError(f'Invalid base64 image: {exc}') from exc

    return image, image.size

# Initialize the detector
detector = KidneyStoneDetector(str(MODEL_PATH))

@app.route('/', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Kidney Stone Detection API',
        'version': '1.0.0',
        'device': str(detector.device),
        'model_loaded': detector.model_loaded,
        'model_path': str(MODEL_PATH),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint"""
    try:
        # Check if image is provided
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        
        # Get confidence threshold from request (optional)
        try:
            confidence_threshold = parse_confidence_threshold(request.form.get('confidence', 0.5))
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        
        # Open and validate image
        try:
            image, original_size = load_image_from_upload(file)
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        
        # Run detection
        results = detector.detect_kidney_stones(image, confidence_threshold)
        
        if 'error' in results:
            return jsonify({'error': results['error']}), 500
        
        response = build_prediction_response(results, image, original_size, confidence_threshold)
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/predict-base64', methods=['POST'])
def predict_base64():
    """Prediction endpoint for base64 encoded images"""
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Decode base64 image
        try:
            image, original_size = load_image_from_base64(data['image'])
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        
        # Get confidence threshold
        try:
            confidence_threshold = parse_confidence_threshold(data.get('confidence', 0.5))
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        
        # Run detection
        results = detector.detect_kidney_stones(image, confidence_threshold)
        
        if 'error' in results:
            return jsonify({'error': results['error']}), 500
        
        response = build_prediction_response(results, image, original_size, confidence_threshold)
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    """Get model information"""
    return jsonify({
        'model_type': 'Faster R-CNN with ResNet-50 backbone',
        'num_classes': 2,
        'classes': ['background', 'kidney_stone'],
        'device': str(detector.device),
        'model_loaded': detector.model_loaded,
        'model_path': str(MODEL_PATH),
        'input_size': 'Variable (recommended: 512x512 or higher)',
        'confidence_threshold_default': 0.5
    })

if __name__ == '__main__':
    print(f"Starting Kidney Stone Detection API...")
    print(f"Device: {detector.device}")
    print(f"Model loaded: {'Yes' if detector.model_loaded else 'No (using pretrained backbone)'}")
    print(f"Model path: {MODEL_PATH}")
    
    # Run the Flask app (configurable port via env var)
    port = int(os.environ.get('PORT', '5004'))
    debug = os.environ.get('FLASK_DEBUG', '1') == '1'
    app.run(host='0.0.0.0', port=port, debug=debug)
