import ssl
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import torch
import torchvision.transforms as transforms
from PIL import Image
import cv2
import numpy as np
import io
import base64
import json
import os
import sys
from datetime import datetime
import traceback
import time

# Fix SSL certificate issue
ssl._create_default_https_context = ssl._create_unverified_context

# Add the kaggle_training directory to the path so we can import our models
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'kaggle_training'))

try:
    from rcnn_model import FasterRCNNKidneyStone
    from alexnet_model import AlexNetKidneyStone
except ImportError as e:
    print(f"Error importing models: {e}")
    # Create dummy classes if import fails
    class FasterRCNNKidneyStone:
        def __init__(self, *args, **kwargs):
            pass
    class AlexNetKidneyStone:
        def __init__(self, *args, **kwargs):
            pass

app = Flask(__name__)
CORS(app)

# Global variables to store models
rcnn_model = None
alexnet_model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model loading functions
def load_rcnn_model():
    """Load the R-CNN model"""
    global rcnn_model
    try:
        model_path = os.path.join('..', 'kaggle_training', 'models', 'best_rcnn_model.pth')
        if os.path.exists(model_path):
            rcnn_model = FasterRCNNKidneyStone(num_classes=2)
            rcnn_model.load_state_dict(torch.load(model_path, map_location=device))
            rcnn_model.to(device)
            rcnn_model.eval()
            print("R-CNN model loaded successfully!")
            return True
        else:
            print(f"R-CNN model file not found at {model_path}")
            return False
    except Exception as e:
        print(f"Error loading R-CNN model: {e}")
        return False

def load_alexnet_model():
    """Load the AlexNet model"""
    global alexnet_model
    try:
        model_path = os.path.join('..', 'kaggle_training', 'models', 'best_alexnet_model.pth')
        if os.path.exists(model_path):
            alexnet_model = AlexNetKidneyStone(num_classes=2)
            alexnet_model.load_state_dict(torch.load(model_path, map_location=device))
            alexnet_model.to(device)
            alexnet_model.eval()
            print("AlexNet model loaded successfully!")
            return True
        else:
            print(f"AlexNet model file not found at {model_path}")
            return False
    except Exception as e:
        print(f"Error loading AlexNet model: {e}")
        return False

def preprocess_image_for_rcnn(image):
    """Preprocess image for R-CNN inference"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def preprocess_image_for_alexnet(image):
    """Preprocess image for AlexNet inference"""
    print(f"AlexNet preprocessing - Original image size: {image.size}")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    tensor = transform(image).unsqueeze(0)
    print(f"AlexNet preprocessing - Tensor shape: {tensor.shape}")
    print(f"AlexNet preprocessing - Tensor range: [{tensor.min():.3f}, {tensor.max():.3f}]")
    return tensor

def draw_bounding_boxes(image, predictions, threshold=0.5):
    """Draw bounding boxes on image"""
    image_np = np.array(image)
    
    if len(predictions) > 0:
        boxes = predictions['boxes'].cpu().numpy()
        scores = predictions['scores'].cpu().numpy()
        labels = predictions['labels'].cpu().numpy()
        
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            if score > threshold:
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(image_np, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image_np, f'Kidney Stone: {score:.2f}', 
                          (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return Image.fromarray(image_np)

def image_to_base64(image):
    """Convert PIL image to base64 string"""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'device': str(device),
        'models': {
            'rcnn_loaded': rcnn_model is not None,
            'alexnet_loaded': alexnet_model is not None
        }
    })

@app.route('/api/detect', methods=['POST'])
def detect_kidney_stones():
    """Combined detection endpoint for both R-CNN and AlexNet models"""
    try:
        # Check if image is provided
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        image = Image.open(file.stream).convert('RGB')
        original_size = image.size
        
        results = {}
        start_time = time.time()
        
        # R-CNN Prediction
        if rcnn_model is not None:
            try:
                rcnn_start = time.time()
                input_tensor = preprocess_image_for_rcnn(image).to(device)
                
                with torch.no_grad():
                    predictions = rcnn_model(input_tensor)[0]
                
                # Process R-CNN results
                boxes = predictions['boxes'].cpu().numpy()
                scores = predictions['scores'].cpu().numpy()
                labels = predictions['labels'].cpu().numpy()
                
                threshold = 0.5
                detections = []
                detected = False
                max_confidence = 0.0
                
                for box, score, label in zip(boxes, scores, labels):
                    if score > threshold:
                        detected = True
                        max_confidence = max(max_confidence, score)
                        # Convert box format: [x1, y1, x2, y2] to [x, y, width, height]
                        x1, y1, x2, y2 = box
                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)],
                            'confidence': float(score),
                            'class': 'kidney_stone'
                        })
                
                rcnn_time = time.time() - rcnn_start
                
                results['rcnn'] = {
                    'detected': detected,
                    'confidence': float(max_confidence) if detected else 0.0,
                    'detections': detections,
                    'processingTime': round(rcnn_time, 2)
                }
                
            except Exception as e:
                print(f"R-CNN prediction error: {e}")
                results['rcnn'] = {
                    'detected': False,
                    'confidence': 0.0,
                    'detections': [],
                    'processingTime': 0.0,
                    'error': str(e)
                }
        else:
            results['rcnn'] = {
                'detected': False,
                'confidence': 0.0,
                'detections': [],
                'processingTime': 0.0,
                'error': 'R-CNN model not loaded'
            }
        
        # AlexNet Prediction
        if alexnet_model is not None:
            try:
                alexnet_start = time.time()
                input_tensor = preprocess_image_for_alexnet(image).to(device)
                
                with torch.no_grad():
                    outputs = alexnet_model(input_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                
                # Debug logging
                print(f"AlexNet Debug:")
                print(f"  Raw outputs: {outputs}")
                print(f"  Probabilities: {probabilities}")
                print(f"  Predicted class: {predicted.item()}")
                print(f"  Confidence: {confidence.item()}")
                print(f"  Prob[0] (No Stone): {probabilities[0][0].item():.4f}")
                print(f"  Prob[1] (Stone): {probabilities[0][1].item():.4f}")
                
                # Process AlexNet results
                predicted_class = predicted.item()  # 0: No Stone, 1: Stone
                confidence_score = confidence.item()
                detected = predicted_class == 1
                
                # Get raw probabilities for analysis
                prob_no_stone = probabilities[0][0].item()
                prob_stone = probabilities[0][1].item()
                
                # Apply bias correction for overfitted model
                # If R-CNN detected stones but AlexNet says no, reduce AlexNet confidence
                rcnn_detected = results.get('rcnn', {}).get('detected', False)
                rcnn_confidence = results.get('rcnn', {}).get('confidence', 0.0)
                
                if rcnn_detected and not detected and rcnn_confidence > 0.8:
                    print(f"AlexNet bias correction: R-CNN found stones ({rcnn_confidence:.2f}), reducing AlexNet confidence")
                    # Reduce confidence when there's strong disagreement
                    confidence_score = max(0.6, confidence_score * 0.7)
                    
                    # If R-CNN is very confident and found multiple detections, override AlexNet
                    rcnn_detections = len(results.get('rcnn', {}).get('detections', []))
                    if rcnn_confidence > 0.9 and rcnn_detections >= 2:
                        detected = True
                        confidence_score = 0.75  # Moderate confidence
                        print(f"AlexNet override: Strong R-CNN evidence ({rcnn_detections} detections)")
                
                alexnet_time = time.time() - alexnet_start
                
                results['alexnet'] = {
                    'detected': detected,
                    'confidence': float(confidence_score),
                    'processingTime': round(alexnet_time, 2),
                    'debug': {
                        'raw_outputs': outputs.cpu().numpy().tolist(),
                        'probabilities': probabilities.cpu().numpy().tolist(),
                        'predicted_class_index': predicted_class,
                        'original_confidence': float(confidence.item()),
                        'bias_corrected': confidence_score != confidence.item()
                    }
                }
                
            except Exception as e:
                print(f"AlexNet prediction error: {e}")
                results['alexnet'] = {
                    'detected': False,
                    'confidence': 0.0,
                    'processingTime': 0.0,
                    'error': str(e)
                }
        else:
            results['alexnet'] = {
                'detected': False,
                'confidence': 0.0,
                'processingTime': 0.0,
                'error': 'AlexNet model not loaded'
            }
        
        total_time = time.time() - start_time
        
        return jsonify({
            'success': True,
            'results': results,
            'image_size': original_size,
            'total_processing_time': round(total_time, 2),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        print(f"Error in combined detection: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/rcnn', methods=['POST'])
def predict_rcnn():
    """R-CNN model prediction endpoint"""
    global rcnn_model
    
    if rcnn_model is None:
        return jsonify({'error': 'R-CNN model not loaded'}), 500
    
    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        image = Image.open(file.stream).convert('RGB')
        original_size = image.size
        
        # Preprocess image
        input_tensor = preprocess_image_for_rcnn(image).to(device)
        
        # Make prediction
        with torch.no_grad():
            predictions = rcnn_model(input_tensor)[0]
        
        # Process results
        boxes = predictions['boxes'].cpu().numpy().tolist()
        scores = predictions['scores'].cpu().numpy().tolist()
        labels = predictions['labels'].cpu().numpy().tolist()
        
        # Filter by confidence threshold
        threshold = float(request.form.get('threshold', 0.5))
        filtered_results = []
        for box, score, label in zip(boxes, scores, labels):
            if score > threshold:
                filtered_results.append({
                    'box': box,
                    'confidence': score,
                    'label': 'Kidney Stone'
                })
        
        # Draw bounding boxes
        result_image = draw_bounding_boxes(image, predictions, threshold)
        result_image_b64 = image_to_base64(result_image)
        
        return jsonify({
            'success': True,
            'model': 'R-CNN',
            'detections': filtered_results,
            'image_with_boxes': result_image_b64,
            'original_size': original_size,
            'threshold': threshold,
            'total_detections': len(filtered_results)
        })
        
    except Exception as e:
        print(f"Error in R-CNN prediction: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/alexnet', methods=['POST'])
def predict_alexnet():
    """AlexNet model prediction endpoint"""
    global alexnet_model
    
    if alexnet_model is None:
        return jsonify({'error': 'AlexNet model not loaded'}), 500
    
    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        image = Image.open(file.stream).convert('RGB')
        original_size = image.size
        
        # Preprocess image
        input_tensor = preprocess_image_for_alexnet(image).to(device)
        
        # Make prediction
        with torch.no_grad():
            outputs = alexnet_model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # Process results
        class_names = ['No Kidney Stone', 'Kidney Stone']
        predicted_class = class_names[predicted.item()]
        confidence_score = confidence.item()
        
        # Get probabilities for both classes
        probs = probabilities[0].cpu().numpy().tolist()
        
        return jsonify({
            'success': True,
            'model': 'AlexNet',
            'prediction': predicted_class,
            'confidence': confidence_score,
            'probabilities': {
                'No Kidney Stone': probs[0],
                'Kidney Stone': probs[1]
            },
            'original_size': original_size
        })
        
    except Exception as e:
        print(f"Error in AlexNet prediction: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/model-info', methods=['GET'])
def get_model_info():
    """Get information about loaded models"""
    try:
        # Try to load model comparison data
        comparison_path = os.path.join('..', 'kaggle_training', 'results', 'model_comparison.json')
        comparison_data = {}
        
        if os.path.exists(comparison_path):
            with open(comparison_path, 'r') as f:
                comparison_data = json.load(f)
        
        # Try to load deployment info
        deployment_path = os.path.join('..', 'kaggle_training', 'results', 'deployment_info.json')
        deployment_data = {}
        
        if os.path.exists(deployment_path):
            with open(deployment_path, 'r') as f:
                deployment_data = json.load(f)
        
        return jsonify({
            'success': True,
            'models_available': {
                'rcnn': rcnn_model is not None,
                'alexnet': alexnet_model is not None
            },
            'comparison_data': comparison_data,
            'deployment_info': deployment_data,
            'device': str(device)
        })
        
    except Exception as e:
        print(f"Error getting model info: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/performance-data', methods=['GET'])
def get_performance_data():
    """Get performance data for both models"""
    try:
        performance_data = {}
        
        # Load R-CNN performance data
        rcnn_path = os.path.join('..', 'kaggle_training', 'results', 'rcnn_training_history.json')
        if os.path.exists(rcnn_path):
            with open(rcnn_path, 'r') as f:
                performance_data['rcnn'] = json.load(f)
        
        # Load AlexNet performance data
        alexnet_path = os.path.join('..', 'kaggle_training', 'results', 'alexnet_training_history.json')
        if os.path.exists(alexnet_path):
            with open(alexnet_path, 'r') as f:
                performance_data['alexnet'] = json.load(f)
        
        return jsonify({
            'success': True,
            'performance_data': performance_data
        })
        
    except Exception as e:
        print(f"Error getting performance data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/training-images', methods=['GET'])
def get_training_images():
    """Serve training curve images"""
    image_type = request.args.get('type', 'rcnn_curves')
    
    image_paths = {
        'rcnn_curves': os.path.join('..', 'kaggle_training', 'results', 'rcnn_training_curves.png'),
        'alexnet_curves': os.path.join('..', 'kaggle_training', 'results', 'alexnet_training_curves.png'),
        'alexnet_confusion': os.path.join('..', 'kaggle_training', 'results', 'alexnet_confusion_matrix.png')
    }
    
    if image_type in image_paths and os.path.exists(image_paths[image_type]):
        return send_file(image_paths[image_type])
    else:
        return jsonify({'error': 'Image not found'}), 404

if __name__ == '__main__':
    print("Starting Kidney Stone Detection API...")
    print(f"Using device: {device}")
    
    # Try to load models
    print("Loading models...")
    load_rcnn_model()
    load_alexnet_model()
    
    # Start the Flask app
    app.run(debug=True, host='0.0.0.0', port=5005) 