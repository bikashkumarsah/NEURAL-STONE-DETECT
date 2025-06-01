import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
import cv2
import os
import xml.etree.ElementTree as ET
from PIL import Image
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
import time

class KidneyStoneDataset(Dataset):
    def __init__(self, images_dir, annotations_dir, transforms=None):
        self.images_dir = images_dir
        self.annotations_dir = annotations_dir
        self.transforms = transforms
        
        # Only include images that have corresponding annotation files with valid content
        self.valid_samples = []
        
        if os.path.exists(images_dir):
            image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
            
            for img_file in image_files:
                ann_name = img_file.rsplit('.', 1)[0] + '.xml'
                ann_path = os.path.join(annotations_dir, ann_name)
                
                # Check if annotation file exists and has valid content
                if os.path.exists(ann_path):
                    boxes, labels = self.parse_annotation(ann_path)
                    if len(boxes) > 0 and len(labels) > 0:  # Only include if has valid annotations
                        self.valid_samples.append(img_file)
        
        print(f"Found {len(self.valid_samples)} valid samples with annotations")
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        img_name = self.valid_samples[idx]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # Get annotation
        ann_name = img_name.rsplit('.', 1)[0] + '.xml'
        ann_path = os.path.join(self.annotations_dir, ann_name)
        
        boxes, labels = self.parse_annotation(ann_path)
        
        # Ensure we have valid boxes and labels
        if len(boxes) == 0:
            # This should not happen due to filtering in __init__, but add safety check
            boxes = [[0, 0, 1, 1]]  # Dummy box
            labels = [1]
        
        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'image_id': torch.tensor([idx])
        }
        
        if self.transforms:
            image = self.transforms(image)
        
        return image, target
    
    def parse_annotation(self, ann_path):
        if not os.path.exists(ann_path):
            return [], []
        
        try:
            tree = ET.parse(ann_path)
            root = tree.getroot()
            
            boxes = []
            labels = []
            
            for obj in root.findall('object'):
                bndbox = obj.find('bndbox')
                if bndbox is not None:
                    xmin_elem = bndbox.find('xmin')
                    ymin_elem = bndbox.find('ymin')
                    xmax_elem = bndbox.find('xmax')
                    ymax_elem = bndbox.find('ymax')
                    
                    if all(elem is not None for elem in [xmin_elem, ymin_elem, xmax_elem, ymax_elem]):
                        xmin = int(float(xmin_elem.text))
                        ymin = int(float(ymin_elem.text))
                        xmax = int(float(xmax_elem.text))
                        ymax = int(float(ymax_elem.text))
                        
                        # Validate bounding box
                        if xmin < xmax and ymin < ymax:
                            boxes.append([xmin, ymin, xmax, ymax])
                            labels.append(1)  # Kidney stone class
            
            return boxes, labels
            
        except Exception as e:
            print(f"Error parsing annotation {ann_path}: {e}")
            return [], []

class FasterRCNNKidneyStone(nn.Module):
    def __init__(self, num_classes=2):  # background + kidney stone
        super().__init__()
        # Load pre-trained Faster R-CNN with ResNet-50 backbone
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        
        # Replace classifier head
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, num_classes
        )
    
    def forward(self, images, targets=None):
        return self.model(images, targets)

class RCNNTrainer:
    def __init__(self, model, device, train_loader, val_loader, num_epochs=20):
        self.model = model
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        
        # Optimizer and scheduler
        self.optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=7, gamma=0.1)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for images, targets in self.train_loader:
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            self.optimizer.zero_grad()
            loss_dict = self.model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            losses.backward()
            self.optimizer.step()
            
            total_loss += losses.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate_epoch(self):
        self.model.eval()
        total_loss = 0
        num_batches = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, targets in self.val_loader:
                images = [img.to(self.device) for img in images]
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                
                # Get predictions
                predictions = self.model(images)
                
                # Calculate loss
                self.model.train()  # Temporarily set to train mode for loss calculation
                loss_dict = self.model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                self.model.eval()
                
                total_loss += losses.item()
                num_batches += 1
                
                # Store predictions and targets for metrics
                all_predictions.extend(predictions)
                all_targets.extend(targets)
        
        # Calculate metrics
        metrics = self.calculate_metrics(all_predictions, all_targets)
        
        return total_loss / num_batches, metrics
    
    def calculate_metrics(self, predictions, targets, iou_threshold=0.5):
        """Calculate mAP and other detection metrics"""
        total_tp = 0
        total_fp = 0
        total_fn = 0
        
        for pred, target in zip(predictions, targets):
            pred_boxes = pred['boxes'].cpu().numpy()
            pred_scores = pred['scores'].cpu().numpy()
            pred_labels = pred['labels'].cpu().numpy()
            
            target_boxes = target['boxes'].cpu().numpy()
            target_labels = target['labels'].cpu().numpy()
            
            # Filter predictions by confidence threshold
            confident_preds = pred_scores > 0.5
            pred_boxes = pred_boxes[confident_preds]
            pred_labels = pred_labels[confident_preds]
            
            # Calculate IoU and match predictions with targets
            tp, fp, fn = self.match_predictions(pred_boxes, target_boxes, iou_threshold)
            total_tp += tp
            total_fp += fp
            total_fn += fn
        
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': total_tp,
            'fp': total_fp,
            'fn': total_fn
        }
    
    def match_predictions(self, pred_boxes, target_boxes, iou_threshold):
        if len(pred_boxes) == 0:
            return 0, 0, len(target_boxes)
        if len(target_boxes) == 0:
            return 0, len(pred_boxes), 0
        
        # Calculate IoU matrix
        ious = []
        for pred_box in pred_boxes:
            row_ious = []
            for target_box in target_boxes:
                iou = self.calculate_iou(pred_box, target_box)
                row_ious.append(iou)
            ious.append(row_ious)
        
        ious = np.array(ious)
        
        # Match predictions to targets
        matched_targets = set()
        tp = 0
        
        for i, pred_row in enumerate(ious):
            best_match = np.argmax(pred_row)
            if pred_row[best_match] >= iou_threshold and best_match not in matched_targets:
                tp += 1
                matched_targets.add(best_match)
        
        fp = len(pred_boxes) - tp
        fn = len(target_boxes) - len(matched_targets)
        
        return tp, fp, fn
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union (IoU) of two bounding boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def train(self):
        print("Starting R-CNN training...")
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            start_time = time.time()
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss, val_metrics = self.validate_epoch()
            
            # Update scheduler
            self.scheduler.step()
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 'best_rcnn_model.pth')
            
            # Log progress
            epoch_time = time.time() - start_time
            print(f"Epoch {epoch+1}/{self.num_epochs}")
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"Val Precision: {val_metrics['precision']:.4f}, Val Recall: {val_metrics['recall']:.4f}, Val F1: {val_metrics['f1']:.4f}")
            print(f"Time: {epoch_time:.2f}s")
            print("-" * 50)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_metrics.append(val_metrics)
        
        # Save final model and training history
        torch.save(self.model.state_dict(), 'final_rcnn_model.pth')
        self.save_training_history()
        
        print("Training completed!")
    
    def save_training_history(self):
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics
        }
        
        with open('rcnn_training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        # Plot training curves
        self.plot_training_curves()
    
    def plot_training_curves(self):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Precision curve
        precisions = [m['precision'] for m in self.val_metrics]
        ax2.plot(precisions, label='Validation Precision')
        ax2.set_title('Validation Precision')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Precision')
        ax2.legend()
        
        # Recall curve
        recalls = [m['recall'] for m in self.val_metrics]
        ax3.plot(recalls, label='Validation Recall')
        ax3.set_title('Validation Recall')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Recall')
        ax3.legend()
        
        # F1 curve
        f1_scores = [m['f1'] for m in self.val_metrics]
        ax4.plot(f1_scores, label='Validation F1')
        ax4.set_title('Validation F1 Score')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('F1 Score')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig('rcnn_training_curves.png')
        plt.show()

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Detect if running in Kaggle environment
    if os.path.exists('/kaggle/working'):
        base_path = '/kaggle/working'
        print("Running in Kaggle environment")
    else:
        base_path = '.'
        print("Running in local environment")
    
    # Data transforms
    train_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Set paths for processed data
    images_path = os.path.join(base_path, 'processed_data', 'rcnn_data', 'images')
    annotations_path = os.path.join(base_path, 'processed_data', 'rcnn_data', 'annotations')
    
    print(f"Images path: {images_path}")
    print(f"Annotations path: {annotations_path}")
    
    # Create full dataset first
    full_dataset = KidneyStoneDataset(
        images_path,
        annotations_path,
        transforms=None  # We'll apply transforms later
    )
    
    if len(full_dataset) == 0:
        print("Error: No training or validation data found!")
        print("Please check the processed data paths.")
        return
    
    print(f"Total valid samples found: {len(full_dataset)}")
    
    # Split dataset into train and validation (80/20)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, len(full_dataset)))
    
    # Create separate datasets with different transforms
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
    # Apply transforms by modifying the subset datasets
    class TransformDataset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        
        def __getitem__(self, index):
            image, target = self.subset[index]
            if self.transform:
                image = self.transform(image)
            return image, target
        
        def __len__(self):
            return len(self.subset)
    
    train_dataset = TransformDataset(train_dataset, train_transforms)
    val_dataset = TransformDataset(val_dataset, val_transforms)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    def collate_fn(batch):
        # Filter out any None samples
        batch = [item for item in batch if item is not None]
        if len(batch) == 0:
            return [], []
        return tuple(zip(*batch))
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=16,  # Increased from 8 to 16 for even better GPU utilization
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=0  # Kaggle compatibility
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=16,  # Increased from 8 to 16 for even better GPU utilization
        shuffle=False, 
        collate_fn=collate_fn,
        num_workers=0  # Kaggle compatibility
    )
    
    # Create model
    model = FasterRCNNKidneyStone(num_classes=2).to(device)
    
    # Create trainer and train
    trainer = RCNNTrainer(model, device, train_loader, val_loader, num_epochs=50)  # Increased from 10 to 50 epochs
    trainer.train()

if __name__ == "__main__":
    main() 