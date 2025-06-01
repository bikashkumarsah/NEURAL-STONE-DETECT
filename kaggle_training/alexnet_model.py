import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os
from PIL import Image
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns
import time

class KidneyStoneClassificationDataset(Dataset):
    def __init__(self, data_dir, split='train', transforms=None):
        self.data_dir = data_dir
        self.transforms = transforms
        self.split = split
        
        # Get positive and negative samples
        positive_dir = os.path.join(data_dir, split, 'positive')
        negative_dir = os.path.join(data_dir, split, 'negative')
        
        self.samples = []
        self.labels = []
        
        # Load positive samples (kidney stones)
        if os.path.exists(positive_dir):
            for img_file in os.listdir(positive_dir):
                if img_file.endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append(os.path.join(positive_dir, img_file))
                    self.labels.append(1)  # Positive class
        
        # Load negative samples (no kidney stones)
        if os.path.exists(negative_dir):
            for img_file in os.listdir(negative_dir):
                if img_file.endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append(os.path.join(negative_dir, img_file))
                    self.labels.append(0)  # Negative class
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            
            if self.transforms:
                image = self.transforms(image)
            
            return image, torch.tensor(label, dtype=torch.long)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image and label
            dummy_image = torch.zeros(3, 224, 224)
            return dummy_image, torch.tensor(0, dtype=torch.long)

class AlexNetKidneyStone(nn.Module):
    def __init__(self, num_classes=2):
        super(AlexNetKidneyStone, self).__init__()
        
        # Feature extraction layers (similar to AlexNet)
        self.features = nn.Sequential(
            # First convolutional layer
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Second convolutional layer
            nn.Conv2d(96, 256, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Third convolutional layer
            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Fourth convolutional layer
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Fifth convolutional layer
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        
        # Adaptive pooling to handle variable input sizes
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        
        # Classifier layers
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class AlexNetTrainer:
    def __init__(self, model, device, train_loader, val_loader, num_epochs=50):
        self.model = model
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        
        # Loss function and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=20, gamma=0.5)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.val_metrics = []
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        return total_loss / len(self.train_loader), accuracy
    
    def validate_epoch(self):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())
        
        accuracy = 100 * correct / total
        
        # Calculate detailed metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='binary'
        )
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': all_predictions,
            'targets': all_targets
        }
        
        return total_loss / len(self.val_loader), accuracy, metrics
    
    def train(self):
        print("Starting AlexNet training...")
        best_val_acc = 0.0
        
        for epoch in range(self.num_epochs):
            start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc, val_metrics = self.validate_epoch()
            
            # Update scheduler
            self.scheduler.step()
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'best_alexnet_model.pth')
            
            # Log progress
            epoch_time = time.time() - start_time
            print(f"Epoch {epoch+1}/{self.num_epochs}")
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Val Precision: {val_metrics['precision']:.4f}, Val Recall: {val_metrics['recall']:.4f}, Val F1: {val_metrics['f1']:.4f}")
            print(f"Time: {epoch_time:.2f}s")
            print("-" * 50)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            self.val_metrics.append({
                'precision': val_metrics['precision'],
                'recall': val_metrics['recall'],
                'f1': val_metrics['f1']
            })
        
        # Save final model and training history
        torch.save(self.model.state_dict(), 'final_alexnet_model.pth')
        self.save_training_history()
        
        # Plot confusion matrix for final validation
        self.plot_confusion_matrix(val_metrics['targets'], val_metrics['predictions'])
        
        print("Training completed!")
        print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    def save_training_history(self):
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'val_metrics': self.val_metrics
        }
        
        with open('alexnet_training_history.json', 'w') as f:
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
        
        # Accuracy curves
        ax2.plot(self.train_accuracies, label='Train Accuracy')
        ax2.plot(self.val_accuracies, label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        
        # Precision curve
        precisions = [m['precision'] for m in self.val_metrics]
        ax3.plot(precisions, label='Validation Precision')
        ax3.set_title('Validation Precision')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Precision')
        ax3.legend()
        
        # F1 curve
        f1_scores = [m['f1'] for m in self.val_metrics]
        ax4.plot(f1_scores, label='Validation F1')
        ax4.set_title('Validation F1 Score')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('F1 Score')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig('alexnet_training_curves.png')
        plt.show()
    
    def plot_confusion_matrix(self, targets, predictions):
        cm = confusion_matrix(targets, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Kidney Stone', 'Kidney Stone'],
                   yticklabels=['No Kidney Stone', 'Kidney Stone'])
        plt.title('Confusion Matrix - AlexNet Classification')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig('alexnet_confusion_matrix.png')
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
    
    # Set path for processed data
    data_path = os.path.join(base_path, 'processed_data', 'alexnet_data')
    print(f"Data path: {data_path}")
    
    # Data transforms
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = KidneyStoneClassificationDataset(
        data_path,
        split='train',
        transforms=train_transforms
    )
    
    val_dataset = KidneyStoneClassificationDataset(
        data_path,
        split='valid',
        transforms=val_transforms
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("Error: No training or validation data found!")
        print("Please check the processed data paths.")
        return
    
    # Create data loaders (reduce num_workers for Kaggle)
    num_workers = 0 if '/kaggle' in base_path else 4
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=num_workers)
    
    # Create model
    model = AlexNetKidneyStone(num_classes=2).to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer and train
    trainer = AlexNetTrainer(model, device, train_loader, val_loader, num_epochs=100)
    trainer.train()

if __name__ == "__main__":
    main() 