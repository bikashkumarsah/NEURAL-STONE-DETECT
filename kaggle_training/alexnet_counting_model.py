import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
import json
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

class KidneyStoneCountingDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transform=None, max_count=10):
        """
        Dataset for counting kidney stones
        Args:
            images_dir: Directory containing images
            labels_dir: Directory containing YOLO format annotation files
            transform: Image transformations
            max_count: Maximum number of stones to count (for normalization)
        """
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.max_count = max_count
        
        # Get all image files
        self.image_files = []
        for ext in ['.jpg', '.jpeg', '.png']:
            self.image_files.extend([f for f in os.listdir(images_dir) if f.lower().endswith(ext)])
        
        print(f"Found {len(self.image_files)} images for counting task")
    
    def __len__(self):
        return len(self.image_files)
    
    def count_annotations(self, txt_file):
        """Count number of annotations in YOLO format file"""
        if not os.path.exists(txt_file):
            return 0
        
        count = 0
        try:
            with open(txt_file, 'r') as f:
                lines = f.readlines()
                count = len([line.strip() for line in lines if line.strip()])
        except:
            count = 0
        
        return min(count, self.max_count)  # Cap at max_count
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Get corresponding label file
        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(self.labels_dir, label_name)
        
        # Count annotations
        stone_count = self.count_annotations(label_path)
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(stone_count, dtype=torch.float32)

class AlexNetCounting(nn.Module):
    def __init__(self, num_classes=1, dropout=0.5):
        """
        AlexNet modified for counting kidney stones (regression)
        Args:
            num_classes: 1 for regression (count prediction)
            dropout: Dropout rate for regularization
        """
        super(AlexNetCounting, self).__init__()
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # First conv block
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Second conv block
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Third conv block
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Fourth conv block
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Fifth conv block
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        
        # Adaptive pooling to handle variable input sizes
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        
        # Classifier for counting (regression)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),  # Output single value for count
            nn.ReLU()  # Ensure non-negative count
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def create_data_transforms():
    """Create data transformations for training and validation"""
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomRotation(10),
        transforms.RandomHorizontalFlip(0.3),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def train_alexnet_counting(train_dir, val_dir, working_dir, num_epochs=100, batch_size=16, learning_rate=0.001):
    """
    Train AlexNet for counting kidney stones
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training AlexNet Counting on device: {device}")
    
    # Create transforms
    train_transform, val_transform = create_data_transforms()
    
    # Create datasets
    train_dataset = KidneyStoneCountingDataset(
        images_dir=os.path.join(train_dir, 'images'),
        labels_dir=os.path.join(train_dir, 'labels'),
        transform=train_transform
    )
    
    val_dataset = KidneyStoneCountingDataset(
        images_dir=os.path.join(val_dir, 'images'),
        labels_dir=os.path.join(val_dir, 'labels'),
        transform=val_transform
    )
    
    # Create data loaders
    num_workers = 2 if device.type == 'cuda' else 0
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                           num_workers=num_workers, pin_memory=True)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Initialize model
    model = AlexNetCounting().to(device)
    
    # Loss function for regression (counting)
    criterion = nn.MSELoss()
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    
    # Training history
    train_losses = []
    val_losses = []
    val_maes = []
    
    best_val_loss = float('inf')
    best_model_path = os.path.join(working_dir, 'best_alexnet_counting.pth')
    
    print("Starting AlexNet Counting training...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_count = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Training')
        for images, counts in progress_bar:
            images, counts = images.to(device), counts.to(device)
            
            optimizer.zero_grad()
            outputs = model(images).squeeze()
            loss = criterion(outputs, counts)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_count += 1
            
            progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_count = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, counts in val_loader:
                images, counts = images.to(device), counts.to(device)
                outputs = model(images).squeeze()
                loss = criterion(outputs, counts)
                
                val_loss += loss.item()
                val_count += 1
                
                all_predictions.extend(outputs.cpu().numpy())
                all_targets.extend(counts.cpu().numpy())
        
        # Calculate metrics
        avg_train_loss = train_loss / train_count
        avg_val_loss = val_loss / val_count
        val_mae = mean_absolute_error(all_targets, all_predictions)
        val_rmse = np.sqrt(mean_squared_error(all_targets, all_predictions))
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_maes.append(val_mae)
        
        # Learning rate scheduling
        scheduler.step()
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Loss: {avg_val_loss:.4f}')
        print(f'  Val MAE: {val_mae:.4f}')
        print(f'  Val RMSE: {val_rmse:.4f}')
        print(f'  LR: {scheduler.get_last_lr()[0]:.6f}')
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'val_mae': val_mae
            }, best_model_path)
            print(f'  New best model saved! (Val Loss: {avg_val_loss:.4f})')
        
        print('-' * 50)
    
    # Save final model
    final_model_path = os.path.join(working_dir, 'final_alexnet_counting.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_maes': val_maes
    }, final_model_path)
    
    # Plot training curves
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.plot(val_maes, label='Val MAE', color='green')
    plt.title('Validation Mean Absolute Error')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.scatter(all_targets, all_predictions, alpha=0.6)
    plt.plot([0, max(all_targets)], [0, max(all_targets)], 'r--', label='Perfect Prediction')
    plt.title('Predictions vs Ground Truth (Final Epoch)')
    plt.xlabel('True Count')
    plt.ylabel('Predicted Count')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(working_dir, 'alexnet_counting_training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"AlexNet Counting training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best model saved to: {best_model_path}")
    print(f"Final model saved to: {final_model_path}")
    
    return model, best_model_path

def test_counting_model(model_path, test_dir, working_dir):
    """Test the trained counting model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = AlexNetCounting().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create test dataset
    _, test_transform = create_data_transforms()
    test_dataset = KidneyStoneCountingDataset(
        images_dir=os.path.join(test_dir, 'images'),
        labels_dir=os.path.join(test_dir, 'labels'),
        transform=test_transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for images, counts in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            outputs = model(images).squeeze()
            
            all_predictions.extend(outputs.cpu().numpy())
            all_targets.extend(counts.cpu().numpy())
    
    # Calculate test metrics
    test_mae = mean_absolute_error(all_targets, all_predictions)
    test_rmse = np.sqrt(mean_squared_error(all_targets, all_predictions))
    
    print(f"\nTest Results:")
    print(f"Mean Absolute Error: {test_mae:.4f}")
    print(f"Root Mean Square Error: {test_rmse:.4f}")
    
    # Save test results
    results = {
        'test_mae': test_mae,
        'test_rmse': test_rmse,
        'predictions': all_predictions,
        'targets': all_targets
    }
    
    results_path = os.path.join(working_dir, 'alexnet_counting_test_results.json')
    with open(results_path, 'w') as f:
        json.dump({k: v for k, v in results.items() if k not in ['predictions', 'targets']}, f, indent=2)
    
    return results

if __name__ == "__main__":
    # Detect environment
    is_kaggle = os.path.exists('/kaggle/input')
    
    if is_kaggle:
        print("Running on Kaggle environment")
        # Kaggle paths
        base_input_dir = '/kaggle/input'
        working_dir = '/kaggle/working'
        
        # Find dataset directory
        dataset_dirs = [d for d in os.listdir(base_input_dir) if 'kidney' in d.lower()]
        if dataset_dirs:
            dataset_dir = os.path.join(base_input_dir, dataset_dirs[0])
        else:
            dataset_dir = base_input_dir
        
        train_dir = os.path.join(dataset_dir, 'train')
        val_dir = os.path.join(dataset_dir, 'valid')
        test_dir = os.path.join(dataset_dir, 'test')
    else:
        print("Running on local environment")
        working_dir = 'processed_data'
        train_dir = 'train'
        val_dir = 'valid'
        test_dir = 'test'
        
        os.makedirs(working_dir, exist_ok=True)
    
    print(f"Working directory: {working_dir}")
    print(f"Train directory: {train_dir}")
    print(f"Validation directory: {val_dir}")
    print(f"Test directory: {test_dir}")
    
    # Train the counting model
    try:
        model, best_model_path = train_alexnet_counting(
            train_dir=train_dir,
            val_dir=val_dir,
            working_dir=working_dir,
            num_epochs=100,
            batch_size=16,
            learning_rate=0.001
        )
        
        # Test the model if test directory exists
        if os.path.exists(test_dir):
            test_results = test_counting_model(best_model_path, test_dir, working_dir)
            print("Testing completed successfully!")
        
    except Exception as e:
        print(f"Error during AlexNet counting training: {str(e)}")
        import traceback
        traceback.print_exc() 