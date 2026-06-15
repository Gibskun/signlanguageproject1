"""
Train Gesture Classifier (CNN Model)
Script untuk training CNN model untuk BISINDO gesture classification
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from pathlib import Path
from PIL import Image
import json
from tqdm import tqdm
import matplotlib.pyplot as plt


class GestureDataset(Dataset):
    """Custom Dataset untuk BISINDO Gesture Images"""
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir: Path ke dataset directory dengan structure:
                      root_dir/
                        ├── A/
                        ├── B/
                        └── ...
            transform: Transform untuk preprocessing
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        # Get class folders
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Collect all image paths
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            for img_path in class_dir.glob('*.jpg'):
                self.samples.append((str(img_path), self.class_to_idx[class_name]))
            for img_path in class_dir.glob('*.png'):
                self.samples.append((str(img_path), self.class_to_idx[class_name]))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def train_gesture_classifier():
    """Train CNN model untuk gesture classification"""
    
    print("=" * 60)
    print("🚀 Training Gesture Classifier (CNN)")
    print("=" * 60)
    
    # Paths
    dataset_root = Path("backend/models/weights/dataset_classifier")
    train_dir = dataset_root / "train"
    valid_dir = dataset_root / "valid"
    output_dir = Path("backend/models/weights/classifier_training")
    
    # Verify dataset
    if not train_dir.exists():
        print(f"❌ Training dataset not found: {train_dir}")
        print("   Please organize your dataset properly")
        return
    
    print(f"✅ Dataset found: {dataset_root}")
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Using device: {device}")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    valid_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    print("\n📊 Loading datasets...")
    train_dataset = GestureDataset(train_dir, transform=train_transform)
    valid_dataset = GestureDataset(valid_dir, transform=valid_transform)
    
    num_classes = len(train_dataset.classes)
    print(f"   Classes: {num_classes} ({train_dataset.classes})")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(valid_dataset)}")
    
    # Data loaders
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Model (MobileNetV2 - lightweight dan fast)
    print("\n🔧 Initializing model (MobileNetV2)...")
    model = models.mobilenet_v2(pretrained=True)
    
    # Modify classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, num_classes)
    )
    
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    # Training parameters
    num_epochs = 50
    best_accuracy = 0.0
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'valid_loss': [],
        'valid_acc': []
    }
    
    print("\n🔥 Starting training...")
    print("=" * 60)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 60)
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc="Training")
        for images, labels in train_pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            # Update progress bar
            train_pbar.set_postfix({
                'loss': loss.item(),
                'acc': 100. * train_correct / train_total
            })
        
        train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        valid_loss = 0.0
        valid_correct = 0
        valid_total = 0
        
        with torch.no_grad():
            valid_pbar = tqdm(valid_loader, desc="Validation")
            for images, labels in valid_pbar:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                valid_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                valid_total += labels.size(0)
                valid_correct += (predicted == labels).sum().item()
                
                valid_pbar.set_postfix({
                    'loss': loss.item(),
                    'acc': 100. * valid_correct / valid_total
                })
        
        valid_loss = valid_loss / len(valid_loader)
        valid_acc = 100. * valid_correct / valid_total
        
        # Learning rate scheduling
        scheduler.step(valid_loss)
        
        # Print epoch results
        print(f"\nEpoch {epoch+1} Results:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Valid Loss: {valid_loss:.4f} | Valid Acc: {valid_acc:.2f}%")
        print(f"   Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['valid_loss'].append(valid_loss)
        history['valid_acc'].append(valid_acc)
        
        # Save best model
        if valid_acc > best_accuracy:
            best_accuracy = valid_acc
            
            output_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_accuracy': best_accuracy,
                'classes': train_dataset.classes,
                'class_to_idx': train_dataset.class_to_idx
            }
            
            checkpoint_path = output_dir / 'best_model.pth'
            torch.save(checkpoint, checkpoint_path)
            print(f"   ✅ Best model saved! (Accuracy: {best_accuracy:.2f}%)")
    
    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print("=" * 60)
    print(f"\n🎯 Best Validation Accuracy: {best_accuracy:.2f}%")
    
    # Save final model
    final_model_path = Path("backend/models/weights/gesture_cnn.pth")
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    
    best_checkpoint = torch.load(output_dir / 'best_model.pth')
    torch.save(best_checkpoint, final_model_path)
    print(f"✅ Final model saved to: {final_model_path}")
    
    # Save training history
    history_path = output_dir / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"✅ Training history saved to: {history_path}")
    
    # Plot training curves
    plot_training_curves(history, output_dir)
    
    print("\n" + "=" * 60)
    print("🎉 Gesture Classifier training complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Test the model: python scripts/test_classifier.py")
    print("2. Start the application: python backend/main.py")
    print("=" * 60)


def plot_training_curves(history, output_dir):
    """Plot training curves"""
    
    plt.figure(figsize=(12, 4))
    
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['valid_loss'], label='Valid Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.grid(True)
    
    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['valid_acc'], label='Valid Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Training and Validation Accuracy')
    plt.grid(True)
    
    plt.tight_layout()
    plot_path = output_dir / 'training_curves.png'
    plt.savefig(plot_path)
    print(f"✅ Training curves saved to: {plot_path}")


if __name__ == "__main__":
    train_gesture_classifier()
