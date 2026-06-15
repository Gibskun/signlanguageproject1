"""
Improved Training Script for Gesture Classifier
Training dengan ResNet18 dan augmentation yang lebih baik
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import json


class GestureDataset(Dataset):
    """Dataset untuk gesture classification"""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            for img_path in class_dir.glob("*.jpg"):
                self.samples.append((img_path, self.class_to_idx[class_name]))
            for img_path in class_dir.glob("*.png"):
                self.samples.append((img_path, self.class_to_idx[class_name]))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class ImprovedGestureCNN(nn.Module):
    """Improved CNN using ResNet18 (better than MobileNetV2)"""
    
    def __init__(self, num_classes=26):
        super(ImprovedGestureCNN, self).__init__()
        
        # Load pretrained ResNet18
        self.backbone = models.resnet18(pretrained=True)
        
        # Freeze early layers
        for param in list(self.backbone.parameters())[:30]:
            param.requires_grad = False
        
        # Replace final FC with custom classifier
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, 
                num_epochs, device, patience=15):
    """Training loop with early stopping"""
    
    best_acc = 0.0
    best_model_wts = model.state_dict()
    epochs_no_improve = 0
    
    for epoch in range(num_epochs):
        print(f'\n{"="*70}')
        print(f'Epoch {epoch+1}/{num_epochs}')
        print(f'{"="*70}')
        
        # Training
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        train_bar = tqdm(train_loader, desc='Training  ')
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
            train_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })
        
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        print(f'Train Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} ({epoch_acc*100:.2f}%)')
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc='Validation')
            for inputs, labels in val_bar:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                
                val_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        val_loss = val_loss / len(val_loader.dataset)
        val_acc = val_corrects.double() / len(val_loader.dataset)
        print(f'Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f} ({val_acc*100:.2f}%)')
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = model.state_dict()
            epochs_no_improve = 0
            print(f'✅ NEW BEST! Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)')
        else:
            epochs_no_improve += 1
            print(f'⚠️  No improvement for {epochs_no_improve}/{patience} epochs')
        
        # Early stopping
        if epochs_no_improve >= patience:
            print(f'\n🛑 Early stopping triggered after {epoch+1} epochs')
            break
    
    model.load_state_dict(best_model_wts)
    return model, best_acc


def train_classifier_improved():
    """Train improved gesture classifier"""
    
    print("=" * 70)
    print("🚀 GESTURE CLASSIFIER - IMPROVED TRAINING")
    print("=" * 70)
    
    # Dataset paths
    train_dir = Path("backend/models/weights/dataset_classifier/train")
    val_dir = Path("backend/models/weights/dataset_classifier/valid")
    
    if not train_dir.exists() or not val_dir.exists():
        print("❌ Classifier dataset not found!")
        print("   Run: python scripts/prepare_classifier_dataset.py first")
        return False
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"🖥️  GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️  Using CPU (VERY slow!)")
    
    # Improved data transforms with augmentation
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2)
        ]),
        'valid': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }
    
    # Datasets
    train_dataset = GestureDataset(train_dir, transform=data_transforms['train'])
    val_dataset = GestureDataset(val_dir, transform=data_transforms['valid'])
    
    print(f"\n📊 Dataset Info:")
    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Valid samples: {len(val_dataset)}")
    print(f"   Classes: {len(train_dataset.classes)}")
    print(f"   Labels: {train_dataset.classes}")
    
    # Configuration
    num_epochs = 100
    batch_size = 32
    learning_rate = 0.001
    patience = 15
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True, drop_last=True  # workers=0 for Python 3.13+
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True  # workers=0 for Python 3.13+
    )
    
    # Model
    print(f"\n📦 Creating Model:")
    print(f"   Architecture: ResNet18 (pretrained)")
    print(f"   Classes: {len(train_dataset.classes)}")
    model = ImprovedGestureCNN(num_classes=len(train_dataset.classes))
    model = model.to(device)
    
    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True, min_lr=1e-6
    )
    
    # Training config
    print(f"\n⚙️  Training Configuration:")
    print(f"   Epochs: {num_epochs} (with early stopping)")
    print(f"   Batch Size: {batch_size}")
    print(f"   Learning Rate: {learning_rate}")
    print(f"   Optimizer: AdamW with weight decay")
    print(f"   LR Scheduler: ReduceLROnPlateau")
    print(f"   Early Stopping Patience: {patience}")
    print(f"   Label Smoothing: 0.1")
    print(f"   Data Augmentation: Enabled")
    
    print(f"\n🚀 Starting Training...")
    print("=" * 70)
    
    # Train
    model, best_acc = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs, device, patience
    )
    
    # Save model
    output_model = Path("backend/models/weights/gesture_cnn_improved.pth")
    backup_model = Path("backend/models/weights/gesture_cnn_old.pth")
    current_model = Path("backend/models/weights/gesture_cnn.pth")
    
    # Backup old model
    if current_model.exists():
        import shutil
        shutil.copy(current_model, backup_model)
        print(f"\n📦 Backed up old model to: {backup_model.name}")
    
    # Save new model with metadata
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': train_dataset.classes,
        'class_to_idx': train_dataset.class_to_idx,
        'best_accuracy': best_acc.item(),
        'architecture': 'ResNet18'
    }, output_model)
    
    # Also save to current model path
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': train_dataset.classes,
        'class_to_idx': train_dataset.class_to_idx,
        'best_accuracy': best_acc.item(),
        'architecture': 'ResNet18'
    }, current_model)
    
    # Save class mapping
    class_mapping = {
        'classes': train_dataset.classes,
        'class_to_idx': train_dataset.class_to_idx,
        'idx_to_class': {v: k for k, v in train_dataset.class_to_idx.items()}
    }
    
    with open("backend/models/weights/class_mapping.json", 'w') as f:
        json.dump(class_mapping, f, indent=2)
    
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"✅ Best Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"✅ Model saved to: {current_model.name}")
    print(f"✅ Improved model: {output_model.name}")
    print(f"✅ Class mapping: class_mapping.json")
    
    return True


if __name__ == "__main__":
    success = train_classifier_improved()
    if success:
        print("\n🎉 Classifier training berhasil!")
        print("   Sekarang restart backend untuk menggunakan model baru")
    else:
        print("\n❌ Training gagal. Periksa error di atas.")
