import clip
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2"  # 指定使用1号和2号GPU
import numpy as np
from tqdm import tqdm
from model import CLIP_MLP_MODEL

class ImageDataset(Dataset):
    """自定义图像数据集类"""
    def __init__(self, image_paths, labels, transforms=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transforms
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def create_dataloader(data_dir, preprocess, batch_size=32, shuffle=True):
    image_paths = []
    labels = []
    class_names = sorted([d for d in os.listdir(data_dir)
                          if os.path.isdir(os.path.join(data_dir,d))
                          ])

    class_to_idx = {class_name: i for i, class_name in enumerate(class_names)}

    for class_name in class_names:
        class_dir = os.path.join(data_dir,class_name)
        for img_name in os.listdir(class_dir):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(class_dir,img_name))
                labels.append(class_to_idx[class_name])

    dataset = ImageDataset(image_paths,labels,transforms=preprocess)
    dataloader = DataLoader(dataset,batch_size=batch_size,shuffle=shuffle)

    return dataloader,class_names

def train_model(model,train_loader,val_loader,model_save_dir,num_epochs=10,lr=0.001):
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.classifier.parameters(),lr=lr,weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=num_epochs)
    model_svae_path = os.path.join(model_save_dir,'best_clip_mlp_mode.pth')
    best_acc = 0.0
    train_losses = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(train_loader,desc=f'Epoch {epoch+1}/{num_epochs}')

        for images,labels in progress_bar:
            images,labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs,labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix({'Loss' : loss.item()})
        
        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images,labels in val_loader:
                images,labels = images.to(device),labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = 100 * correct / total
        val_accuracies.append(val_acc)

        scheduler.step()

        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {train_loss:.4f}, Val Acc: {val_acc:.2f}%')

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), model_svae_path)
    
    return train_losses, val_accuracies


def train(train_input_dir,clip_model_name,model_save_dir):
    # 设置设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 加载CLIP模型[1,3](@ref)
    model_name = clip_model_name  # 可以选择其他模型如 "RN50", "ViT-B/16"
    clip_model, preprocess = clip.load(model_name, device=device)
    print(f"加载CLIP模型: {model_name}")
    
    # 数据路径
    train_dir = train_input_dir  # 替换为你的训练数据路径
    val_dir = train_input_dir     # 替换为你的验证数据路径
    test_dir = train_input_dir   # 替换为你的测试数据路径
    
    # 创建数据加载器
    train_loader, class_names = create_dataloader(train_dir, preprocess, batch_size=32, shuffle=True)
    val_loader, _ = create_dataloader(val_dir, preprocess, batch_size=32, shuffle=False)
    test_loader, _ = create_dataloader(test_dir, preprocess, batch_size=32, shuffle=False)
    
    print(f"类别数量: {len(class_names)}")
    print(f"训练样本数: {len(train_loader.dataset)}")
    print(f"验证样本数: {len(val_loader.dataset)}")
    print(f"测试样本数: {len(test_loader.dataset)}")
    
    # 创建模型
    model = CLIP_MLP_MODEL(clip_model, num_classes=len(class_names)).to(device)
    
    # 训练模型
    print("开始训练...")
    train_losses, val_accuracies = train_model(
        model, train_loader, val_loader,model_save_dir, num_epochs=20, lr=0.001
    )