import clip
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from tqdm import tqdm

class CLIP_MLP_MODEL(nn.Module):
    """
    扩展CLIP MLP分类器，支持特征提取
    """
    def __init__(self, clip_model, num_classes, hidden_dim=512, dropout=0.1):
        super(CLIP_MLP_MODEL, self).__init__()
        self.clip = clip_model
        self.feature_dim = clip_model.visual.output_dim
        
        # 2层MLP分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # 存储中间特征
        self.features = {}
        self.hooks = []
        
        # 冻结CLIP参数
        for param in self.clip.parameters():
            param.requires_grad = False
    
    def register_hooks(self):
        """注册钩子来提取第一层MLP的特征"""
        def get_features_hook(module, input, output):
            self.features['mlp_first_layer'] = output
        
        # 为MLP的第一层注册前向钩子
        first_layer = self.classifier[0]  # 第一层线性层
        hook = first_layer.register_forward_hook(get_features_hook)
        self.hooks.append(hook)
    
    def remove_hooks(self):
        """移除所有钩子"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def forward(self, images, return_features=False):
        # 提取CLIP视觉特征
        with torch.no_grad():
            image_features = self.clip.encode_image(images)
        
        # MLP分类
        mlp_output = self.classifier(image_features.float())
        
        if return_features:
            return mlp_output, self.features.get('mlp_first_layer', None)
        return mlp_output
