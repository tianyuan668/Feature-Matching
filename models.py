import torch
import clip
from PIL import Image
from typing import Optional
import os
from model import CLIP_MLP_MODEL

class BaseFeatureExtractor:
    """特征提取器基类，定义统一接口"""
    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.preprocess = None
    
    def extract_image_features(self, image_path: str):
        """从单张图像提取特征 - 抽象方法"""
        raise NotImplementedError
    
    def extract_features_batch(self, image_paths: list, batch_size: int = 32):
        """批量提取特征 - 抽象方法"""
        raise NotImplementedError

class CLIPFeatureExtractor(BaseFeatureExtractor):
    """CLIP模型特征提取器"""
    
    def __init__(self, num_classes: int, model_path : str ,model_name: str = "ViT-B/32", device: Optional[str] = None):
        super().__init__(device)
        self.model_name = model_name
        self._load_model()
    
    def _load_model(self):
        """加载CLIP模型"""
        print(f"加载CLIP模型: {self.model_name}")
        self.model, self.preprocess = clip.load(self.model_name, device=self.device)
        self.model.eval()
        print("模型加载完成!")
    
    def extract_image_features(self, image_path: str):
        """从单张图像提取特征向量"""
        try:
            image = Image.open(image_path).convert("RGB")
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                image_features /= image_features.norm(dim=-1, keepdim=True)
            
            return image_features.cpu().numpy().astype('float32')[0]
        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {e}")
            return None
    
    def extract_features_batch(self, image_paths: list, batch_size: int = 32):
        """批量提取图像特征"""
        from tqdm import tqdm
        
        features_list = []
        valid_paths = []
        
        print(f"开始处理 {len(image_paths)} 张图像...")
        
        for i in tqdm(range(0, len(image_paths), batch_size)):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []
            valid_batch_paths = []
            
            for img_path in batch_paths:
                try:
                    image = Image.open(img_path).convert("RGB")
                    image_input = self.preprocess(image)
                    batch_images.append(image_input)
                    valid_batch_paths.append(img_path)
                except Exception as e:
                    print(f"跳过图像 {img_path}: {e}")
                    continue
            
            if not batch_images:
                continue
            
            try:
                image_tensor = torch.stack(batch_images).to(self.device)
                
                with torch.no_grad():
                    batch_features = self.model.encode_image(image_tensor)
                    batch_features /= batch_features.norm(dim=-1, keepdim=True)
                
                features_list.extend(batch_features.cpu().numpy().astype('float32'))
                valid_paths.extend(valid_batch_paths)
                
            except Exception as e:
                print(f"批次处理出错: {e}")
                continue
        
        print(f"成功处理 {len(features_list)} 张图像")
        return features_list, valid_paths

class CLIP_MLP_FeatureExtractor(BaseFeatureExtractor):
    def __init__(self, num_classes: int, model_path : str ,model_name: str = "ViT-B/32" ,device: Optional[str] = None):
        super().__init__(device)
        self.model_name = model_name
        self.num_classes = num_classes
        self.model_path = model_path
        self._load_model()
    
    def _load_model(self):
        print(f"加载CLIP_MLP模型：{self.model_name}")
        self.clip_model,self.preprocess = clip.load(self.model_name,device=self.device)
        self.model = CLIP_MLP_MODEL(self.clip_model,self.num_classes)
        checkpoint = torch.load(self.model_path)
        self.model.load_state_dict(checkpoint, strict=False) 
        self.model.to(self.device)
        self.model.eval()
        print("模型加载完成！")
    
    def extract_image_features(self, image_path: str):
        try:
            image = Image.open(image_path).convert("RGB")
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            
            self.model.register_hooks()

            with torch.no_grad():
                _ , image_features = self.model(image_input,return_features=True)
                image_features /= image_features.norm(dim=-1,keepdim=True)
            self.model.remove_hooks()
            return image_features.cpu().numpy().astype("float32")[0]

        except Exception as e:
            print(f"处理图像{image_path}时候出错：{e}")
            return None
    
    def extract_features_batch(self, image_paths: list, batch_size: int = 32):
        from tqdm import tqdm

        features_list = []
        valid_paths = []

        print(f"开始处理 {len(image_paths)} 张图像...")

        for i in tqdm(range(0,len(image_paths),batch_size)):
            batch_paths = image_paths[i:i+batch_size]
            batch_images = []
            valid_batch_paths = []

            for img_path in batch_paths:
                try:
                    image = Image.open(img_path).convert("RGB")
                    image_input = self.preprocess(image)
                    batch_images.append(image_input)
                    valid_batch_paths.append(img_path)
                except Exception as e:
                    print(f"跳过图像{img_path}:{e}")
                    continue
            if not batch_images:
                continue
            
            try:
                image_tensor = torch.stack(batch_images).to(self.device)
                self.model.to(self.device)
                with torch.no_grad():
                    self.model.register_hooks()
                    _,batch_features = self.model(image_tensor, return_features=True)
                    batch_features /= batch_features.norm(dim=-1,keepdim=True)
                features_list.extend(batch_features.cpu().numpy().astype("float32"))
                valid_paths.extend(valid_batch_paths)
            
            except Exception as e:
                print(f"批次处理出错：{e}")
                continue
        print(f"成功处理 {len(features_list)} 张图像")
        return features_list,valid_paths
    
class ModelFactory:
    """模型工厂类，用于创建不同的特征提取器[2](@ref)"""
    
    @staticmethod
    def create_extractor(model_type: str = "clip", **kwargs) -> BaseFeatureExtractor:
        """
        创建特征提取器实例
        
        参数:
            model_type: 模型类型 ("clip", "resnet", 等)
            **kwargs: 传递给具体模型构造函数的参数
            
        返回:
            BaseFeatureExtractor: 特征提取器实例
        """
        if model_type.lower() == "clip_mlp":
            return CLIP_MLP_FeatureExtractor(**kwargs)
        elif model_type.lower() == "clip":
            return CLIPFeatureExtractor(**kwargs)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
    @staticmethod
    def create_extractor(model_type: str = "clip_mlp", **kwargs) -> BaseFeatureExtractor:
        """
        创建特征提取器实例
        
        参数:
            model_type: 模型类型 ("clip", "resnet", 等)
            **kwargs: 传递给具体模型构造函数的参数
            
        返回:
            BaseFeatureExtractor: 特征提取器实例
        """
        if model_type.lower() == "clip_mlp":
            return CLIP_MLP_FeatureExtractor(**kwargs)
        elif model_type.lower() == "clip":
            return CLIPFeatureExtractor(**kwargs)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")