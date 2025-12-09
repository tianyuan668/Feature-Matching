import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Any

class FeatureVectorDatabase:
    """特征向量数据库管理类[1](@ref)"""
    
    def __init__(self, dimension: int = 512, index_type: str = "FlatIP"):
        self.dimension = dimension
        self.image_paths = []
        self.image_metadata = {}
        
        if index_type == "FlatIP":
            self.index = faiss.IndexFlatIP(dimension)
        else:
            self.index = faiss.IndexFlatL2(dimension)
        
        print(f"创建 {index_type} 索引，维度: {dimension}")
    
    def add_features(self, features: List, image_paths: List[str], 
                    metadata_list: List[Dict] = None):
        """添加特征向量到数据库"""
        if len(features) != len(image_paths):
            raise ValueError("特征数量和图像路径数量不匹配")
        
        features_array = np.array(features).astype('float32')
        
        if len(features_array.shape) == 1:
            features_array = features_array.reshape(1, -1)
        
        start_idx = len(self.image_paths)
        self.index.add(features_array)
        self.image_paths.extend(image_paths)
        
        if metadata_list:
            for i, metadata in enumerate(metadata_list):
                self.image_metadata[start_idx + i] = metadata
        else:
            for i, path in enumerate(image_paths):
                self.image_metadata[start_idx + i] = {
                    "path": path, 
                    "filename": os.path.basename(path),
                    "index": start_idx + i
                }
        
        print(f"成功添加 {len(image_paths)} 个特征向量")
    
    def search_similar(self, query_feature: np.ndarray, k: int = 5):
        """搜索相似特征"""
        query_array = np.array([query_feature]).astype('float32')
        distances, indices = self.index.search(query_array, k)
        
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.image_paths):
                results.append({
                    'rank': i + 1,
                    'distance': float(distance),
                    'index': int(idx),
                    'image_path': self.image_paths[idx],
                    'metadata': self.image_metadata.get(idx, {})
                })
        
        return results
    
    def save(self, save_path: str):
        """保存向量数据库到文件"""
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", 
                   exist_ok=True)
        
        faiss.write_index(self.index, f"{save_path}.index")
        
        db_data = {
            'image_paths': self.image_paths,
            'image_metadata': self.image_metadata,
            'dimension': self.dimension
        }
        
        with open(f"{save_path}_paths.pkl", 'wb') as f:
            pickle.dump(db_data, f)
        
        print(f"向量数据库已保存到: {save_path}.index 和 {save_path}_paths.pkl")
    
    def load(self, load_path: str):
        """从文件加载向量数据库"""
        self.index = faiss.read_index(f"{load_path}.index")
        
        with open(f"{load_path}_paths.pkl", 'rb') as f:
            db_data = pickle.load(f)
        
        self.image_paths = db_data['image_paths']
        self.image_metadata = db_data['image_metadata']
        self.dimension = db_data['dimension']
        
        print(f"向量数据库已加载，包含 {len(self.image_paths)} 个特征向量")