import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Any, Optional
from collections import defaultdict, Counter

class FeatureVectorDatabase:
    """支持多类别的特征向量数据库管理类"""
    
    def __init__(self, dimension: int = 512, index_type: str = "FlatIP"):
        self.dimension = dimension
        self.image_paths = []
        self.image_metadata = {}
        self.category_mapping = {}  # 索引到类别的映射
        self.category_indices = defaultdict(list)  # 类别到索引列表的映射
        self.category_stats = {}  # 类别统计信息
        
        if index_type == "FlatIP":
            self.index = faiss.IndexFlatIP(dimension)
        else:
            self.index = faiss.IndexFlatL2(dimension)
        
        print(f"创建 {index_type} 索引，维度: {dimension}")
    
    def add_features(self, features: List, image_paths: List[str], 
                    categories: List[str], metadata_list: List[Dict] = None):
        """
        添加特征向量到数据库，支持类别标签
        
        参数:
            features: 特征向量列表
            image_paths: 图像路径列表
            categories: 类别标签列表
            metadata_list: 元数据列表（可选）
        """
        if len(features) != len(image_paths) or len(features) != len(categories):
            raise ValueError("特征数量、图像路径数量和类别数量不匹配")
        
        features_array = np.array(features).astype('float32')
        
        if len(features_array.shape) == 1:
            features_array = features_array.reshape(1, -1)
        
        start_idx = len(self.image_paths)
        self.index.add(features_array)
        self.image_paths.extend(image_paths)
        
        # 添加类别信息
        for i, category in enumerate(categories):
            idx = start_idx + i
            self.category_mapping[idx] = category
            self.category_indices[category].append(idx)
        
        # 添加元数据
        if metadata_list:
            for i, metadata in enumerate(metadata_list):
                self.image_metadata[start_idx + i] = metadata
        else:
            for i, path in enumerate(image_paths):
                self.image_metadata[start_idx + i] = {
                    "path": path, 
                    "filename": os.path.basename(path),
                    "index": start_idx + i,
                    "category": categories[i]
                }
        
        # 更新类别统计
        self._update_category_stats()
        
        print(f"成功添加 {len(image_paths)} 个特征向量，涉及 {len(set(categories))} 个类别")
    
    def search_similar(self, query_feature: np.ndarray, k: int = 5, 
                      category_filter: Optional[str] = None):
        """
        搜索相似特征，支持按类别过滤
        
        参数:
            query_feature: 查询特征向量
            k: 返回最相似的k个结果
            category_filter: 类别过滤条件（可选）
        """
        query_array = np.array([query_feature]).astype('float32')
        
        # 如果指定了类别过滤，先获取该类别下的索引
        if category_filter and category_filter in self.category_indices:
            category_indices = self.category_indices[category_filter]
            if len(category_indices) == 0:
                return []
            
            # 创建临时索引进行搜索
            temp_features = self.index.reconstruct_batch(category_indices)
            temp_index = faiss.IndexFlatIP(self.dimension)
            temp_index.add(temp_features)
            
            distances, local_indices = temp_index.search(query_array, min(k, len(category_indices)))
            # 将局部索引映射回全局索引
            indices = [category_indices[i] for i in local_indices[0]]
        else:
            # 全局搜索
            distances, indices = self.index.search(query_array, k)
            indices = indices[0]
            distances = distances[0]
        
        results = []
        for i, (distance, idx) in enumerate(zip(distances, indices)):
            if idx < len(self.image_paths):  # 确保索引有效
                results.append({
                    'rank': i + 1,
                    'distance': float(distance),
                    'index': int(idx),
                    'image_path': self.image_paths[idx],
                    'category': self.category_mapping.get(idx, "unknown"),
                    'metadata': self.image_metadata.get(idx, {})
                })
        
        return results
    
    def classify_image(self, query_feature: np.ndarray, k: int = 5) -> Dict[str, Any]:
        """
        分类图像：找出最可能的类别
        
        参数:
            query_feature: 查询特征向量
            k: 近邻数量
            
        返回:
            dict: 分类结果
        """
        # 搜索最相似的k个样本
        results = self.search_similar(query_feature, k=k)
        
        if not results:
            return {"success": False, "error": "没有找到相似图像"}
        
        # 统计各类别出现次数（投票机制）
        category_votes = Counter([result['category'] for result in results])
        most_common_category, vote_count = category_votes.most_common(1)[0]
        
        # 计算与每个类别的平均相似度[1,4](@ref)
        category_similarities = defaultdict(list)
        for result in results:
            category_similarities[result['category']].append(result['distance'])
        
        avg_similarities = {
            category: np.mean(similarities) 
            for category, similarities in category_similarities.items()
        }
        
        # 找到平均相似度最高的类别
        best_category = max(avg_similarities.items(), key=lambda x: x[1])[0]
        
        return {
            "success": True,
            "predicted_category": best_category,
            "confidence": float(avg_similarities[best_category]),
            "vote_based_category": most_common_category,
            "vote_confidence": vote_count / k,
            "category_breakdown": {
                category: {
                    "count": len(similarities),
                    "avg_similarity": float(np.mean(similarities)),
                    "max_similarity": float(np.max(similarities))
                }
                for category, similarities in category_similarities.items()
            },
            "top_matches": results[:3]  # 返回前3个最相似的结果
        }
    
    def get_category_statistics(self) -> Dict[str, Any]:
        """获取类别统计信息"""
        return {
            "total_images": len(self.image_paths),
            "total_categories": len(self.category_indices),
            "categories_detail": {
                category: {
                    "count": len(indices),
                    "percentage": f"{(len(indices) / len(self.image_paths)) * 100:.1f}%"
                }
                for category, indices in self.category_indices.items()
            },
            "most_popular_category": max(self.category_indices.items(), 
                                       key=lambda x: len(x[1]))[0] if self.category_indices else "None"
        }
    
    def search_by_category(self, category: str) -> List[Dict]:
        """获取特定类别的所有图像"""
        if category not in self.category_indices:
            return []
        
        results = []
        for idx in self.category_indices[category]:
            results.append({
                'index': idx,
                'image_path': self.image_paths[idx],
                'category': category,
                'metadata': self.image_metadata.get(idx, {})
            })
        
        return results
    
    def _update_category_stats(self):
        """更新类别统计信息"""
        self.category_stats = {
            category: len(indices) 
            for category, indices in self.category_indices.items()
        }
    
    def save(self, save_path: str):
        """保存向量数据库到文件"""
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", 
                   exist_ok=True)
        
        faiss.write_index(self.index, f"{save_path}.index")
        
        db_data = {
            'image_paths': self.image_paths,
            'image_metadata': self.image_metadata,
            'category_mapping': dict(self.category_mapping),
            'category_indices': dict(self.category_indices),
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
        self.category_mapping = db_data['category_mapping']
        self.category_indices = defaultdict(list, db_data['category_indices'])
        self.dimension = db_data['dimension']
        
        self._update_category_stats()
        
        print(f"向量数据库已加载，包含 {len(self.image_paths)} 个特征向量，{len(self.category_indices)} 个类别")