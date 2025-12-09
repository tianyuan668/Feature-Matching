import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2"  # 指定使用1号和2号GPU
import time
import json
import numpy as np
from typing import Dict, List, Union, Optional
from models import ModelFactory, BaseFeatureExtractor
import shutil
#from vector_database import FeatureVectorDatabase
from utils import get_image_paths, get_image_info, validate_image_path,get_image_many_paths
from te import FeatureVectorDatabase
from train import train


class SingleImageInferenceAPI:
    """
    单张图推理接口类 - 重构后使用依赖注入[1,3](@ref)
    """
    
    def __init__(self, feature_extractor: BaseFeatureExtractor, db_path: Optional[str] = None):
        """
        初始化推理API
        
        参数:
            feature_extractor: 特征提取器实例（通过依赖注入）
            db_path: 向量数据库路径
        """
        self.feature_extractor = feature_extractor
        self.db = None
        self.db_loaded = False
        
        if db_path and os.path.exists(f"{db_path}.index"):
            try:
                self.db = FeatureVectorDatabase()
                self.db.load(db_path)
                self.db_loaded = True
                print(f"向量数据库已加载: {db_path}")
            except Exception as e:
                print(f"加载向量数据库失败: {e}")
    
    def extract_features(self, image_path: str) -> Dict:
        """特征提取接口"""
        if not validate_image_path(image_path):
            return {
                "success": False,
                "error": f"图像文件不存在或不可读: {image_path}",
                "feature_vector": None,
                "metadata": {}
            }
        
        try:
            feature_vector = self.feature_extractor.extract_image_features(image_path)
            
            if feature_vector is None:
                return {
                    "success": False,
                    "error": "特征提取失败",
                    "feature_vector": None,
                    "metadata": {}
                }
            
            image_info = get_image_info(image_path)
            
            return {
                "success": True,
                "error": None,
                "feature_dim": len(feature_vector),
                "feature_vector":feature_vector,
                "metadata": {
                    "image_path": image_path,
                    "filename": os.path.basename(image_path),
                    "model_used": str(type(self.feature_extractor).__name__),
                    "image_info": image_info
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"处理过程中发生错误: {str(e)}",
                "feature_vector": None,
                "metadata": {}
            }
    
    def search_similar_images(self, query_image_path: str, top_k: int = 5) -> Dict:
        """相似图像搜索接口"""
        if not self.db_loaded:
            return {
                "success": False,
                "error": "向量数据库未加载，无法进行相似图像搜索",
                "results": [],
                "query_info": {}
            }
        
        if not validate_image_path(query_image_path):
            return {
                "success": False,
                "error": f"查询图像文件不存在: {query_image_path}",
                "results": [],
                "query_info": {}
            }
        
        try:
            query_feature = self.feature_extractor.extract_image_features(query_image_path)
            
            if query_feature is None:
                return {
                    "success": False,
                    "error": "查询图像特征提取失败",
                    "results": [],
                    "query_info": {}
                }
            
            results = self.db.search_similar(query_feature, k=top_k)
            
            search_results = []
            for result in results:
                search_results.append({
                    "rank": result['rank'],
                    "similarity_score": float(result['distance']),
                    "image_path": result['image_path'],
                    "filename": os.path.basename(result['image_path']),
                    "metadata": result['metadata']
                })
            
            query_info = get_image_info(query_image_path)
            
            return {
                "success": True,
                "error": None,
                "results": search_results,
                "query_info": {
                    "query_image": query_image_path,
                    "top_k": top_k,
                    "total_images_in_db": len(self.db.image_paths),
                    "query_image_info": query_info
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"搜索过程中发生错误: {str(e)}",
                "results": [],
                "query_info": {}
            }

def create_vector_database(image_dir: str, db_save_path: str, 
                         model_type: str = "clip", **model_kwargs) -> bool:
    """创建向量数据库的工厂函数"""
    print("=" * 60)
    print("开始创建向量数据库")
    print("=" * 60)
    
    # 使用模型工厂创建特征提取器[2](@ref)
    feature_extractor = ModelFactory.create_extractor(model_type, **model_kwargs)
    
    image_paths = get_image_paths(image_dir)
    if not image_paths:
        print("❌ 错误: 未找到任何图像文件")
        return False
    
    features, valid_paths = feature_extractor.extract_features_batch(image_paths)
    
    if not features:
        print("❌ 错误: 未能成功提取任何特征")
        return False
    
    vector_db = FeatureVectorDatabase(dimension=len(features[0]), index_type="FlatIP")
    
    metadata_list = []
    for i, path in enumerate(valid_paths):
        metadata_list.append({
            "path": path,
            "filename": os.path.basename(path),
            "file_size": os.path.getsize(path),
            "index": i,
            "timestamp": os.path.getctime(path)
        })
    
    vector_db.add_features(features, valid_paths, metadata_list)
    vector_db.save(db_save_path)
    
    print("✅ 向量数据库创建成功!")
    return True

def create_multi_category_database(image_dir_mapping: Dict[str, str], 
                                 db_save_path: str, 
                                 model_type: str = "clip",
                                 batch_size: int = 32, **model_kwargs):
    """
    从多个类别的图像文件夹创建向量数据库
    
    参数:
        image_dir_mapping: 类别到文件夹路径的映射，如 {"cat": "/path/to/cats", "dog": "/path/to/dogs"}
        db_save_path: 数据库保存路径
        feature_extractor: 特征提取器实例
        batch_size: 批处理大小
    """
    print("=" * 60)
    print("开始创建多类别向量数据库")
    print("=" * 60)
    feature_extractor = ModelFactory.create_extractor(model_type, **model_kwargs)
    all_features = []
    all_paths = []
    all_categories = []
    all_metadata = []
    
    for category, image_dir in image_dir_mapping.items():
        print(f"处理类别 '{category}': {image_dir}")
        
        # 获取图像路径
        image_paths = get_image_many_paths(image_dir)
        if not image_paths:
            print(f"⚠️ 警告: 类别 '{category}' 下未找到图像，跳过")
            continue
        
        # 提取特征
        features, valid_paths = feature_extractor.extract_features_batch(image_paths, batch_size)
        
        if not features:
            print(f"⚠️ 警告: 类别 '{category}' 特征提取失败，跳过")
            continue
        
        all_features.extend(features)
        all_paths.extend(valid_paths)
        all_categories.extend([category] * len(features))
        
        # 准备元数据
        for i, path in enumerate(valid_paths):
            all_metadata.append({
                "path": path,
                "filename": os.path.basename(path),
                "category": category,
                "file_size": os.path.getsize(path),
                "timestamp": os.path.getctime(path)
            })
        
        print(f"✅ 类别 '{category}' 完成: {len(features)} 张图像")
    
    if not all_features:
        print("❌ 错误: 未成功提取任何特征")
        return False
    
    # 创建向量数据库
    vector_db = FeatureVectorDatabase(dimension=len(all_features[0]), index_type="FlatIP")
    vector_db.add_features(all_features, all_paths, all_categories, all_metadata)
    
    # 保存数据库
    vector_db.save(db_save_path)
    
    # 显示统计信息
    stats = vector_db.get_category_statistics()
    print("\n📊 数据库统计信息:")
    print(f"总图像数: {stats['total_images']}")
    print(f"类别数量: {stats['total_categories']}")
    for category, info in stats['categories_detail'].items():
        print(f"  {category}: {info['count']} 张图像 ({info['percentage']})")
    
    print("✅ 多类别向量数据库创建成功!")
    return True

def test_classification(api, test_image_path: str, top_k: int = 5):
    """
    测试图像分类功能
    """
    print(f"\n🔍 测试图像分类: {os.path.basename(test_image_path)}")
    
    # 提取特征
    feature_result = api.extract_features(test_image_path)
    if not feature_result["success"]:
        print(f"❌ 特征提取失败: {feature_result['error']}")
        return
    
    # 进行分类
    classification_result = api.db.classify_image(
        np.array(feature_result["feature_vector"]), 
        k=top_k
    )
    
    if classification_result["success"]:
        print(f"✅ 预测类别: {classification_result['predicted_category']}")
        print(f"📊 置信度: {classification_result['confidence']:.4f}")
        print(f"🗳️  投票结果: {classification_result['vote_based_category']} "
              f"(置信度: {classification_result['vote_confidence']:.2f})")
        if(classification_result['vote_based_category']!="D_faiss"):
            file_name = os.path.basename(test_image_path)
            destination_path = os.path.join(r"/code/017.xt/D_error", file_name)
            shutil.copy(test_image_path, destination_path)
        
        print("\n📈 类别详细分析:")
        for category, info in classification_result["category_breakdown"].items():
            print(f"  {category}: {info['count']}票, 平均相似度: {info['avg_similarity']:.4f}")
    else:
        print(f"❌ 分类失败: {classification_result['error']}")
    
    return classification_result



# 使用示例
def train_(model_tpye,train_dir,clip_name,model_save_path,DB_SAVE_PATH,batch_size):
    
    if model_tpye=="clip_mlp":
        train(train_dir,clip_name,model_save_path)
        model_svae_path = os.path.join(model_save_path,'best_clip_mlp_mode.pth')

        class_names = sorted([d for d in os.listdir(train_dir)
                            if os.path.isdir(os.path.join(train_dir,d))
                            ])
        IMAGE_DIR = {}
        for class_name in class_names:
            IMAGE_DIR[class_name] =  os.path.join(train_dir,class_name)
        
        
        
        create_multi_category_database(IMAGE_DIR,DB_SAVE_PATH,model_tpye,batch_size=batch_size,num_classes = len(IMAGE_DIR),model_path=model_svae_path)

        
    if model_tpye=="clip":
        model_svae_path = os.path.join(model_save_path,'best_clip_mlp_mode.pth')

        class_names = sorted([d for d in os.listdir(train_dir)
                            if os.path.isdir(os.path.join(train_dir,d))
                            ])
        IMAGE_DIR = {}
        for class_name in class_names:
            IMAGE_DIR[class_name] =  os.path.join(train_dir,class_name)
        
        
        create_multi_category_database(IMAGE_DIR,DB_SAVE_PATH,model_tpye,batch_size=batch_size,num_classes = len(IMAGE_DIR),model_path=model_svae_path)

def detect(model_tpye,input_path,clip_name,num_classes,model_path,DB_SAVE_PATH):
    clip_extractor = ModelFactory.create_extractor(model_tpye, model_name=clip_name,num_classes = num_classes,model_path=model_path)
        
    #创建API实例（依赖注入）
    api = SingleImageInferenceAPI(
        feature_extractor=clip_extractor,
        db_path=DB_SAVE_PATH
    )
    
    paths = get_image_paths(input_path)
    for path in paths:
        test_classification(api,path, 1)

if __name__=="__main__":
    model_path = r"/code/017.xt/FENGXIAN/best_clip_mlp_mode.pth"
    train_dir = r"/code/017.xt/FENGXIAN"
    clip_name = "ViT-B/32"
    model_save_path = r"/code/017.xt/FENGXIAN"
    batch_size = 32
    DB_SAVE_PATH = "./vector_db/C_faiss_32_BH"  # 数据库保存路径
    model_tpye = "clip_mlp" #选用特征提取模式（clip与clip_mlp）
    input_path = r"/code/017.xt/中控台缝线_9-10月/D_faiss"
    num_classes = 3
    #input_path = r"/datasets/013.nzc/智能体/材质识别/845座椅材质/classified/头枕_H"
    
    train_(model_tpye=model_tpye,train_dir=train_dir,clip_name=clip_name,model_save_path=model_save_path,DB_SAVE_PATH=DB_SAVE_PATH,batch_size=batch_size)

    detect(model_tpye=model_tpye,clip_name=clip_name, input_path=input_path,num_classes=num_classes,model_path=model_path,DB_SAVE_PATH=DB_SAVE_PATH)