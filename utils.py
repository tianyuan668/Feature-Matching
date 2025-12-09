import os
from PIL import Image
from typing import List, Dict, Any
from typing import List, Union
def get_image_paths(directory: str, extensions: List[str] = None) -> List[str]:
    """获取目录中所有图像文件的路径"""
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    image_paths = []
    for filename in os.listdir(directory):
        if any(filename.lower().endswith(ext) for ext in extensions):
            image_paths.append(os.path.join(directory, filename))
    
    print(f"在目录 {directory} 中找到 {len(image_paths)} 张图像")
    return image_paths

def get_image_many_paths(directory: Union[str, bytes, os.PathLike], extensions: List[str] = None) -> List[str]:
    if not isinstance(directory, (str, bytes, os.PathLike)):
        raise TypeError(f"directory参数必须是字符串、字节或os.PathLike类型，但传入的是 {type(directory)} 类型")
    
    # 检查目录是否存在
    if not os.path.exists(directory):
        raise FileNotFoundError(f"目录不存在: {directory}")
    
    if not os.path.isdir(directory):
        raise NotADirectoryError(f"路径不是目录: {directory}")
    
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    image_paths = []
    try:
        for filename in os.listdir(directory):
            # 构建完整路径[2](@ref)
            full_path = os.path.join(directory, filename)
            
            # 检查是否为文件且扩展名匹配
            if os.path.isfile(full_path) and any(filename.lower().endswith(ext) for ext in extensions):
                image_paths.append(full_path)
                
    except PermissionError as e:
        print(f"权限错误，无法访问目录 {directory}: {e}")
        return []
    except Exception as e:
        print(f"读取目录时发生错误 {directory}: {e}")
        return []
    
    print(f"在目录 {directory} 中找到 {len(image_paths)} 张图像")
    return image_paths

def get_image_info(image_path: str) -> Dict[str, Any]:
    """获取图像基本信息"""
    try:
        with Image.open(image_path) as img:
            return {
                "format": img.format or "unknown",
                "size": img.size,
                "mode": img.mode,
                "file_size": os.path.getsize(image_path)
            }
    except Exception:
        return {
            "format": "unknown",
            "size": (0, 0),
            "mode": "unknown",
            "file_size": 0
        }

def validate_image_path(image_path: str) -> bool:
    """验证图像路径是否存在且可读"""
    if not os.path.exists(image_path):
        return False
    
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False