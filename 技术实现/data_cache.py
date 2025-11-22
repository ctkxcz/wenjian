"""
数据缓存模块
用于保存和加载预处理后的数据，避免重复处理
"""
import pickle
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import hashlib


class DataCache:
    """数据缓存类"""
    
    def __init__(self, cache_dir: str = "cache"):
        """
        初始化缓存管理器
        
        Args:
            cache_dir: 缓存目录
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
    
    def get_cache_key(self, data_info: dict) -> str:
        """
        生成缓存键
        
        Args:
            data_info: 数据信息字典（包含数据路径、样本数量等）
            
        Returns:
            缓存键（文件名）
        """
        # 使用数据信息生成唯一键
        key_str = f"{data_info.get('data_root', '')}_{data_info.get('total_samples', 0)}_{data_info.get('max_samples', 'all')}"
        return hashlib.md5(key_str.encode()).hexdigest()[:16]
    
    def save_processed_data(self, 
                           processed_images: List[np.ndarray],
                           original_grays: List[np.ndarray],
                           labels: List[int],
                           filenames: List[str],
                           data_info: dict):
        """
        保存预处理后的数据
        
        Args:
            processed_images: 预处理后的二值图像列表
            original_grays: 原始灰度图像列表
            labels: 标签列表
            filenames: 文件名列表
            data_info: 数据信息字典
        """
        cache_key = self.get_cache_key(data_info)
        cache_file = self.cache_dir / f"processed_data_{cache_key}.pkl"
        
        cache_data = {
            'processed_images': processed_images,
            'original_grays': original_grays,
            'labels': labels,
            'filenames': filenames,
            'data_info': data_info
        }
        
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f)
        
        print(f"✓ 预处理数据已保存到: {cache_file}")
        return cache_file
    
    def load_processed_data(self, data_info: dict) -> Optional[Tuple]:
        """
        加载预处理后的数据
        
        Args:
            data_info: 数据信息字典
            
        Returns:
            如果找到缓存，返回 (processed_images, original_grays, labels, filenames)
            否则返回 None
        """
        cache_key = self.get_cache_key(data_info)
        cache_file = self.cache_dir / f"processed_data_{cache_key}.pkl"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    cache_data = pickle.load(f)
                
                print(f"✓ 从缓存加载预处理数据: {cache_file}")
                return (
                    cache_data['processed_images'],
                    cache_data['original_grays'],
                    cache_data['labels'],
                    cache_data['filenames']
                )
            except Exception as e:
                print(f"⚠ 加载缓存失败: {e}")
                return None
        
        return None
    
    def list_caches(self) -> List[Path]:
        """
        列出所有缓存文件
        
        Returns:
            缓存文件路径列表
        """
        return list(self.cache_dir.glob("processed_data_*.pkl"))
    
    def clear_cache(self):
        """清除所有缓存"""
        cache_files = self.list_caches()
        for cache_file in cache_files:
            cache_file.unlink()
        print(f"✓ 已清除 {len(cache_files)} 个缓存文件")

