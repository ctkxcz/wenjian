"""
数据加载模块
用于加载真实笔迹和模仿笔迹样本
"""
import os
import cv2
import numpy as np
from typing import List, Tuple
from pathlib import Path


class DataLoader:
    """数据加载器类"""
    
    def __init__(self, data_root: str = "预实验样本"):
        """
        初始化数据加载器
        
        Args:
            data_root: 数据根目录路径
        """
        # 转换为绝对路径，解决相对路径问题
        if not os.path.isabs(data_root):
            # 获取当前脚本所在目录
            try:
                current_dir = Path(__file__).parent
            except NameError:
                current_dir = Path.cwd()
            self.data_root = (current_dir / data_root).resolve()
        else:
            self.data_root = Path(data_root).resolve()
        
        self.real_path = self.data_root / "real"
        self.forged_path = self.data_root / "forged"
        
        # 打印路径用于调试
        print(f"数据根目录: {self.data_root}")
        print(f"真实笔迹路径: {self.real_path} (存在: {self.real_path.exists()})")
        print(f"模仿笔迹路径: {self.forged_path} (存在: {self.forged_path.exists()})")
    
    def load_images(self, folder_path: Path) -> List[Tuple[np.ndarray, str]]:
        """
        加载指定文件夹下的所有图片
        
        Args:
            folder_path: 文件夹路径
            
        Returns:
            图片数组和文件名的列表
        """
        images = []
        if not folder_path.exists():
            return images
        
        # 支持的图片格式
        image_extensions = ['.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG']
        
        for file_path in sorted(folder_path.iterdir()):
            if file_path.suffix in image_extensions:
                # 使用绝对路径并确保编码正确（解决中文路径问题）
                file_path_str = str(file_path.resolve())
                # 使用numpy读取文件，然后通过cv2解码（解决中文路径问题）
                # 这是处理包含中文路径的标准方法
                img_array = np.fromfile(file_path_str, dtype=np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if img is not None:
                    images.append((img, file_path.name))
        
        return images
    
    def load_all_data(self) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """
        加载所有数据（真实和模仿笔迹）
        
        Returns:
            images: 图片数组列表
            labels: 标签列表 (0=真实, 1=模仿)
            filenames: 文件名列表
        """
        images = []
        labels = []
        filenames = []
        
        # 加载真实笔迹
        for person_folder in sorted(self.real_path.iterdir()):
            if person_folder.is_dir():
                person_images = self.load_images(person_folder)
                for img, filename in person_images:
                    images.append(img)
                    labels.append(0)  # 0表示真实笔迹
                    filenames.append(f"real/{person_folder.name}/{filename}")
        
        # 加载模仿笔迹
        for person_folder in sorted(self.forged_path.iterdir()):
            if person_folder.is_dir():
                person_images = self.load_images(person_folder)
                for img, filename in person_images:
                    images.append(img)
                    labels.append(1)  # 1表示模仿笔迹
                    filenames.append(f"forged/{person_folder.name}/{filename}")
        
        return images, labels, filenames
    
    def get_statistics(self) -> dict:
        """
        获取数据统计信息
        
        Returns:
            包含统计信息的字典
        """
        real_count = 0
        forged_count = 0
        
        # 统计真实笔迹数量
        for person_folder in self.real_path.iterdir():
            if person_folder.is_dir():
                real_count += len(self.load_images(person_folder))
        
        # 统计模仿笔迹数量
        for person_folder in self.forged_path.iterdir():
            if person_folder.is_dir():
                forged_count += len(self.load_images(person_folder))
        
        return {
            'real_count': real_count,
            'forged_count': forged_count,
            'total_count': real_count + forged_count,
            'real_ratio': real_count / (real_count + forged_count) if (real_count + forged_count) > 0 else 0,
            'forged_ratio': forged_count / (real_count + forged_count) if (real_count + forged_count) > 0 else 0
        }

