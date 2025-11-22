"""
特征提取模块
提取笔迹的各种特征用于分类
"""
import cv2
import numpy as np
from typing import Dict


class FeatureExtractor:
    """特征提取器类"""
    
    def __init__(self):
        """初始化特征提取器"""
        pass
    
    def extract_stroke_width(self, binary_image: np.ndarray) -> Dict[str, float]:
        """
        提取笔画宽度特征
        
        Args:
            binary_image: 二值化图像（白色为笔画）
            
        Returns:
            包含笔画宽度统计特征的字典
        """
        # 使用距离变换计算笔画宽度
        dist_transform = cv2.distanceTransform(binary_image, cv2.DIST_L2, 5)
        
        # 获取笔画区域的宽度（距离变换值的2倍）
        stroke_widths = dist_transform[dist_transform > 0] * 2
        
        if len(stroke_widths) == 0:
            return {
                'stroke_width_mean': 0,
                'stroke_width_std': 0,
                'stroke_width_max': 0,
                'stroke_width_min': 0,
                'stroke_width_median': 0
            }
        
        return {
            'stroke_width_mean': float(np.mean(stroke_widths)),
            'stroke_width_std': float(np.std(stroke_widths)),
            'stroke_width_max': float(np.max(stroke_widths)),
            'stroke_width_min': float(np.min(stroke_widths)),
            'stroke_width_median': float(np.median(stroke_widths))
        }
    
    def extract_direction_features(self, binary_image: np.ndarray) -> Dict[str, float]:
        """
        提取笔画方向特征
        
        Args:
            binary_image: 二值化图像
            
        Returns:
            包含方向特征的字典
        """
        # 使用Sobel算子计算梯度方向
        sobel_x = cv2.Sobel(binary_image, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(binary_image, cv2.CV_64F, 0, 1, ksize=3)
        
        # 计算方向角度
        angles = np.arctan2(sobel_y, sobel_x) * 180 / np.pi
        angles = angles[binary_image > 0]  # 只考虑笔画区域
        
        if len(angles) == 0:
            return {
                'direction_mean': 0,
                'direction_std': 0,
                'direction_entropy': 0
            }
        
        # 方向直方图
        hist, _ = np.histogram(angles, bins=36, range=(-180, 180))
        hist = hist / (hist.sum() + 1e-10)  # 归一化
        
        # 计算方向熵
        entropy = -np.sum(hist * np.log(hist + 1e-10))
        
        return {
            'direction_mean': float(np.mean(angles)),
            'direction_std': float(np.std(angles)),
            'direction_entropy': float(entropy)
        }
    
    def extract_pressure_features(self, binary_image: np.ndarray, 
                                  original_gray: np.ndarray = None) -> Dict[str, float]:
        """
        提取压力特征（基于笔画宽度和灰度值）
        
        Args:
            binary_image: 二值化图像
            original_gray: 原始灰度图像（可选）
            
        Returns:
            包含压力特征的字典
        """
        features = {}
        
        # 基于笔画宽度的压力特征
        dist_transform = cv2.distanceTransform(binary_image, cv2.DIST_L2, 5)
        stroke_widths = dist_transform[dist_transform > 0] * 2
        
        if len(stroke_widths) > 0:
            features['pressure_mean'] = float(np.mean(stroke_widths))
            features['pressure_std'] = float(np.std(stroke_widths))
            features['pressure_variation'] = float(np.std(stroke_widths) / (np.mean(stroke_widths) + 1e-10))
        else:
            features['pressure_mean'] = 0
            features['pressure_std'] = 0
            features['pressure_variation'] = 0
        
        # 如果有原始灰度图，可以提取灰度相关的压力特征
        if original_gray is not None:
            # 检查尺寸是否匹配，如果不匹配则调整原始灰度图尺寸
            if original_gray.shape != binary_image.shape:
                # 将原始灰度图调整到与二值图像相同的尺寸
                original_gray = cv2.resize(original_gray, 
                                          (binary_image.shape[1], binary_image.shape[0]),
                                          interpolation=cv2.INTER_AREA)
            
            gray_values = original_gray[binary_image > 0]
            if len(gray_values) > 0:
                features['gray_mean'] = float(np.mean(gray_values))
                features['gray_std'] = float(np.std(gray_values))
            else:
                features['gray_mean'] = 0
                features['gray_std'] = 0
        
        return features
    
    def extract_texture_features(self, binary_image: np.ndarray) -> Dict[str, float]:
        """
        提取纹理特征
        
        Args:
            binary_image: 二值化图像
            
        Returns:
            包含纹理特征的字典
        """
        features = {}
        
        # 使用局部二值模式（LBP）提取纹理特征
        # 简化版本：使用局部统计特征
        kernel_size = 5
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
        
        # 局部均值
        local_mean = cv2.filter2D(binary_image.astype(np.float32), -1, kernel)
        
        # 局部方差
        local_var = cv2.filter2D((binary_image.astype(np.float32) - local_mean) ** 2, -1, kernel)
        
        # 提取笔画区域的纹理特征
        stroke_mask = binary_image > 0
        if np.any(stroke_mask):
            features['texture_mean'] = float(np.mean(local_mean[stroke_mask]))
            features['texture_std'] = float(np.std(local_mean[stroke_mask]))
            features['texture_variance_mean'] = float(np.mean(local_var[stroke_mask]))
            features['texture_variance_std'] = float(np.std(local_var[stroke_mask]))
        else:
            features['texture_mean'] = 0
            features['texture_std'] = 0
            features['texture_variance_mean'] = 0
            features['texture_variance_std'] = 0
        
        return features
    
    def extract_geometric_features(self, binary_image: np.ndarray) -> Dict[str, float]:
        """
        提取几何特征
        
        Args:
            binary_image: 二值化图像
            
        Returns:
            包含几何特征的字典
        """
        features = {}
        
        # 计算连通域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_image, connectivity=8
        )
        
        # 基本统计
        h, w = binary_image.shape
        stroke_pixels = np.sum(binary_image > 0)
        total_pixels = h * w
        
        features['stroke_density'] = stroke_pixels / total_pixels if total_pixels > 0 else 0
        features['num_components'] = num_labels - 1  # 减去背景
        
        # 笔画区域的边界框特征
        if num_labels > 1:
            # 找到最大的连通域（主要笔画）
            areas = stats[1:, cv2.CC_STAT_AREA]
            if len(areas) > 0:
                largest_idx = np.argmax(areas) + 1
                bbox = stats[largest_idx]
                
                features['bbox_width'] = bbox[cv2.CC_STAT_WIDTH]
                features['bbox_height'] = bbox[cv2.CC_STAT_HEIGHT]
                features['bbox_ratio'] = (bbox[cv2.CC_STAT_WIDTH] / 
                                         (bbox[cv2.CC_STAT_HEIGHT] + 1e-10))
                features['bbox_area'] = bbox[cv2.CC_STAT_AREA]
            else:
                features['bbox_width'] = 0
                features['bbox_height'] = 0
                features['bbox_ratio'] = 0
                features['bbox_area'] = 0
        else:
            features['bbox_width'] = 0
            features['bbox_height'] = 0
            features['bbox_ratio'] = 0
            features['bbox_area'] = 0
        
        # 轮廓特征
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            # 找到最长的轮廓
            largest_contour = max(contours, key=cv2.contourArea)
            
            # 轮廓周长
            perimeter = cv2.arcLength(largest_contour, True)
            features['perimeter'] = perimeter
            
            # 轮廓面积
            area = cv2.contourArea(largest_contour)
            features['contour_area'] = area
            
            # 圆形度（4π*面积/周长²）
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)
                features['circularity'] = circularity
            else:
                features['circularity'] = 0
            
            # 凸包特征
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                features['solidity'] = area / hull_area  # 实心度
            else:
                features['solidity'] = 0
        else:
            features['perimeter'] = 0
            features['contour_area'] = 0
            features['circularity'] = 0
            features['solidity'] = 0
        
        return features
    
    def extract_smoothness_features(self, binary_image: np.ndarray) -> Dict[str, float]:
        """
        提取平滑度特征（模仿笔迹通常更不自然）
        
        Args:
            binary_image: 二值化图像
            
        Returns:
            包含平滑度特征的字典
        """
        features = {}
        
        # 计算边缘
        edges = cv2.Canny(binary_image, 50, 150)
        
        # 边缘点的曲率（简化版本）
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            largest_contour = max(contours, key=cv2.contourArea)
            
            if len(largest_contour) > 2:
                # 计算轮廓点的曲率变化
                curvature_changes = []
                for i in range(1, len(largest_contour) - 1):
                    p1 = largest_contour[i-1][0]
                    p2 = largest_contour[i][0]
                    p3 = largest_contour[i+1][0]
                    
                    # 计算角度变化
                    v1 = p2 - p1
                    v2 = p3 - p2
                    
                    if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                        cos_angle = np.clip(cos_angle, -1, 1)
                        angle = np.arccos(cos_angle)
                        curvature_changes.append(angle)
                
                if len(curvature_changes) > 0:
                    features['smoothness_mean'] = float(np.mean(curvature_changes))
                    features['smoothness_std'] = float(np.std(curvature_changes))
                    features['smoothness_max'] = float(np.max(curvature_changes))
                else:
                    features['smoothness_mean'] = 0
                    features['smoothness_std'] = 0
                    features['smoothness_max'] = 0
            else:
                features['smoothness_mean'] = 0
                features['smoothness_std'] = 0
                features['smoothness_max'] = 0
        else:
            features['smoothness_mean'] = 0
            features['smoothness_std'] = 0
            features['smoothness_max'] = 0
        
        return features
    
    def extract_all_features(self, binary_image: np.ndarray, 
                            original_gray: np.ndarray = None) -> Dict[str, float]:
        """
        提取所有特征
        
        Args:
            binary_image: 二值化图像
            original_gray: 原始灰度图像（可选）
            
        Returns:
            包含所有特征的字典
        """
        features = {}
        
        # 提取各类特征
        features.update(self.extract_stroke_width(binary_image))
        features.update(self.extract_direction_features(binary_image))
        features.update(self.extract_pressure_features(binary_image, original_gray))
        features.update(self.extract_texture_features(binary_image))
        features.update(self.extract_geometric_features(binary_image))
        features.update(self.extract_smoothness_features(binary_image))
        
        return features
    
    def features_to_vector(self, features: Dict[str, float]) -> np.ndarray:
        """
        将特征字典转换为特征向量
        
        Args:
            features: 特征字典
            
        Returns:
            特征向量
        """
        # 按固定顺序提取特征值
        feature_order = sorted(features.keys())
        return np.array([features[key] for key in feature_order])

