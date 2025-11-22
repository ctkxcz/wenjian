"""
分类算法模块
使用多种机器学习算法进行笔迹鉴别
"""
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
import joblib
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')


class HandwritingClassifier:
    """笔迹分类器类"""
    
    def __init__(self, classifier_type: str = 'svm'):
        """
        初始化分类器
        
        Args:
            classifier_type: 分类器类型 ('svm', 'rf', 'gb', 'lr', 'knn')
        """
        self.classifier_type = classifier_type
        self.scaler = StandardScaler()
        self.classifier = self._create_classifier()
        self.pipeline = Pipeline([
            ('scaler', self.scaler),
            ('classifier', self.classifier)
        ])
        self.is_trained = False
    
    def _create_classifier(self):
        """创建分类器"""
        if self.classifier_type == 'svm':
            return SVC(kernel='rbf', probability=True, random_state=42)
        elif self.classifier_type == 'rf':
            return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        elif self.classifier_type == 'gb':
            return GradientBoostingClassifier(n_estimators=100, random_state=42)
        elif self.classifier_type == 'lr':
            return LogisticRegression(max_iter=1000, random_state=42)
        elif self.classifier_type == 'knn':
            return KNeighborsClassifier(n_neighbors=5)
        else:
            raise ValueError(f"未知的分类器类型: {self.classifier_type}")
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              test_size: float = 0.2, random_state: int = 42) -> Dict:
        """
        训练分类器
        
        Args:
            X: 特征矩阵
            y: 标签向量
            test_size: 测试集比例
            random_state: 随机种子
            
        Returns:
            包含训练结果的字典
        """
        # 验证输入
        if len(X) != len(y):
            raise ValueError(f"特征矩阵和标签向量长度不匹配: X={len(X)}, y={len(y)}")
        
        # 检查是否可以分层抽样（每个类别至少需要2个样本）
        unique_labels, counts = np.unique(y, return_counts=True)
        can_stratify = len(unique_labels) >= 2 and all(counts >= 2)
        
        # 划分训练集和测试集
        if can_stratify:
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state, stratify=y
                )
            except ValueError:
                # 如果分层失败，使用普通划分
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )
        else:
            # 样本太少，不使用分层抽样
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        
        # 训练
        self.pipeline.fit(X_train, y_train)
        self.is_trained = True
        
        # 预测
        y_train_pred = self.pipeline.predict(X_train)
        y_test_pred = self.pipeline.predict(X_test)
        
        # 计算指标
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        train_precision = precision_score(y_train, y_train_pred, average='weighted')
        test_precision = precision_score(y_test, y_test_pred, average='weighted')
        
        train_recall = recall_score(y_train, y_train_pred, average='weighted')
        test_recall = recall_score(y_test, y_test_pred, average='weighted')
        
        train_f1 = f1_score(y_train, y_train_pred, average='weighted')
        test_f1 = f1_score(y_test, y_test_pred, average='weighted')
        
        # 混淆矩阵
        train_cm = confusion_matrix(y_train, y_train_pred)
        test_cm = confusion_matrix(y_test, y_test_pred)
        
        results = {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_precision': train_precision,
            'test_precision': test_precision,
            'train_recall': train_recall,
            'test_recall': test_recall,
            'train_f1': train_f1,
            'test_f1': test_f1,
            'train_cm': train_cm,
            'test_cm': test_cm,
            'X_test': X_test,
            'y_test': y_test,
            'y_test_pred': y_test_pred
        }
        
        return results
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, 
                       cv: int = 5) -> Dict:
        """
        交叉验证
        
        Args:
            X: 特征矩阵
            y: 标签向量
            cv: 交叉验证折数
            
        Returns:
            包含交叉验证结果的字典
        """
        # 检查是否可以分层交叉验证
        unique_labels, counts = np.unique(y, return_counts=True)
        can_stratify = len(unique_labels) >= 2 and all(counts >= cv)
        
        if can_stratify:
            skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
            scores = cross_val_score(
                self.pipeline, X, y, cv=skf, 
                scoring='accuracy', n_jobs=-1
            )
        else:
            # 样本太少，使用普通K折交叉验证
            from sklearn.model_selection import KFold
            kf = KFold(n_splits=min(cv, len(X)), shuffle=True, random_state=42)
            scores = cross_val_score(
                self.pipeline, X, y, cv=kf, 
                scoring='accuracy', n_jobs=-1
            )
        
        return {
            'cv_scores': scores,
            'cv_mean': np.mean(scores),
            'cv_std': np.std(scores)
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测标签
        """
        if not self.is_trained:
            raise ValueError("分类器尚未训练，请先调用train方法")
        return self.pipeline.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测概率
        """
        if not self.is_trained:
            raise ValueError("分类器尚未训练，请先调用train方法")
        return self.pipeline.predict_proba(X)
    
    def save_model(self, filepath: str):
        """
        保存模型
        
        Args:
            filepath: 保存路径
        """
        if not self.is_trained:
            raise ValueError("分类器尚未训练，无法保存")
        joblib.dump(self.pipeline, filepath)
        print(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath: str):
        """
        加载模型
        
        Args:
            filepath: 模型路径
        """
        self.pipeline = joblib.load(filepath)
        self.is_trained = True
        print(f"模型已从 {filepath} 加载")


class EnsembleClassifier:
    """集成分类器（多个分类器的投票）"""
    
    def __init__(self, classifiers: List[str] = None):
        """
        初始化集成分类器
        
        Args:
            classifiers: 分类器类型列表
        """
        if classifiers is None:
            classifiers = ['svm', 'rf', 'gb']
        
        self.classifiers = [HandwritingClassifier(ct) for ct in classifiers]
        self.is_trained = False
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              test_size: float = 0.2, random_state: int = 42) -> Dict:
        """
        训练所有分类器
        
        Args:
            X: 特征矩阵
            y: 标签向量
            test_size: 测试集比例
            random_state: 随机种子
            
        Returns:
            包含训练结果的字典
        """
        # 验证输入
        if len(X) != len(y):
            raise ValueError(f"特征矩阵和标签向量长度不匹配: X={len(X)}, y={len(y)}")
        
        # 检查是否可以分层抽样
        unique_labels, counts = np.unique(y, return_counts=True)
        can_stratify = len(unique_labels) >= 2 and all(counts >= 2)
        
        if can_stratify:
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state, stratify=y
                )
            except ValueError:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        
        # 训练所有分类器
        for clf in self.classifiers:
            clf.train(X_train, y_train, test_size=0, random_state=random_state)
        
        self.is_trained = True
        
        # 集成预测（投票）
        y_test_pred = self.predict(X_test)
        
        # 计算指标
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred, average='weighted')
        test_recall = recall_score(y_test, y_test_pred, average='weighted')
        test_f1 = f1_score(y_test, y_test_pred, average='weighted')
        test_cm = confusion_matrix(y_test, y_test_pred)
        
        return {
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_f1': test_f1,
            'test_cm': test_cm,
            'X_test': X_test,
            'y_test': y_test,
            'y_test_pred': y_test_pred
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        集成预测（投票）
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测标签
        """
        if not self.is_trained:
            raise ValueError("分类器尚未训练")
        
        # 获取所有分类器的预测
        predictions = np.array([clf.predict(X) for clf in self.classifiers])
        
        # 投票（多数投票）
        y_pred = []
        for i in range(X.shape[0]):
            votes = predictions[:, i]
            y_pred.append(np.bincount(votes.astype(int)).argmax())
        
        return np.array(y_pred)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        集成预测概率（平均）
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测概率
        """
        if not self.is_trained:
            raise ValueError("分类器尚未训练")
        
        # 获取所有分类器的预测概率
        probas = [clf.predict_proba(X) for clf in self.classifiers]
        
        # 平均概率
        return np.mean(probas, axis=0)

