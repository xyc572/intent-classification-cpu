import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
import joblib
import os

# 定义训练数据
training_data = [
    ("1+1等于多少？", "计算"),
    ("2+3等于几？", "计算"),
    ("15乘以8是多少？", "计算"),
    ("100除以4等于几？", "计算"),
    ("请画一只猫", "绘画"),
    ("帮我画一只小狗", "绘画"),
    ("画一个太阳", "绘画"),
    ("帮我画一座山", "绘画"),
    ("帮我写一篇关于人工智能的文章", "写作"),
    ("请给我写一篇关于机器学习的文章", "写作"),
    ("写一首诗", "写作"),
    ("写一个故事", "写作"),
    ("今天天气怎么样？", "天气"),
    ("明天会下雨吗？", "天气"),
    ("北京气温多少？", "天气"),
    ("上海天气如何？", "天气"),
    ("给我推荐一本书", "推荐"),
    ("有什么好看的电影？", "推荐"),
    ("推荐一首歌", "推荐"),
    ("推荐一个游戏", "推荐"),
    ("如何做一个简单的蛋糕？", "烹饪"),
    ("怎么做红烧肉？", "烹饪"),
    ("告诉我番茄炒蛋的做法", "烹饪"),
    ("怎么做意大利面？", "烹饪"),
    ("帮我查一下明天的航班", "查询"),
    ("查询北京到上海的火车", "查询"),
    ("查一下我的快递", "查询"),
    ("查询今天的新闻", "查询"),
    ("给我讲个笑话", "娱乐"),
    ("我想听音乐", "娱乐"),
    ("播放周杰伦的歌", "娱乐"),
    ("讲个有趣的故事", "娱乐"),
]

def train_model():
    print("=== 意图分类模型训练程序 (Python) ===")
    
    # 准备数据
    texts = [item[0] for item in training_data]
    labels = [item[1] for item in training_data]
    
    # 编码标签
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(labels)
    
    # 创建pipeline: TF-IDF + 逻辑回归（使用默认参数）
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            analyzer='char_wb'
        )),
        ('clf', LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=42
        ))
    ])
    
    # 训练模型
    print("开始训练模型...")
    pipeline.fit(texts, y_encoded)
    
    # 保存模型和标签编码器
    model_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(model_dir, "intent_classification_model.pkl")
    
    model_artifacts = {
        'pipeline': pipeline,
        'label_encoder': label_encoder,
        'classes': label_encoder.classes_.tolist()
    }
    
    joblib.dump(model_artifacts, model_path)
    
    # 输出训练信息
    print(f"模型训练完成！")
    print(f"模型保存路径: {model_path}")
    print(f"模型文件大小: {os.path.getsize(model_path)} bytes")
    print(f"\n训练类别数量: {len(label_encoder.classes_)}")
    print(f"训练类别: {', '.join(label_encoder.classes_)}")
    print(f"训练样本数量: {len(training_data)}")
    
    return pipeline, label_encoder

if __name__ == "__main__":
    train_model()
    print("\n请将模型文件复制到测试项目的目录中使用")