import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
import joblib
import os

# 扩充训练数据
enhanced_training_data = [
    # 计算类 (10个样本)
    ("1+1等于多少？", "计算"),
    ("2+3等于几？", "计算"),
    ("15乘以8是多少？", "计算"),
    ("100除以4等于几？", "计算"),
    ("5+5等于几", "计算"),
    ("10-3是多少", "计算"),
    ("9*9等于", "计算"),
    ("20除以5", "计算"),
    ("计算一下100+200", "计算"),
    ("3的平方是多少", "计算"),
    
    # 绘画类 (10个样本)
    ("请画一只猫", "绘画"),
    ("帮我画一只小狗", "绘画"),
    ("画一个太阳", "绘画"),
    ("帮我画一座山", "绘画"),
    ("画一幅风景画", "绘画"),
    ("能画个人像吗", "绘画"),
    ("帮我画朵花", "绘画"),
    ("画个房子", "绘画"),
    ("想画一只鸟", "绘画"),
    ("画一幅漫画", "绘画"),
    
    # 写作类 (10个样本)
    ("帮我写一篇关于人工智能的文章", "写作"),
    ("请给我写一篇关于机器学习的文章", "写作"),
    ("写一首诗", "写作"),
    ("写一个故事", "写作"),
    ("帮我写篇作文", "写作"),
    ("写一篇日记", "写作"),
    ("写个小说开头", "写作"),
    ("写一封感谢信", "写作"),
    ("帮我写份报告", "写作"),
    ("写篇读后感", "写作"),
    
    # 天气类 (10个样本)
    ("今天天气怎么样？", "天气"),
    ("明天会下雨吗？", "天气"),
    ("北京气温多少？", "天气"),
    ("上海天气如何？", "天气"),
    ("今天热不热", "天气"),
    ("明天会下雪吗", "天气"),
    ("周末天气好吗", "天气"),
    ("广州气温", "天气"),
    ("天气预报", "天气"),
    ("今天适合出门吗", "天气"),
    
    # 推荐类 (10个样本)
    ("给我推荐一本书", "推荐"),
    ("有什么好看的电影？", "推荐"),
    ("推荐一首歌", "推荐"),
    ("推荐一个游戏", "推荐"),
    ("有什么好吃的餐厅", "推荐"),
    ("推荐个旅游景点", "推荐"),
    ("好看的电视剧", "推荐"),
    ("推荐个手机", "推荐"),
    ("有什么好听的音乐", "推荐"),
    ("推荐个学习软件", "推荐"),
    
    # 烹饪类 (10个样本)
    ("如何做一个简单的蛋糕？", "烹饪"),
    ("怎么做红烧肉？", "烹饪"),
    ("告诉我番茄炒蛋的做法", "烹饪"),
    ("怎么做意大利面？", "烹饪"),
    ("如何煮米饭", "烹饪"),
    ("怎么做炒青菜", "烹饪"),
    ("煲汤的方法", "烹饪"),
    ("怎么做饺子", "烹饪"),
    ("如何做面条", "烹饪"),
    ("炒鸡蛋的做法", "烹饪"),
    
    # 查询类 (10个样本)
    ("帮我查一下明天的航班", "查询"),
    ("查询北京到上海的火车", "查询"),
    ("查一下我的快递", "查询"),
    ("查询今天的新闻", "查询"),
    ("查查附近的加油站", "查询"),
    ("帮我搜索一下", "查询"),
    ("查找资料", "查询"),
    ("查一下价格", "查询"),
    ("查询路线", "查询"),
    ("搜索信息", "查询"),
    
    # 娱乐类 (10个样本)
    ("给我讲个笑话", "娱乐"),
    ("我想听音乐", "娱乐"),
    ("播放周杰伦的歌", "娱乐"),
    ("讲个有趣的故事", "娱乐"),
    ("玩个游戏", "娱乐"),
    ("看个视频", "娱乐"),
    ("有什么好玩的", "娱乐"),
    ("唱首歌", "娱乐"),
    ("跳个舞", "娱乐"),
    ("搞笑视频", "娱乐"),
]

def train_enhanced_model():
    print("=== 增强版意图分类模型训练 ===")
    
    # 准备数据
    texts = [item[0] for item in enhanced_training_data]
    labels = [item[1] for item in enhanced_training_data]
    
    print(f"训练样本数量: {len(texts)}")
    print(f"类别分布:")
    from collections import Counter
    label_counts = Counter(labels)
    for label, count in label_counts.items():
        print(f"  {label}: {count}个样本")
    
    # 编码标签
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(labels)
    
    # 优化特征提取参数
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=8000,  # 增加特征数
            ngram_range=(1, 3),  # 使用1-3 gram
            analyzer='char_wb',
            min_df=1,  # 最小文档频率
            max_df=0.9  # 最大文档频率
        )),
        ('clf', LogisticRegression(
            max_iter=2000,  # 增加迭代次数
            C=2.0,  # 增加正则化强度
            random_state=42,
            solver='lbfgs'  # 使用不同的求解器
        ))
    ])
    
    # 训练模型
    print("开始训练增强版模型...")
    pipeline.fit(texts, y_encoded)
    
    # 保存模型
    model_path = os.path.join(os.path.dirname(__file__), "intent_classification_model_enhanced.pkl")
    
    model_artifacts = {
        'pipeline': pipeline,
        'label_encoder': label_encoder,
        'classes': label_encoder.classes_.tolist()
    }
    
    joblib.dump(model_artifacts, model_path)
    
    print(f"增强版模型训练完成！")
    print(f"模型保存路径: {model_path}")
    
    # 测试几个样本
    test_samples = [
        "2+3等于多少？",
        "帮我画一只猫",
        "今天天气怎么样？"
    ]
    
    print("\n快速测试:")
    for text in test_samples:
        pred = pipeline.predict([text])[0]
        proba = pipeline.predict_proba([text])[0]
        confidence = max(proba)
        intent = label_encoder.inverse_transform([pred])[0]
        print(f"输入: {text}")
        print(f"预测: {intent} (置信度: {confidence:.2%})\n")
    
    return pipeline, label_encoder

if __name__ == "__main__":
    train_enhanced_model()