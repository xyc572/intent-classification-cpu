import numpy as np
import joblib
import os
from typing import List, Tuple

class IntentClassifier:
    def __init__(self, model_path: str):
        """
        初始化意图分类器
        
        Args:
            model_path: 模型文件路径
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型文件: {model_path}")
        
        # 加载模型
        model_artifacts = joblib.load(model_path)
        self.pipeline = model_artifacts['pipeline']
        self.label_encoder = model_artifacts['label_encoder']
        self.classes = model_artifacts['classes']
        
        print(f"模型加载成功！")
        print(f"支持的意图类别: {', '.join(self.classes)}")
    
    def softmax(self, scores: np.ndarray) -> np.ndarray:
        """
        Softmax函数，将得分转换为概率
        """
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / np.sum(exp_scores)
    
    def predict_with_probability(self, text: str) -> dict:
        """
        预测文本的意图并返回概率
        
        Args:
            text: 输入文本
            
        Returns:
            包含预测结果的字典
        """
        # 获取预测概率
        proba = self.pipeline.predict_proba([text])[0]
        
        # 获取预测类别
        pred_class_idx = np.argmax(proba)
        predicted_intent = self.classes[pred_class_idx]
        confidence = proba[pred_class_idx]
        
        # 获取所有类别的概率
        all_probabilities = [
            {'intent': self.classes[i], 'probability': proba[i]}
            for i in range(len(self.classes))
        ]
        all_probabilities.sort(key=lambda x: x['probability'], reverse=True)
        
        return {
            'predicted_intent': predicted_intent,
            'confidence': float(confidence),
            'all_probabilities': all_probabilities,
            'is_reliable': confidence >= 0.6
        }
    
    def predict_batch(self, texts: List[str]) -> List[dict]:
        """
        批量预测
        """
        return [self.predict_with_probability(text) for text in texts]

def run_tests(classifier: IntentClassifier):
    """批量测试"""
    print("\n【批量测试】")
    print("-" * 60)
    
    test_inputs = [
        "2+3等于多少？",
        "帮我画一只小狗",
        "写一篇关于机器学习的文章",
        "北京明天会下雨吗？",
        "有什么好看的电影推荐吗？",
        "怎么做披萨？",
        "查询一下上海到北京的机票",
        "讲个有趣的笑话",
        "播放周杰伦的歌",
        "请给我写一篇关于人工智能的文章",
        "15*8等于多少？",
        "画一座山",
        "今天天气如何？"
    ]
    
    for text in test_inputs:
        result = classifier.predict_with_probability(text)
        print(f"\n输入: {text}")
        print(f"预测: {result['predicted_intent']} (置信度: {result['confidence']:.2%})")
        
        # 显示前3个最可能的意图
        top3 = result['all_probabilities'][:3]
        top3_str = " | ".join([f"{p['intent']}({p['probability']:.2%})" for p in top3])
        print(f"Top 3: {top3_str}")
        
        # 置信度指示器
        if result['confidence'] >= 0.7:
            indicator = "[高] 高置信度"
        elif result['confidence'] >= 0.4:
            indicator = "[中] 中等置信度"
        else:
            indicator = "[低] 低置信度"
        print(f"可靠性: {indicator}")

def run_interactive_mode(classifier: IntentClassifier):
    """交互式预测模式"""
    print("\n【交互式预测模式】")
    print("-" * 60)
    print("请输入文本进行意图预测（输入 'exit' 退出）：")
    
    while True:
        user_input = input("\n请输入: ").strip()
        
        if not user_input or user_input.lower() == 'exit':
            break
        
        result = classifier.predict_with_probability(user_input)
        
        print(f"\n预测结果: {result['predicted_intent']}")
        print(f"置信度: {result['confidence']:.2%}")
        
        if not result['is_reliable']:
            print("提示：预测置信度较低，可能需要更明确的输入")
        
        print("\n完整概率分布:")
        for prob in result['all_probabilities']:
            marker = "->" if prob['intent'] == result['predicted_intent'] else "  "
            bar_length = int(prob['probability'] * 40)
            bar = "#" * bar_length
            space = "-" * (40 - bar_length)
            print(f"  {marker} {prob['intent']:<8}: {prob['probability']:6.2%} {bar}{space}")

def run_confidence_analysis(classifier: IntentClassifier):
    """置信度分析"""
    print("\n【置信度分析】")
    print("-" * 60)
    
    ambiguous_inputs = [
        ("帮我做点什么", "模糊意图"),
        ("你好", "问候语"),
        ("告诉我", "不完整指令"),
        ("电脑", "单一关键词"),
        ("1+1", "简单计算")
    ]
    
    print("测试模糊输入的置信度表现：\n")
    for text, description in ambiguous_inputs:
        result = classifier.predict_with_probability(text)
        print(f"输入: \"{text}\" ({description})")
        print(f"  预测: {result['predicted_intent']} (置信度: {result['confidence']:.2%})")
        
        if result['confidence'] < 0.5:
            print(f"  警告：低置信度 - 模型不确定")
            top2 = result['all_probabilities'][:2]
            if len(top2) == 2:
                diff = top2[0]['probability'] - top2[1]['probability']
                print(f"  可能混淆: {top2[0]['intent']} vs {top2[1]['intent']} (差异: {diff:.2%})")
        else:
            print(f"  正常：高置信度 - 模型确定")
        print()

def main():
    print("=== 意图分类模型测试程序 (Python) ===")
    
    try:
        # 模型文件路径
        # model_path = os.path.join(os.path.dirname(__file__), "intent_classification_model.pkl")
        model_path = os.path.join(os.path.dirname(__file__),"intent_classification_model_enhanced.pkl")  # 使用增强版模型
        
        # 创建分类器
        classifier = IntentClassifier(model_path)
        print("=" * 60)
        
        # 运行测试
        run_tests(classifier)
        
        # 置信度分析
        run_confidence_analysis(classifier)
        
        # 交互式模式
        run_interactive_mode(classifier)
        
    except FileNotFoundError as e:
        print(f"错误：{e}")
        print("请确保先运行 train_model.py 生成模型文件")
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n程序结束，按回车键退出...")
    input()

if __name__ == "__main__":
    main()