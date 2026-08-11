import re
import jieba
from typing import List, Set
from utils.logging_config import get_logger

logger = get_logger(__name__)

class TextProcessor:
    """优化的文本处理工具"""
    
    def __init__(self):
        self.medical_keywords = self._load_medical_keywords()
        self.stopwords = self._load_stopwords()
        self._init_jieba()
    
    def _load_medical_keywords(self) -> Set[str]:
        """加载医学关键词"""
        keywords = {
            '白血病', '化疗', '骨髓', '移植', '治疗', '症状', '诊断', 
            '药物', '康复', '预后', '血液', '细胞', '免疫', '感染',
            '贫血', '血小板', '白细胞', '红细胞', '淋巴', '髓系',
            '急性', '慢性', '淋巴细胞', '髓细胞', '血癌', '恶性',
            '良性', '肿瘤', '癌症', '放疗', '靶向', '免疫治疗'
        }
        return keywords
    
    def _load_stopwords(self) -> Set[str]:
        """加载停用词"""
        stopwords = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人',
            '都', '一', '个', '上', '也', '很', '到', '说', '要', '去',
            '你', '会', '着', '没', '看', '好', '自己', '这', '那', '他',
            '她', '它', '们', '与', '或', '但', '而', '因为', '所以'
        }
        return stopwords
    
    def _init_jieba(self):
        """初始化jieba分词"""
        for keyword in self.medical_keywords:
            jieba.add_word(keyword)
        logger.info("✅ jieba分词器初始化完成")
    
    def clean_text(self, text: str) -> str:
        """文本清理和规范化"""
        if not text:
            return ""
        
        text = str(text)
        text = re.sub(r'[^\w\s\u4e00-\u9fff，。；：！？、（）【】""''《》]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def tokenize_chinese(self, text: str, filter_stopwords: bool = True) -> List[str]:
        """中文分词"""
        text = self.clean_text(text)
        if not text:
            return []
        
        words = jieba.lcut(text)
        
        if filter_stopwords:
            words = [
                word.lower() for word in words 
                if len(word) > 1 and word not in self.stopwords
            ]
        
        return words
    
    def extract_medical_terms(self, text: str) -> List[str]:
        """提取医学术语"""
        words = self.tokenize_chinese(text)
        medical_terms = [
            word for word in words 
            if any(keyword in word for keyword in self.medical_keywords)
        ]
        return list(set(medical_terms))
    
    def calculate_medical_relevance(self, text: str) -> float:
        """计算医学相关性得分（优化版）"""
        words = self.tokenize_chinese(text)
        if not words:
            return 0.0
        
        medical_word_count = sum(
            1 for word in words 
            if any(keyword in word for keyword in self.medical_keywords)
        )
        
        base_score = medical_word_count / len(words)
        
        medical_terms = self.extract_medical_terms(text)
        term_bonus = min(len(medical_terms) * 0.1, 0.3)
        
        return min(base_score + term_bonus, 1.0)
    
    def enhance_text_for_search(self, text: str) -> str:
        """为搜索优化文本"""
        medical_terms = self.extract_medical_terms(text)
        
        if medical_terms:
            enhanced_text = f"{text} {' '.join(medical_terms)}"
        else:
            enhanced_text = text
        
        return self.clean_text(enhanced_text)
    
    def calculate_text_similarity(self, text1: str, text2: str) -> float:
        """计算文本相似度（基于词汇重叠）"""
        words1 = set(self.tokenize_chinese(text1))
        words2 = set(self.tokenize_chinese(text2))
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0