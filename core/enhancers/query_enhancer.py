import re
import torch
from typing import Optional, List, Dict, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from core.text_processor import TextProcessor
from utils.logging_config import get_logger
from utils.device_utils import get_optimal_device

logger = get_logger(__name__)

class AdvancedQueryEnhancer:
    """高级查询增强器 - 支持意图识别和多维度优化"""
    
    def __init__(self, 
                 model_name: str = "Qwen/Qwen2.5-7B-Instruct",
                 device: Optional[str] = None):
        
        self.model_name = model_name
        self.device = device or get_optimal_device()
        
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.text_processor = TextProcessor()
        
        # 查询意图类型
        self.intent_types = {
            "symptom": ["症状", "表现", "感觉", "不舒服", "疼痛", "发热", "咳嗽"],
            "diagnosis": ["诊断", "检查", "确诊", "是什么病", "什么原因"],
            "treatment": ["治疗", "药物", "手术", "疗法", "怎么办", "如何治"],
            "prevention": ["预防", "如何避免", "注意事项", "预后", "康复"],
            "general": ["介绍", "了解", "什么是", "基本信息"]
        }
        
        # 医学同义词映射
        self.synonym_map = {
            "高血压": ["血压高", "血压升高", "高血压病"],
            "糖尿病": ["血糖高", "糖尿", "DM"],
            "白血病": ["血癌", "血液癌", "造血系统恶性肿瘤"],
            "心脏病": ["心病", "心脏疾病", "冠心病"],
            "感冒": ["上呼吸道感染", "风寒", "流感"]
        }
        
        self._load_model()
    
    def _load_model(self):
        """加载查询增强模型"""
        try:
            logger.info(f"🧠 加载查询增强模型: {self.model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device != 'cpu' else torch.float32,
                device_map='auto' if self.device == 'cuda' else None
            )
            
            if self.device != 'cuda':
                self.model.to(self.device)
            
            if not hasattr(self.tokenizer, 'pad_token') or self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_new_tokens=30,
                temperature=0.3,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
            )
            
            logger.info(f"✅ 查询增强模型加载成功，设备: {self.device}")
            
        except Exception as e:
            logger.error(f"❌ 查询增强模型加载失败: {e}")
            self.pipeline = None
    
    def enhance_query(self, query: str, force_enhance: bool = False) -> str:
        """增强查询 - 新版本支持多种增强策略"""
        enhanced_result = self.comprehensive_enhance(query, force_enhance)
        return enhanced_result["enhanced_query"]
    
    def comprehensive_enhance(self, query: str, force_enhance: bool = False) -> Dict:
        """综合查询增强 - 返回详细增强信息"""
        original_query = query.strip()
        
        # 1. 意图识别
        intent = self._identify_intent(original_query)
        
        # 2. 基础文本处理
        processed_query = self._basic_text_processing(original_query)
        
        # 3. 同义词替换
        synonym_enhanced = self._apply_synonyms(processed_query)
        
        # 4. 医学术语标准化
        standardized = self._standardize_medical_terms(synonym_enhanced)
        
        # 5. LLM增强（如果可用）
        llm_enhanced = standardized
        if self.pipeline and (force_enhance or not self._should_skip_enhancement(original_query)):
            try:
                llm_enhanced = self._generate_enhanced_query(standardized, intent)
                if not self._is_valid_enhancement(original_query, llm_enhanced):
                    llm_enhanced = standardized
            except Exception as e:
                logger.warning(f"⚠️ LLM查询增强失败: {e}")
        
        # 6. 构建最终结果
        final_enhanced = llm_enhanced or standardized or processed_query or original_query
        
        enhancement_info = {
            "enhanced_query": final_enhanced,
            "original_query": original_query,
            "intent": intent,
            "processing_steps": {
                "basic_processing": processed_query != original_query,
                "synonym_applied": synonym_enhanced != processed_query,
                "standardized": standardized != synonym_enhanced,
                "llm_enhanced": llm_enhanced != standardized
            },
            "medical_relevance": self.text_processor.calculate_medical_relevance(final_enhanced)
        }
        
        if final_enhanced != original_query:
            logger.info(f"📝 查询增强 ({intent}): {original_query} -> {final_enhanced}")
        
        return enhancement_info
    
    def _identify_intent(self, query: str) -> str:
        """识别查询意图"""
        query_lower = query.lower()
        intent_scores = {}
        
        for intent, keywords in self.intent_types.items():
            score = sum(1 for keyword in keywords if keyword in query_lower)
            if score > 0:
                intent_scores[intent] = score
        
        if intent_scores:
            return max(intent_scores, key=intent_scores.get)
        return "general"
    
    def _basic_text_processing(self, query: str) -> str:
        """基础文本处理"""
        # 去除多余空格和标点
        processed = re.sub(r'\s+', ' ', query)
        processed = re.sub(r'[？?！!。.，,；;：:]', ' ', processed)
        processed = processed.strip()
        
        # 数字规范化
        processed = re.sub(r'(\d+)岁', r'\1岁', processed)
        processed = re.sub(r'(\d+)年', r'\1年', processed)
        
        return processed
    
    def _apply_synonyms(self, query: str) -> str:
        """应用同义词替换"""
        enhanced = query
        
        for standard_term, synonyms in self.synonym_map.items():
            for synonym in synonyms:
                if synonym in enhanced:
                    enhanced = enhanced.replace(synonym, standard_term)
                    break
        
        return enhanced
    
    def _standardize_medical_terms(self, query: str) -> str:
        """医学术语标准化"""
        # 常见医学术语标准化
        standardizations = {
            "血压高": "高血压",
            "血糖高": "糖尿病",
            "心脏疼": "心绞痛",
            "头疼": "头痛",
            "肚子疼": "腹痛",
            "发烧": "发热"
        }
        
        standardized = query
        for informal, formal in standardizations.items():
            standardized = standardized.replace(informal, formal)
        
        return standardized
    
    def _should_skip_enhancement(self, query: str) -> bool:
        """判断是否应该跳过LLM增强"""
        medical_relevance = self.text_processor.calculate_medical_relevance(query)
        medical_terms = self.text_processor.extract_medical_terms(query)
        
        return (
            medical_relevance > 0.4 and 
            len(query) >= 6 and 
            len(medical_terms) >= 2
        )
    
    def _generate_enhanced_query(self, query: str, intent: str) -> str:
        """基于意图生成增强查询"""
        if not self.pipeline:
            return query
        
        # 根据意图选择提示模板
        intent_prompts = {
            "symptom": f"将以下症状描述转换为标准医学术语：\n症状：{query}\n标准术语：",
            "diagnosis": f"将以下诊断查询优化为专业表述：\n查询：{query}\n专业表述：",
            "treatment": f"将以下治疗询问转换为医学搜索词：\n询问：{query}\n搜索词：",
            "prevention": f"将以下预防查询标准化：\n查询：{query}\n标准查询：",
            "general": f"优化以下医学查询：\n原查询：{query}\n优化后："
        }
        
        prompt = intent_prompts.get(intent, intent_prompts["general"])
        
        try:
            result = self.pipeline(prompt, max_new_tokens=30, temperature=0.3)[0]['generated_text']
            enhanced = self._extract_enhanced_query(result, prompt)
            return enhanced or query
                
        except Exception as e:
            logger.debug(f"LLM增强失败: {e}")
            return query
    
    def _extract_enhanced_query(self, generated_text: str, prompt: str) -> str:
        """从生成文本中提取增强查询"""
        try:
            if "专业医学查询：" in generated_text:
                enhanced = generated_text.split("专业医学查询：")[-1]
            elif "优化后：" in generated_text:
                enhanced = generated_text.split("优化后：")[-1]
            elif "医学术语：" in generated_text:
                enhanced = generated_text.split("医学术语：")[-1]
            else:
                enhanced = generated_text.replace(prompt, "")
            
            enhanced = re.sub(r'[^\w\s\u4e00-\u9fff]', '', enhanced)
            enhanced = enhanced.strip()
            
            return enhanced
            
        except Exception as e:
            logger.debug(f"提取增强查询失败: {e}")
            return ""
    
    def _is_valid_enhancement(self, original: str, enhanced: str) -> bool:
        """验证增强结果的有效性"""
        if not enhanced or len(enhanced) < 3:
            return False
        
        if enhanced == original:
            return False
        
        # 长度检查
        if len(enhanced) > len(original) * 2.5 or len(enhanced) < len(original) * 0.5:
            return False
        
        # 医学相关性检查
        enhanced_relevance = self.text_processor.calculate_medical_relevance(enhanced)
        original_relevance = self.text_processor.calculate_medical_relevance(original)
        
        # 内容质量检查
        if any(word in enhanced.lower() for word in ["抱歉", "无法", "不能", "error", "sorry"]):
            return False
        
        return enhanced_relevance >= original_relevance * 0.8
    
    def batch_enhance(self, queries: List[str]) -> List[Dict]:
        """批量增强查询 - 返回详细信息"""
        results = []
        for query in queries:
            result = self.comprehensive_enhance(query)
            results.append(result)
        
        return results
    
    def analyze_query(self, query: str) -> Dict:
        """分析查询特征"""
        medical_terms = self.text_processor.extract_medical_terms(query)
        medical_relevance = self.text_processor.calculate_medical_relevance(query)
        intent = self._identify_intent(query)
        
        return {
            "original_query": query,
            "medical_terms": medical_terms,
            "medical_relevance": medical_relevance,
            "intent": intent,
            "query_length": len(query),
            "word_count": len(query.split()),
            "complexity": "high" if medical_relevance > 0.5 else "medium" if medical_relevance > 0.2 else "low"
        }
    
    def is_available(self) -> bool:
        """检查查询增强器是否可用"""
        return self.pipeline is not None
    
    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "available": self.is_available(),
            "intent_types": list(self.intent_types.keys()),
            "synonym_map_size": len(self.synonym_map)
        }

# 向后兼容
QueryEnhancer = AdvancedQueryEnhancer