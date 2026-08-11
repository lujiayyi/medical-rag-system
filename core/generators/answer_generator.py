import torch
from typing import List, Dict, Optional, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from utils.logging_config import get_logger
from utils.device_utils import get_optimal_device

logger = get_logger(__name__)

class MedicalAnswerGenerator:
    """医学答案生成器"""
    
    def __init__(self, 
                 model_name: str = "/root/autodl-tmp/models/Qwen3-14B",
                 device: Optional[str] = None,
                 max_new_tokens: int = 512):
        
        self.model_name = model_name
        self.device = device or get_optimal_device()
        self.max_new_tokens = max_new_tokens
        
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self._is_available = False
        
        self._load_model()
    
    def _load_model(self):
        """加载生成模型"""
        try:
            logger.info(f"🔄 加载答案生成模型: {self.model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                cache_dir="./model_cache"
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                cache_dir="./model_cache"
            )
            
            if self.device != "cuda":
                self.model = self.model.to(self.device)
            
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            self._is_available = True
            logger.info("✅ 答案生成模型加载完成")
            
        except Exception as e:
            logger.warning(f"⚠️ 答案生成模型加载失败: {e}")
            logger.info("💡 将使用简单的摘要生成作为备选方案")
            self._is_available = False
    
    def generate_answer(self, 
                       query: str, 
                       retrieved_docs: List[Dict],
                       context_limit: int = 2000) -> Dict:
        """生成答案"""
        
        if not self._is_available:
            return self._fallback_answer(query, retrieved_docs)
        
        try:
            # 构建上下文
            context = self._build_context(retrieved_docs, context_limit)
            
            # 构建提示词
            prompt = self._build_prompt(query, context)
            
            # 生成答案
            response = self.pipeline(
                prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
            generated_text = response[0]["generated_text"]
            answer = self._extract_answer(generated_text, prompt)
            
            return {
                "answer": answer,
                "confidence": self._calculate_confidence(answer, context),
                "sources_used": len(retrieved_docs),
                "generation_method": "llm"
            }
            
        except Exception as e:
            logger.error(f"❌ 答案生成失败: {e}")
            return self._fallback_answer(query, retrieved_docs)
    
    def _build_context(self, docs: List[Dict], limit: int) -> str:
        """构建上下文"""
        context_parts = []
        current_length = 0
        
        for i, doc in enumerate(docs):
            doc_text = f"文档{i+1}: {doc.get('title', '')}\n"
            if doc.get('abstract'):
                doc_text += f"摘要: {doc['abstract']}\n"
            if doc.get('content'):
                doc_text += f"内容: {doc['content'][:300]}...\n"
            doc_text += "\n"
            
            if current_length + len(doc_text) > limit:
                break
                
            context_parts.append(doc_text)
            current_length += len(doc_text)
        
        return "".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """构建提示词"""
        prompt = f"""你是一个专业的医学问答助手。请基于以下医学文献信息，为用户的问题提供准确、专业的回答。

用户问题: {query}

参考文献:
{context}

请要求:
1. 回答要基于提供的文献内容
2. 使用专业但易懂的语言
3. 如果文献信息不充分，请说明
4. 提供具体的建议时要谨慎，建议咨询专业医生

回答:"""
        
        return prompt
    
    def _extract_answer(self, generated_text: str, prompt: str) -> str:
        """提取生成的答案"""
        try:
            # 移除提示词部分
            if prompt in generated_text:
                answer = generated_text.split(prompt)[-1]
            else:
                answer = generated_text
            
            # 清理答案
            answer = answer.strip()
            
            # 移除可能的结束标记
            if answer.endswith(self.tokenizer.eos_token if self.tokenizer else ""):
                answer = answer[:-len(self.tokenizer.eos_token)]
            
            return answer
            
        except Exception as e:
            logger.error(f"答案提取失败: {e}")
            return "抱歉，答案生成过程中出现错误。"
    
    def _calculate_confidence(self, answer: str, context: str) -> float:
        """计算答案置信度"""
        try:
            # 简单的置信度计算
            if "不确定" in answer or "无法确定" in answer or "建议咨询" in answer:
                return 0.6
            elif len(answer) < 50:
                return 0.7
            elif len(context) > 1000 and len(answer) > 100:
                return 0.9
            else:
                return 0.8
        except:
            return 0.5
    
    def _fallback_answer(self, query: str, docs: List[Dict]) -> Dict:
        """备选答案生成"""
        if not docs:
            return {
                "answer": "抱歉，没有找到相关的医学文献来回答您的问题。",
                "confidence": 0.1,
                "sources_used": 0,
                "generation_method": "fallback"
            }
        
        # 基于检索文档生成简单摘要
        abstracts = []
        for doc in docs[:3]:  # 取前3个最相关的文档
            if doc.get('abstract'):
                abstracts.append(doc['abstract'])
            elif doc.get('content'):
                abstracts.append(doc['content'][:200] + "...")
        
        if abstracts:
            answer = f"基于相关医学文献，关于您的问题：\n\n" + "\n\n".join(abstracts)
            answer += f"\n\n以上信息来自{len(docs)}篇相关文献。建议咨询专业医生获取个性化建议。"
        else:
            answer = f"找到了{len(docs)}篇相关文献，但摘要信息有限。建议查看具体文档内容或咨询专业医生。"
        
        return {
            "answer": answer,
            "confidence": 0.6,
            "sources_used": len(docs),
            "generation_method": "fallback"
        }
    
    def is_available(self) -> bool:
        """检查生成器是否可用"""
        return self._is_available
    
    def update_config(self, **kwargs):
        """更新配置"""
        if 'max_new_tokens' in kwargs:
            self.max_new_tokens = kwargs['max_new_tokens']
            logger.info(f"🔧 更新最大生成长度: {self.max_new_tokens}")