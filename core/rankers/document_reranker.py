import torch
from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils.logging_config import get_logger
from utils.device_utils import get_optimal_device

logger = get_logger(__name__)

class DocumentReranker:
    """优化的文档重排序器"""
    
    def __init__(self, 
                 model_name: str = "/root/autodl-tmp/models/bge-reranker-v2-m3",
                 device: Optional[str] = None,
                 batch_size: int = 8):
        
        self.model_name = model_name
        self.device = device or get_optimal_device()
        self.batch_size = batch_size
        
        self.model = None
        self.tokenizer = None
        
        self._load_model()
    
    def _load_model(self):
        """加载重排序模型"""
        try:
            logger.info(f"🧠 加载重排序模型: {self.model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device != 'cpu' else torch.float32
            ).to(self.device)
            
            self.model.eval()
            
            logger.info(f"✅ 重排序模型加载成功，设备: {self.device}")
            
        except Exception as e:
            logger.error(f"❌ 重排序模型加载失败: {e}")
            self.model = None
            self.tokenizer = None
    
    def _prepare_text_pairs(self, query: str, documents: List[Tuple[Dict, float]]) -> List[Tuple[str, str]]:
        """准备文本对"""
        text_pairs = []
        
        for doc, _ in documents:
            title = doc.get('title', '')
            abstract = doc.get('abstract', '')
            content = doc.get('content', '')
            
            doc_text = f"{title}"
            if abstract:
                doc_text += f"\n{abstract}"
            
            if len(doc_text) < 200 and content:
                doc_text += f"\n{content[:300]}"
            
            text_pairs.append((query, doc_text.strip()))
        
        return text_pairs
    
    def rerank(self, query: str, documents: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """重排序文档"""
        if not self.model or not documents:
            logger.warning("重排序模型未加载或文档为空，返回原始结果")
            return documents
        
        try:
            logger.info(f"🔄 重排序 {len(documents)} 个文档...")
            
            text_pairs = self._prepare_text_pairs(query, documents)
            docs = [doc for doc, _ in documents]
            
            rerank_scores = self._batch_rerank(text_pairs)
            
            reranked_results = list(zip(docs, rerank_scores))
            reranked_results.sort(key=lambda x: x[1], reverse=True)
            
            logger.info(f"✅ 重排序完成")
            return reranked_results
            
        except Exception as e:
            logger.error(f"❌ 重排序失败: {e}")
            return documents
    
    def _batch_rerank(self, text_pairs: List[Tuple[str, str]]) -> List[float]:
        """批量重排序"""
        all_scores = []
        
        for i in range(0, len(text_pairs), self.batch_size):
            batch_pairs = text_pairs[i:i + self.batch_size]
            batch_scores = self._score_batch(batch_pairs)
            all_scores.extend(batch_scores)
        
        return all_scores
    
    def _score_batch(self, batch_pairs: List[Tuple[str, str]]) -> List[float]:
        """对一个批次进行评分"""
        try:
            features = self.tokenizer(
                batch_pairs,
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=512
            )
            
            features = {k: v.to(self.device) for k, v in features.items()}
            
            with torch.no_grad():
                outputs = self.model(**features)
                scores = outputs.logits.flatten().cpu().tolist()
            
            return scores
            
        except Exception as e:
            logger.error(f"❌ 批次评分失败: {e}")
            return [0.0] * len(batch_pairs)
    
    def score_single_pair(self, query: str, document: str) -> float:
        """单个文档对评分"""
        if not self.model:
            return 0.0
        
        try:
            features = self.tokenizer(
                [(query, document)],
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=512
            )
            
            features = {k: v.to(self.device) for k, v in features.items()}
            
            with torch.no_grad():
                outputs = self.model(**features)
                score = outputs.logits.item()
            
            return score
            
        except Exception as e:
            logger.error(f"❌ 单对评分失败: {e}")
            return 0.0
    
    def is_available(self) -> bool:
        """检查重排序器是否可用"""
        return self.model is not None and self.tokenizer is not None
    
    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "batch_size": self.batch_size,
            "available": self.is_available()
        }