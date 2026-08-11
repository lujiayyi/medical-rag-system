from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from core.text_processor import TextProcessor
from utils.logging_config import get_logger

logger = get_logger(__name__)

class BM25Retriever:
    """优化的BM25检索器"""
    
    def __init__(self, documents: List[Dict], text_processor: TextProcessor = None):
        self.documents = documents
        self.text_processor = text_processor or TextProcessor()
        self.bm25 = None
        self.doc_tokens = []
        
        self._build_index()
    
    def _build_index(self):
        """构建BM25索引"""
        logger.info("🔍 构建BM25索引...")
        
        corpus = []
        for doc in tqdm(self.documents, desc="BM25分词处理"):
            doc_text = self._combine_doc_text(doc)
            tokens = self.text_processor.tokenize_chinese(doc_text)
            self.doc_tokens.append(tokens)
            corpus.append(tokens)
        
        self.bm25 = BM25Okapi(corpus)
        logger.info(f"✅ BM25索引构建完成，文档数: {len(corpus)}")
    
    def _combine_doc_text(self, doc: Dict) -> str:
        """组合文档文本"""
        title = doc.get('title', '')
        abstract = doc.get('abstract', '')
        content = doc.get('content', '')
        
        return f"{title} {abstract} {content}"
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Dict, float]]:
        """BM25检索"""
        try:
            query_tokens = self.text_processor.tokenize_chinese(query)
            if not query_tokens:
                logger.warning("查询分词结果为空")
                return []
            
            scores = self.bm25.get_scores(query_tokens)
            
            scored_docs = [
                (doc, score) for doc, score in zip(self.documents, scores)
            ]
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            logger.info(f"✅ BM25检索完成，返回 {min(top_k, len(scored_docs))} 个结果")
            return scored_docs[:top_k]
            
        except Exception as e:
            logger.error(f"❌ BM25检索失败: {e}")
            return []
    
    def get_doc_score(self, query: str, doc_index: int) -> float:
        """获取单个文档的BM25分数"""
        try:
            query_tokens = self.text_processor.tokenize_chinese(query)
            if not query_tokens or doc_index >= len(self.doc_tokens):
                return 0.0
            
            return self.bm25.get_score(query_tokens, doc_index)
        except Exception as e:
            logger.error(f"❌ 获取文档分数失败: {e}")
            return 0.0
    
    def explain_score(self, query: str, doc_index: int) -> Dict:
        """解释BM25分数计算"""
        query_tokens = self.text_processor.tokenize_chinese(query)
        doc_tokens = self.doc_tokens[doc_index] if doc_index < len(self.doc_tokens) else []
        
        explanation = {
            "query_tokens": query_tokens,
            "doc_tokens": doc_tokens,
            "common_tokens": list(set(query_tokens) & set(doc_tokens)),
            "doc_length": len(doc_tokens),
            "avg_doc_length": sum(len(tokens) for tokens in self.doc_tokens) / len(self.doc_tokens)
        }
        
        return explanation
    
    def get_stats(self) -> Dict:
        """获取BM25统计信息"""
        doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        vocab_size = len(set(token for tokens in self.doc_tokens for token in tokens))
        
        return {
            "total_docs": len(self.documents),
            "avg_doc_length": sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0,
            "max_doc_length": max(doc_lengths) if doc_lengths else 0,
            "min_doc_length": min(doc_lengths) if doc_lengths else 0,
            "vocabulary_size": vocab_size
        }