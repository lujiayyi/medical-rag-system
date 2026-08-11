import numpy as np
from typing import List, Dict, Tuple
from sklearn.preprocessing import MinMaxScaler
from .vector_retriever import VectorRetriever
from .bm25_retriever import BM25Retriever
from config.settings import SearchConfig
from utils.logging_config import get_logger

logger = get_logger(__name__)

class HybridRetriever:
    """优化的混合检索器"""
    
    def __init__(self, 
                 vector_retriever: VectorRetriever,
                 bm25_retriever: BM25Retriever,
                 config: SearchConfig):
        
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.config = config
        self.scaler = MinMaxScaler()
        
        self.doc_id_to_index = self._build_doc_mapping()
    
    def _build_doc_mapping(self) -> Dict[str, int]:
        """构建文档ID到索引的映射"""
        mapping = {}
        for i, doc in enumerate(self.bm25_retriever.documents):
            doc_id = doc.get('id', str(i))
            mapping[doc_id] = i
        
        logger.info(f"✅ 文档映射构建完成，共 {len(mapping)} 个文档")
        return mapping
    
    def normalize_scores(self, scores: List[float]) -> np.ndarray:
        """改进的分数归一化"""
        if not scores or len(scores) <= 1:
            return np.array(scores)
        
        scores_array = np.array(scores)
        
        if np.std(scores_array) == 0:
            return np.ones_like(scores_array) * 0.5
        
        min_score = np.min(scores_array)
        max_score = np.max(scores_array)
        
        if max_score == min_score:
            return np.ones_like(scores_array) * 0.5
        
        normalized = (scores_array - min_score) / (max_score - min_score)
        return normalized
    
    def search(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """混合检索"""
        if top_k is None:
            top_k = self.config.top_k
        
        try:
            logger.info(f"🔍 开始混合检索: {query}")
            
            search_multiplier = max(2, top_k // 5)
            search_k = top_k * search_multiplier
            
            vector_results = self.vector_retriever.search(query, search_k)
            bm25_results = self.bm25_retriever.search(query, search_k)
            
            if not vector_results and not bm25_results:
                logger.warning("⚠️ 向量检索和BM25检索都未返回结果")
                return []
            
            combined_results = self._combine_results(vector_results, bm25_results)
            combined_results.sort(key=lambda x: x[1], reverse=True)
            
            final_results = combined_results[:top_k]
            
            logger.info(f"✅ 混合检索完成，返回 {len(final_results)} 个结果")
            return final_results
            
        except Exception as e:
            logger.error(f"❌ 混合检索失败: {e}")
            return []
    
    def _combine_results(self, 
                        vector_results: List[Tuple[Dict, float]], 
                        bm25_results: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """优化的结果合并"""
        
        doc_scores = {}
        
        if vector_results:
            vector_scores = [score for _, score in vector_results]
            normalized_vector_scores = self.normalize_scores(vector_scores)
            
            for i, (doc, _) in enumerate(vector_results):
                doc_id = doc.get('id', '')
                if doc_id and i < len(normalized_vector_scores):
                    doc_scores[doc_id] = {
                        'doc': doc,
                        'vector_score': float(normalized_vector_scores[i]),
                        'bm25_score': 0.0
                    }
        
        if bm25_results:
            bm25_scores = [score for _, score in bm25_results]
            normalized_bm25_scores = self.normalize_scores(bm25_scores)
            
            for i, (doc, _) in enumerate(bm25_results):
                doc_id = doc.get('id', '')
                if doc_id and i < len(normalized_bm25_scores):
                    if doc_id in doc_scores:
                        doc_scores[doc_id]['bm25_score'] = float(normalized_bm25_scores[i])
                    else:
                        doc_scores[doc_id] = {
                            'doc': doc,
                            'vector_score': 0.0,
                            'bm25_score': float(normalized_bm25_scores[i])
                        }
        
        combined_results = []
        for doc_id, scores in doc_scores.items():
            hybrid_score = (
                self.config.vector_weight * scores['vector_score'] +
                self.config.bm25_weight * scores['bm25_score']
            )
            
            medical_bonus = scores['doc'].get('medical_relevance_score', 0) * 0.1
            final_score = hybrid_score + medical_bonus
            
            combined_results.append((scores['doc'], final_score))
        
        return combined_results
    
    def explain_search(self, query: str, top_k: int = 5) -> Dict:
        """解释检索过程"""
        try:
            vector_results = self.vector_retriever.search(query, top_k)
            bm25_results = self.bm25_retriever.search(query, top_k)
            combined_results = self._combine_results(vector_results, bm25_results)
            
            explanation = {
                "query": query,
                "vector_results_count": len(vector_results),
                "bm25_results_count": len(bm25_results),
                "combined_results_count": len(combined_results),
                "config": {
                    "vector_weight": self.config.vector_weight,
                    "bm25_weight": self.config.bm25_weight
                },
                "top_results": combined_results[:3] if combined_results else []
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"❌ 检索解释失败: {e}")
            return {"error": str(e)}
    
    def update_config(self, new_config: SearchConfig):
        """更新检索配置"""
        self.config = new_config
        logger.info(f"✅ 检索配置已更新: vector_weight={new_config.vector_weight}, bm25_weight={new_config.bm25_weight}")