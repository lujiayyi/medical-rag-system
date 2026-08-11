import torch
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient
from utils.logging_config import get_logger
from utils.device_utils import get_optimal_device

logger = get_logger(__name__)

class VectorRetriever:
    """优化的向量检索器"""
    
    def __init__(self, 
                 milvus_uri: str,
                 collection_name: str,
                 embedding_model_name: str,
                 device: Optional[str] = None,
                 batch_size: int = 32):
        
        self.milvus_uri = milvus_uri
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        self.device = device or get_optimal_device()
        self.batch_size = batch_size
        
        self.client = None
        self.embedding_model = None
        
        self._initialize()
    
    def _initialize(self):
        """初始化向量检索器"""
        try:
            self.client = MilvusClient(uri=self.milvus_uri)
            logger.info(f"✅ 连接Milvus成功: {self.milvus_uri}")
            
            self.embedding_model = SentenceTransformer(
                self.embedding_model_name,
                device=self.device,
                trust_remote_code=True
            )
            logger.info(f"✅ 加载embedding模型成功: {self.embedding_model_name}")
            
        except Exception as e:
            logger.error(f"❌ 向量检索器初始化失败: {e}")
            raise
    
    def encode_query(self, query: str) -> torch.Tensor:
        """编码查询"""
        try:
            embedding = self.embedding_model.encode([query], convert_to_tensor=True)
            return embedding.cpu()
        except Exception as e:
            logger.error(f"❌ 查询编码失败: {e}")
            raise
    
    def search(self, query: str, top_k: int = 10, search_params: Dict = None) -> List[Tuple[Dict, float]]:
        """向量检索"""
        try:
            query_embedding = self.encode_query(query)
            
            if search_params is None:
                search_params = {
                    "metric_type": "COSINE",
                    "params": {"nprobe": 16}
                }
            
            results = self.client.search(
                collection_name=self.collection_name,
                data=query_embedding.tolist(),
                limit=top_k,
                search_params=search_params,
                output_fields=["id", "title", "content", "abstract", "medical_score"]
            )
            
            retrieved_docs = []
            for hits in results:
                for hit in hits:
                    doc = {
                        "id": hit.get("id"),
                        "title": hit.get("title"),
                        "content": hit.get("content"),
                        "abstract": hit.get("abstract"),
                        "medical_relevance_score": hit.get("medical_score", 0)
                    }
                    score = 1.0 - hit.get("distance", 1.0)
                    retrieved_docs.append((doc, score))
            
            logger.info(f"✅ 向量检索完成，返回 {len(retrieved_docs)} 个结果")
            return retrieved_docs
            
        except Exception as e:
            logger.error(f"❌ 向量检索失败: {e}")
            return []
    
    def batch_encode(self, texts: List[str]) -> torch.Tensor:
        """批量编码"""
        try:
            embeddings = self.embedding_model.encode(
                texts, 
                batch_size=self.batch_size,
                convert_to_tensor=True,
                show_progress_bar=True
            )
            return embeddings.cpu()
        except Exception as e:
            logger.error(f"❌ 批量编码失败: {e}")
            raise
    
    def get_collection_info(self) -> Dict:
        """获取集合信息"""
        try:
            stats = self.client.get_collection_stats(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "row_count": stats.get("row_count", 0),
                "index_info": "已建立索引"
            }
        except Exception as e:
            logger.error(f"❌ 获取集合信息失败: {e}")
            return {}
    
    def close(self):
        """关闭连接"""
        if self.client:
            self.client.close()
            logger.info("🔒 Milvus连接已关闭")