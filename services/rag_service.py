import json
import time
from typing import List, Dict, Union, Optional
from pathlib import Path

from config.settings import SystemConfig, get_default_config, validate_paths
from core.text_processor import TextProcessor
from core.retrievers.vector_retriever import VectorRetriever
from core.retrievers.bm25_retriever import BM25Retriever
from core.retrievers.hybrid_retriever import HybridRetriever
from core.rankers.document_reranker import DocumentReranker
from core.enhancers.query_enhancer import AdvancedQueryEnhancer
from core.generators.answer_generator import MedicalAnswerGenerator
from core.feedback.feedback_manager import FeedbackManager
from utils.logging_config import get_logger, setup_logging
from utils.device_utils import get_device_info, optimize_torch_settings

logger = get_logger(__name__)

class MedicalRAGService:
    """医疗RAG系统主服务类"""
    
    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or get_default_config()
        
        self.text_processor = None
        self.vector_retriever = None
        self.bm25_retriever = None
        self.hybrid_retriever = None
        self.reranker = None
        self.query_enhancer = None
        self.answer_generator = None
        self.feedback_manager = None
        
        self.documents = []
        self.is_initialized = False
        self.current_session_id = None
        
        setup_logging(self.config.log_level)
        logger.info("🏥 医疗RAG服务初始化开始")
    
    def initialize(self) -> bool:
        """初始化所有组件"""
        try:
            logger.info("🚀 开始初始化RAG系统...")
            
            if not validate_paths(self.config):
                logger.error("❌ 路径验证失败")
                return False
            
            optimize_torch_settings()
            device_info = get_device_info()
            logger.info(f"🔧 设备信息: {device_info['device']}")
            
            self._load_documents()
            self._initialize_components()
            
            self.is_initialized = True
            logger.info("✅ RAG系统初始化完成")
            return True
            
        except Exception as e:
            logger.error(f"❌ 系统初始化失败: {e}")
            return False
    
    def _load_documents(self):
        """加载文档数据"""
        logger.info(f"📖 加载文档数据: {self.config.data_paths.data_file}")
        
        try:
            with open(self.config.data_paths.data_file, 'r', encoding='utf-8') as f:
                self.documents = json.load(f)
            
            logger.info(f"✅ 成功加载 {len(self.documents)} 个文档")
            
        except Exception as e:
            logger.error(f"❌ 文档加载失败: {e}")
            raise
    
    def _initialize_components(self):
        """初始化各个组件"""
        
        self.text_processor = TextProcessor()
        logger.info("✅ 文本处理器初始化完成")
        
        self.vector_retriever = VectorRetriever(
            milvus_uri=self.config.data_paths.milvus_uri,
            collection_name=self.config.data_paths.collection_name,
            embedding_model_name=self.config.model_paths.embedding_model,
            device=self.config.device
        )
        logger.info("✅ 向量检索器初始化完成")
        
        self.bm25_retriever = BM25Retriever(
            documents=self.documents,
            text_processor=self.text_processor
        )
        logger.info("✅ BM25检索器初始化完成")
        
        self.hybrid_retriever = HybridRetriever(
            vector_retriever=self.vector_retriever,
            bm25_retriever=self.bm25_retriever,
            config=self.config.search_config
        )
        logger.info("✅ 混合检索器初始化完成")
        
        self.reranker = DocumentReranker(
            model_name=self.config.model_paths.reranker_model,
            device=self.config.device
        )
        logger.info("✅ 文档重排序器初始化完成")
        
        self.query_enhancer = AdvancedQueryEnhancer(
            model_name=self.config.model_paths.query_enhancer_model,
            device=self.config.device
        )
        logger.info("✅ 高级查询增强器初始化完成")
        
        self.answer_generator = MedicalAnswerGenerator(
            device=self.config.device
        )
        logger.info("✅ 医学答案生成器初始化完成")
        
        self.feedback_manager = FeedbackManager()
        logger.info("✅ 用户反馈管理器初始化完成")
    
    def search(self, query: str, return_details: bool = False, generate_answer: bool = True) -> Union[List[Dict], Dict]:
        """执行搜索并可选生成答案"""
        if not self.is_initialized:
            raise RuntimeError("系统未初始化，请先调用 initialize() 方法")
        
        start_time = time.time()
        logger.info(f"🔍 开始搜索: {query}")
        
        try:
            # 1. 查询增强
            enhancement_result = self.query_enhancer.comprehensive_enhance(query)
            enhanced_query = enhancement_result["enhanced_query"]
            
            # 2. 混合检索
            hybrid_results = self.hybrid_retriever.search(
                enhanced_query, 
                top_k=self.config.search_config.rerank_top_k
            )
            
            if not hybrid_results:
                logger.warning("⚠️ 混合检索返回空结果")
                return self._empty_result(query, enhanced_query, start_time, return_details, generate_answer)
            
            # 3. 文档重排序
            reranked_results = self.reranker.rerank(enhanced_query, hybrid_results)
            
            # 4. 格式化检索结果
            final_results = self._format_results(reranked_results)
            
            # 5. 生成答案（如果需要）
            answer_info = None
            if generate_answer:
                answer_info = self.answer_generator.generate_answer(
                    query, final_results, context_limit=2000
                )
            
            # 6. 创建反馈条目
            feedback_entry = self.feedback_manager.create_feedback_entry(
                query=query,
                answer=answer_info["answer"] if answer_info else "",
                retrieved_docs=final_results,
                session_id=self.current_session_id
            )
            self.feedback_manager.save_feedback(feedback_entry)
            
            total_time = time.time() - start_time
            logger.info(f"✅ 搜索完成，耗时 {total_time:.2f}s，返回 {len(final_results)} 个结果")
            
            if return_details:
                return self._detailed_result_with_answer(
                    final_results, query, enhancement_result, 
                    total_time, answer_info, feedback_entry.id
                )
            else:
                if generate_answer and answer_info:
                    return {
                        "answer": answer_info["answer"],
                        "confidence": answer_info["confidence"],
                        "sources": final_results,
                        "feedback_id": feedback_entry.id
                    }
                else:
                    return final_results
                
        except Exception as e:
            logger.error(f"❌ 搜索失败: {e}")
            total_time = time.time() - start_time
            
            if return_details:
                return {
                    "results": [],
                    "error": str(e),
                    "total_time": total_time,
                    "answer": "抱歉，搜索过程中发生错误，无法提供答案。",
                    "confidence": 0.0
                }
            else:
                return {
                    "answer": "抱歉，搜索过程中发生错误，无法提供答案。",
                    "confidence": 0.0,
                    "sources": [],
                    "error": str(e)
                } if generate_answer else []
    
    def _format_results(self, results: List[tuple]) -> List[Dict]:
        """格式化搜索结果"""
        formatted_results = []
        
        for doc, score in results[:self.config.search_config.top_k]:
            result = {
                "id": doc.get("id"),
                "title": doc.get("title"),
                "content": doc.get("content", "")[:500] + "..." if len(doc.get("content", "")) > 500 else doc.get("content", ""),
                "abstract": doc.get("abstract"),
                "relevance_score": float(score),
                "medical_relevance": doc.get("medical_relevance_score", 0)
            }
            formatted_results.append(result)
        
        return formatted_results
    
    def _empty_result(self, query: str, enhanced_query: str, start_time: float, return_details: bool, generate_answer: bool = True):
        """空结果处理"""
        empty_answer = "抱歉，未找到与您的问题相关的医学文献。建议您：\n1. 尝试使用不同的关键词\n2. 检查拼写是否正确\n3. 咨询专业医生获取个性化建议。"
        
        if generate_answer:
            # 创建空结果的反馈条目
            feedback_entry = self.feedback_manager.create_feedback_entry(
                query=query,
                answer=empty_answer,
                retrieved_docs=[],
                session_id=self.current_session_id
            )
            self.feedback_manager.save_feedback(feedback_entry)
            
            if return_details:
                return {
                    "results": [],
                    "query": query,
                    "enhanced_query": enhanced_query,
                    "total_time": time.time() - start_time,
                    "answer": empty_answer,
                    "confidence": 0.1,
                    "feedback_id": feedback_entry.id
                }
            else:
                return {
                    "answer": empty_answer,
                    "confidence": 0.1,
                    "sources": [],
                    "feedback_id": feedback_entry.id
                }
        else:
            if return_details:
                return {
                    "results": [],
                    "query": query,
                    "enhanced_query": enhanced_query,
                    "total_time": time.time() - start_time
                }
            else:
                return []
    
    def _detailed_result_with_answer(self, results: List[Dict], query: str, 
                                   enhancement_result: Dict, total_time: float, 
                                   answer_info: Optional[Dict], feedback_id: str) -> Dict:
        """详细结果含答案"""
        result = {
            "results": results,
            "query": query,
            "enhanced_query": enhancement_result["enhanced_query"],
            "total_time": total_time,
            "feedback_id": feedback_id,
            "enhancement_info": enhancement_result,
            "config": {
                "vector_weight": self.config.search_config.vector_weight,
                "bm25_weight": self.config.search_config.bm25_weight,
                "top_k": self.config.search_config.top_k,
                "rerank_top_k": self.config.search_config.rerank_top_k
            }
        }
        
        if answer_info:
            result.update({
                "answer": answer_info["answer"],
                "confidence": answer_info["confidence"],
                "sources_used": answer_info["sources_used"],
                "generation_method": answer_info["generation_method"]
            })
        
        return result
    
    def batch_search(self, queries: List[str]) -> List[Dict]:
        """批量搜索"""
        results = []
        for query in queries:
            result = self.search(query, return_details=True)
            results.append(result)
        return results
    
    def update_search_config(self, **kwargs):
        """更新搜索配置"""
        for key, value in kwargs.items():
            if hasattr(self.config.search_config, key):
                setattr(self.config.search_config, key, value)
                logger.info(f"🔧 更新配置 {key} = {value}")
        
        if self.hybrid_retriever:
            self.hybrid_retriever.update_config(self.config.search_config)
    
    def set_session_id(self, session_id: str):
        """设置当前会话 ID"""
        self.current_session_id = session_id
        logger.info(f"🔄 设置会话 ID: {session_id}")
    
    def update_feedback(self, feedback_id: str, **kwargs) -> bool:
        """更新反馈"""
        return self.feedback_manager.update_feedback(feedback_id, **kwargs)
    
    def get_feedback_stats(self) -> Dict:
        """获取反馈统计"""
        return self.feedback_manager.get_feedback_stats()
    
    def analyze_query(self, query: str) -> Dict:
        """分析查询"""
        return self.query_enhancer.analyze_query(query)
    
    def get_system_info(self) -> Dict:
        """获取系统信息"""
        return {
            "initialized": self.is_initialized,
            "document_count": len(self.documents),
            "config": {
                "vector_weight": self.config.search_config.vector_weight,
                "bm25_weight": self.config.search_config.bm25_weight,
                "top_k": self.config.search_config.top_k,
                "rerank_top_k": self.config.search_config.rerank_top_k
            },
            "components": {
                "vector_retriever": self.vector_retriever is not None,
                "bm25_retriever": self.bm25_retriever is not None,
                "hybrid_retriever": self.hybrid_retriever is not None,
                "reranker": self.reranker.is_available() if self.reranker else False,
                "query_enhancer": self.query_enhancer.is_available() if self.query_enhancer else False,
                "answer_generator": self.answer_generator.is_available() if self.answer_generator else False,
                "feedback_manager": self.feedback_manager is not None
            },
            "feedback_stats": self.get_feedback_stats(),
            "device_info": get_device_info()
        }
    
    def get_enhancement_info(self, query: str) -> Dict:
        """获取查询增强信息"""
        if not self.is_initialized:
            return {"error": "系统未初始化"}
        
        try:
            enhancement_result = self.query_enhancer.comprehensive_enhance(query)
            analysis = self.query_enhancer.analyze_query(query)
            
            return {
                "enhancement": enhancement_result,
                "analysis": analysis,
                "available_intents": self.query_enhancer.get_model_info()["intent_types"]
            }
        except Exception as e:
            logger.error(f"⚠️ 查询增强信息获取失败: {e}")
            return {"error": str(e)}
    
    def explain_search(self, query: str) -> Dict:
        """解释搜索过程"""
        if not self.is_initialized:
            return {"error": "系统未初始化"}
        
        try:
            enhancement_result = self.query_enhancer.comprehensive_enhance(query)
            enhanced_query = enhancement_result["enhanced_query"]
            explanation = self.hybrid_retriever.explain_search(enhanced_query)
            
            explanation.update({
                "original_query": query,
                "enhancement_info": enhancement_result,
                "text_analysis": {
                    "medical_relevance": self.text_processor.calculate_medical_relevance(query),
                    "medical_terms": self.text_processor.extract_medical_terms(query)
                }
            })
            
            return explanation
            
        except Exception as e:
            logger.error(f"❌ 搜索解释失败: {e}")
            return {"error": str(e)}
    
    def cleanup(self):
        """清理资源"""
        if self.vector_retriever:
            self.vector_retriever.close()
        
        logger.info("🧹 资源清理完成")