import json
import os
import time
import logging
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient
from rank_bm25 import BM25Okapi
from sklearn.preprocessing import MinMaxScaler
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    pipeline
)
from dataclasses import dataclass
from datetime import datetime
import jieba
import warnings
warnings.filterwarnings('ignore')

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

@dataclass
class SearchConfig:
    """搜索配置"""
    # 混合检索权重
    vector_weight: float = 0.7
    bm25_weight: float = 0.3
    
    # 检索参数
    top_k: int = 10
    rerank_top_k: int = 20
    
    # 生成参数
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9

class TextProcessor:
    """文本处理工具"""
    
    def __init__(self):
        # 医学关键词
        self.medical_keywords = {
            '白血病', '化疗', '骨髓', '移植', '治疗', '症状', '诊断', 
            '药物', '康复', '预后', '血液', '细胞', '免疫', '感染',
            '贫血', '血小板', '白细胞', '红细胞', '淋巴', '髓系'
        }
        
        # 停用词
        self.stopwords = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人',
            '都', '一', '个', '上', '也', '很', '到', '说', '要', '去',
            '你', '会', '着', '没', '看', '好', '自己', '这', '那'
        }
    
    def clean_text(self, text: str) -> str:
        """清理文本"""
        if not text:
            return ""
        
        # 去除特殊字符
        text = re.sub(r'[^\w\s\u4e00-\u9fff]', ' ', text)
        # 规范化空白字符
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def tokenize_chinese(self, text: str) -> List[str]:
        """中文分词"""
        text = self.clean_text(text)
        if not text:
            return []
        
        # 使用jieba分词
        words = jieba.lcut(text)
        
        # 过滤停用词和短词
        filtered_words = [
            word.lower() for word in words 
            if len(word) > 1 and word not in self.stopwords
        ]
        
        return filtered_words
    
    def extract_medical_terms(self, text: str) -> List[str]:
        """提取医学术语"""
        words = self.tokenize_chinese(text)
        medical_terms = [word for word in words if any(keyword in word for keyword in self.medical_keywords)]
        return medical_terms
    
    def calculate_medical_relevance(self, text: str) -> float:
        """计算医学相关性得分"""
        words = self.tokenize_chinese(text)
        if not words:
            return 0.0
        
        medical_word_count = sum(1 for word in words if any(keyword in word for keyword in self.medical_keywords))
        return medical_word_count / len(words)

class BM25Retriever:
    """BM25检索器"""
    
    def __init__(self, documents: List[Dict], text_processor: TextProcessor):
        self.documents = documents
        self.text_processor = text_processor
        self.bm25 = None
        self.doc_tokens = []
        self._build_index()
    
    def _build_index(self):
        """构建BM25索引"""
        logging.info("🔍 构建BM25索引...")
        
        corpus = []
        for doc in tqdm(self.documents, desc="分词处理"):
            # 组合文档文本
            title = doc.get('title', '')
            abstract = doc.get('abstract', '')
            content = doc.get('content', '')
            
            # 构建完整文档文本
            full_text = f"{title} {abstract} {content}"
            
            # 分词
            tokens = self.text_processor.tokenize_chinese(full_text)
            self.doc_tokens.append(tokens)
            corpus.append(tokens)
        
        # 构建BM25索引
        self.bm25 = BM25Okapi(corpus)
        logging.info(f"✅ BM25索引构建完成，文档数: {len(corpus)}")
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Dict, float]]:
        """BM25检索"""
        try:
            # 查询分词
            query_tokens = self.text_processor.tokenize_chinese(query)
            if not query_tokens:
                return []
            
            # 获取BM25分数
            scores = self.bm25.get_scores(query_tokens)
            
            # 排序并返回top_k结果
            scored_docs = list(zip(self.documents, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            return scored_docs[:top_k]
            
        except Exception as e:
            logging.error(f"❌ BM25检索失败: {e}")
            return []

class VectorRetriever:
    """向量检索器 - 复用您的向量存储"""
    
    def __init__(self, 
                 milvus_uri: str,
                 collection_name: str,
                 embedding_model_name: str,
                 device: Optional[str] = None):
        
        self.milvus_uri = milvus_uri
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        self.device = device or self._get_device()
        
        # 初始化组件
        self.client = None
        self.embedding_model = None
        
        self._initialize()
    
    def _get_device(self):
        """设备选择"""
        if torch.cuda.is_available():
            return 'cuda'
        elif torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    
    def _initialize(self):
        """初始化向量检索器"""
        # 连接Milvus
        self.client = MilvusClient(uri=self.milvus_uri)
        
        # 加载embedding模型
        self.embedding_model = SentenceTransformer(
            self.embedding_model_name,
            device=self.device,
            trust_remote_code=True
        )
        
        logging.info(f"✅ 向量检索器初始化完成")
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Dict, float]]:
        """向量检索"""
        try:
            # 生成查询向量
            query_embedding = self.embedding_model.encode([query])
            
            # 执行搜索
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
            
            # 格式化结果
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
                    score = 1.0 - hit.get("distance", 1.0)  # 转换为相似度
                    retrieved_docs.append((doc, score))
            
            return retrieved_docs
            
        except Exception as e:
            logging.error(f"❌ 向量检索失败: {e}")
            return []

class HybridRetriever:
    """混合检索器 - 结合向量检索和BM25"""
    
    def __init__(self, 
                 vector_retriever: VectorRetriever,
                 bm25_retriever: BM25Retriever,
                 config: SearchConfig):
        
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.config = config
        self.scaler = MinMaxScaler()
        
        # 创建文档ID到索引的映射
        self.doc_id_to_index = {}
        for i, doc in enumerate(bm25_retriever.documents):
            doc_id = doc.get('id', str(i))
            self.doc_id_to_index[doc_id] = i
    
    def normalize_scores(self, scores: List[float]) -> np.ndarray:
        """归一化分数"""
        if not scores or len(scores) <= 1:
            return np.array(scores)
        
        scores_array = np.array(scores).reshape(-1, 1)
        normalized = self.scaler.fit_transform(scores_array).flatten()
        return normalized
    
    def search(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """混合检索"""
        if top_k is None:
            top_k = self.config.top_k
        
        try:
            # 1. 向量检索
            logging.info(f"🔍 执行向量检索...")
            vector_results = self.vector_retriever.search(query, top_k * 2)
            
            # 2. BM25检索
            logging.info(f"🔍 执行BM25检索...")
            bm25_results = self.bm25_retriever.search(query, top_k * 2)
            
            # 3. 合并结果
            combined_results = self._combine_results(vector_results, bm25_results)
            
            # 4. 按混合分数排序
            combined_results.sort(key=lambda x: x[1], reverse=True)
            
            logging.info(f"✅ 混合检索完成，返回 {len(combined_results[:top_k])} 个结果")
            return combined_results[:top_k]
            
        except Exception as e:
            logging.error(f"❌ 混合检索失败: {e}")
            return []
    
    def _combine_results(self, 
                        vector_results: List[Tuple[Dict, float]], 
                        bm25_results: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """合并检索结果"""
        
        # 收集所有文档及其分数
        doc_scores = {}
        
        # 处理向量检索结果
        vector_scores = [score for _, score in vector_results]
        normalized_vector_scores = self.normalize_scores(vector_scores)
        
        for i, (doc, _) in enumerate(vector_results):
            doc_id = doc.get('id', '')
            if doc_id:
                doc_scores[doc_id] = {
                    'doc': doc,
                    'vector_score': normalized_vector_scores[i] if i < len(normalized_vector_scores) else 0,
                    'bm25_score': 0
                }
        
        # 处理BM25检索结果
        bm25_scores = [score for _, score in bm25_results]
        normalized_bm25_scores = self.normalize_scores(bm25_scores)
        
        for i, (doc, _) in enumerate(bm25_results):
            doc_id = doc.get('id', '')
            if doc_id:
                if doc_id in doc_scores:
                    doc_scores[doc_id]['bm25_score'] = normalized_bm25_scores[i] if i < len(normalized_bm25_scores) else 0
                else:
                    doc_scores[doc_id] = {
                        'doc': doc,
                        'vector_score': 0,
                        'bm25_score': normalized_bm25_scores[i] if i < len(normalized_bm25_scores) else 0
                    }
        
        # 计算混合分数
        combined_results = []
        for doc_id, scores in doc_scores.items():
            hybrid_score = (
                self.config.vector_weight * scores['vector_score'] +
                self.config.bm25_weight * scores['bm25_score']
            )
            combined_results.append((scores['doc'], hybrid_score))
        
        return combined_results

class DocumentReranker:
    """文档重排序器"""
    
    def __init__(self, model_name: str = "/root/autodl-tmp/models/bge-reranker-v2-m3"):
        self.model_name = model_name
        self.device = self._get_device()
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _get_device(self):
        """设备选择"""
        if torch.cuda.is_available():
            return 'cuda'
        elif torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    
    def _load_model(self):
        """加载重排序模型"""
        try:
            logging.info(f"🧠 加载重排序模型: {self.model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            ).to(self.device)
            
            logging.info(f"✅ 重排序模型加载成功")
            
        except Exception as e:
            logging.error(f"❌ 重排序模型加载失败: {e}")
            self.model = None
            self.tokenizer = None
    
    def rerank(self, query: str, documents: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """重排序文档"""
        if not self.model or not documents:
            return documents
        
        try:
            logging.info(f"🔄 重排序 {len(documents)} 个文档...")
            
            # 准备文本对
            text_pairs = []
            docs = []
            
            for doc, score in documents:
                title = doc.get('title', '')
                abstract = doc.get('abstract', '')
                content = doc.get('content', '')
                
                # 组合文档文本
                doc_text = f"{title}\n{abstract}"
                if len(doc_text) < 200 and content:
                    doc_text += f"\n{content[:300]}"
                
                text_pairs.append((query, doc_text))
                docs.append(doc)
            
            # 批处理重排序
            rerank_scores = []
            batch_size = 8
            
            for i in range(0, len(text_pairs), batch_size):
                batch_pairs = text_pairs[i:i + batch_size]
                
                # 编码
                features = self.tokenizer(
                    batch_pairs,
                    padding=True,
                    truncation=True,
                    return_tensors='pt',
                    max_length=512
                )
                
                features = {k: v.to(self.device) for k, v in features.items()}
                
                # 预测
                with torch.no_grad():
                    scores = self.model(**features).logits.flatten()
                    rerank_scores.extend(scores.cpu().tolist())
            
            # 按重排序分数排序
            reranked_results = list(zip(docs, rerank_scores))
            reranked_results.sort(key=lambda x: x[1], reverse=True)
            
            logging.info(f"✅ 重排序完成")
            return reranked_results
            
        except Exception as e:
            logging.error(f"❌ 重排序失败: {e}")
            return documents

class QueryEnhancer:
    """查询增强器"""
    
    def __init__(self, model_name: str = "/root/autodl-tmp/models/Qwen2.5-0.5B-Instruct"):
        self.model_name = model_name
        self.device = self._get_device()
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.text_processor = TextProcessor()
        self._load_model()
    
    def _get_device(self):
        if torch.cuda.is_available():
            return 'cuda'
        elif torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    
    def _load_model(self):
        """加载查询增强模型"""
        try:
            logging.info(f"🧠 加载查询增强模型: {self.model_name}")
            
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
            
            logging.info(f"✅ 查询增强模型加载成功")
            
        except Exception as e:
            logging.error(f"❌ 查询增强模型加载失败: {e}")
            self.pipeline = None
    
    def enhance_query(self, query: str) -> str:
        """增强查询"""
        if not self.pipeline:
            return query
        
        try:
            # 提取医学术语
            medical_terms = self.text_processor.extract_medical_terms(query)
            
            # 如果查询已经很专业，直接返回
            medical_relevance = self.text_processor.calculate_medical_relevance(query)
            if medical_relevance > 0.3 and len(query) >= 5:
                logging.info(f"📝 查询已具备医学专业性，保持原样: {query}")
                return query
            
            # 构建增强提示
            prompt = f"""请将以下用户查询转换为更专业的医学搜索查询，保留关键医学术语：

用户查询: {query}

专业医学查询:"""
            
            result = self.pipeline(prompt, max_new_tokens=20)[0]['generated_text']
            enhanced = result.split("专业医学查询:")[-1].strip()
            
            # 清理结果
            enhanced = re.sub(r'[^\w\s\u4e00-\u9fff]', '', enhanced)
            enhanced = enhanced.strip()
            
            if enhanced and len(enhanced) >= 3 and enhanced != query:
                logging.info(f"📝 查询增强: {query} -> {enhanced}")
                return enhanced
            else:
                return query
                
        except Exception as e:
            logging.warning(f"⚠️ 查询增强失败: {e}")
            return query

class HybridRAGSystem:
    """完整的混合检索RAG系统"""
    
    def __init__(self, 
                 milvus_uri: str,
                 collection_name: str,
                 data_file: str,
                 embedding_model_name: str,
                 config: SearchConfig = None):
        
        self.milvus_uri = milvus_uri
        self.collection_name = collection_name
        self.data_file = data_file
        self.embedding_model_name = embedding_model_name
        self.config = config or SearchConfig()
        
        # 组件
        self.text_processor = None
        self.vector_retriever = None
        self.bm25_retriever = None
        self.hybrid_retriever = None
        self.reranker = None
        self.query_enhancer = None
        
        # 数据
        self.documents = []
    
    def initialize(self):
        """初始化系统"""
        logging.info("🚀 初始化混合检索RAG系统...")
        
        # 1. 初始化文本处理器
        self.text_processor = TextProcessor()
        
        # 2. 加载文档数据
        self._load_documents()
        
        # 3. 初始化向量检索器
        self.vector_retriever = VectorRetriever(
            milvus_uri=self.milvus_uri,
            collection_name=self.collection_name,
            embedding_model_name=self.embedding_model_name
        )
        
        # 4. 初始化BM25检索器
        self.bm25_retriever = BM25Retriever(
            documents=self.documents,
            text_processor=self.text_processor
        )
        
        # 5. 初始化混合检索器
        self.hybrid_retriever = HybridRetriever(
            vector_retriever=self.vector_retriever,
            bm25_retriever=self.bm25_retriever,
            config=self.config
        )
        
        # 6. 初始化重排序器
        self.reranker = DocumentReranker()
        
        # 7. 初始化查询增强器
        self.query_enhancer = QueryEnhancer()
        
        logging.info("✅ 系统初始化完成")
    
    def _load_documents(self):
        """加载文档数据"""
        logging.info(f"📖 加载文档数据: {self.data_file}")
        
        with open(self.data_file, 'r', encoding='utf-8') as f:
            self.documents = json.load(f)
        
        logging.info(f"✅ 加载 {len(self.documents)} 个文档")
    
    def search(self, query: str, return_details: bool = False) -> Union[List[Dict], Dict]:
        """执行完整的混合检索"""
        start_time = time.time()
        
        logging.info(f"🔍 开始混合检索: {query}")
        
        try:
            # 1. 查询增强
            enhanced_query = self.query_enhancer.enhance_query(query)
            
            # 2. 混合检索
            hybrid_results = self.hybrid_retriever.search(
                enhanced_query, 
                top_k=self.config.rerank_top_k
            )
            
            if not hybrid_results:
                logging.warning("⚠️ 混合检索返回空结果")
                return [] if not return_details else {
                    "results": [],
                    "query": query,
                    "enhanced_query": enhanced_query,
                    "total_time": time.time() - start_time
                }
            
            # 3. 文档重排序
            reranked_results = self.reranker.rerank(enhanced_query, hybrid_results)
            
            # 4. 格式化最终结果
            final_results = []
            for doc, score in reranked_results[:self.config.top_k]:
                result = {
                    "id": doc.get("id"),
                    "title": doc.get("title"),
                    "content": doc.get("content", "")[:500] + "...",
                    "abstract": doc.get("abstract"),
                    "relevance_score": float(score),
                    "medical_relevance": doc.get("medical_relevance_score", 0)
                }
                final_results.append(result)
            
            total_time = time.time() - start_time
            logging.info(f"✅ 检索完成，耗时 {total_time:.2f}s，返回 {len(final_results)} 个结果")
            
            if return_details:
                return {
                    "results": final_results,
                    "query": query,
                    "enhanced_query": enhanced_query,
                    "total_time": total_time,
                    "config": {
                        "vector_weight": self.config.vector_weight,
                        "bm25_weight": self.config.bm25_weight,
                        "top_k": self.config.top_k
                    }
                }
            else:
                return final_results
                
        except Exception as e:
            logging.error(f"❌ 检索失败: {e}")
            import traceback
            traceback.print_exc()
            return [] if not return_details else {
                "results": [],
                "error": str(e),
                "total_time": time.time() - start_time
            }
    
    def batch_search(self, queries: List[str]) -> List[Dict]:
        """批量搜索"""
        results = []
        for query in tqdm(queries, desc="批量搜索"):
            result = self.search(query, return_details=True)
            results.append(result)
        return results


def main():
    """主函数 - 测试混合检索系统"""
    
    print("🚀 医疗混合检索RAG系统测试")
    print("="*60)
    
    # 配置参数
    config = {
        "milvus_uri": "./milvus_lite_medical_fixed.db",
        "collection_name": "medical_rag_fixed",
        "data_file": "./data/cleaned/cleaned_data.json",
        "embedding_model": "/root/autodl-tmp/models/BAAI/bge-m3"
    }
    
    # 检查文件是否存在
    for key, path in config.items():
        if key in ['milvus_uri', 'data_file'] and not os.path.exists(path):
            print(f"❌ 文件不存在: {path}")
            return
    
    # 搜索配置
    search_config = SearchConfig(
        vector_weight=0.7,
        bm25_weight=0.3,
        top_k=5,
        rerank_top_k=15
    )
    
    try:
        # 初始化系统
        rag_system = HybridRAGSystem(
            milvus_uri=config["milvus_uri"],
            collection_name=config["collection_name"],
            data_file=config["data_file"],
            embedding_model_name=config["embedding_model"],
            config=search_config
        )
        
        # 初始化
        rag_system.initialize()
        
        # 测试查询
        test_queries = [
            "白血病的治疗方法",
            "骨髓移植的适应症",
            "化疗期间的注意事项",
            "急性白血病预后如何",
            "血小板减少怎么办"
        ]
        
        print(f"\n🔍 开始测试查询...")
        print("="*60)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n📝 测试查询 {i}: {query}")
            print("-" * 40)
            
            # 执行搜索
            result = rag_system.search(query, return_details=True)
            
            if result.get("results"):
                print(f"✅ 找到 {len(result['results'])} 个相关结果")
                print(f"⏱️ 耗时: {result['total_time']:.2f}s")
                print(f"🔧 增强查询: {result['enhanced_query']}")
                
                # 显示前3个结果
                for j, doc in enumerate(result["results"][:3], 1):
                    print(f"\n  {j}. {doc['title']}")
                    print(f"     相关性: {doc['relevance_score']:.3f}")
                    print(f"     摘要: {doc['abstract'][:100]}...")
            else:
                print(f"❌ 未找到相关结果")
                if "error" in result:
                    print(f"错误: {result['error']}")
        
        print(f"\n🎉 测试完成!")
        
        # 交互式搜索
        print(f"\n💬 进入交互式搜索模式 (输入 'quit' 退出):")
        print("="*60)
        
        while True:
            try:
                user_query = input("\n请输入您的医学问题: ").strip()
                
                if user_query.lower() in ['quit', 'exit', '退出', 'q']:
                    print("👋 再见!")
                    break
                
                if not user_query:
                    continue
                
                print(f"\n🔍 搜索中...")
                result = rag_system.search(user_query, return_details=True)
                
                if result.get("results"):
                    print(f"\n✅ 找到 {len(result['results'])} 个相关结果")
                    print(f"⏱️ 耗时: {result['total_time']:.2f}s")
                    
                    if result['enhanced_query'] != user_query:
                        print(f"🔧 查询增强: {result['enhanced_query']}")
                    
                    print("\n📋 检索结果:")
                    print("-" * 50)
                    
                    for i, doc in enumerate(result["results"], 1):
                        print(f"\n{i}. 📄 {doc['title']}")
                        print(f"   🎯 相关性: {doc['relevance_score']:.3f}")
                        print(f"   📝 摘要: {doc['abstract'][:150]}...")
                        
                        if doc['content']:
                            print(f"   📖 内容片段: {doc['content'][:200]}...")
                else:
                    print(f"\n❌ 抱歉，未找到与 '{user_query}' 相关的结果")
                    
            except KeyboardInterrupt:
                print(f"\n👋 用户中断，退出程序")
                break
            except Exception as e:
                print(f"\n❌ 搜索出错: {e}")
                continue
        
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")
        import traceback
        traceback.print_exc()


def create_streamlit_app():
    """创建Streamlit Web应用"""
    import streamlit as st
    
    st.set_page_config(
        page_title="医疗混合检索RAG系统",
        page_icon="🏥",
        layout="wide"
    )
    
    st.title("🏥 医疗混合检索RAG系统")
    st.markdown("**基于向量检索 + BM25 + 重排序的智能医学文档检索**")
    
    # 侧边栏配置
    with st.sidebar:
        st.header("⚙️ 系统配置")
        
        # 检索权重配置
        st.subheader("🔍 检索权重")
        vector_weight = st.slider("向量检索权重", 0.0, 1.0, 0.7, 0.1)
        bm25_weight = 1.0 - vector_weight
        st.write(f"BM25权重: {bm25_weight:.1f}")
        
        # 检索数量配置
        st.subheader("📊 检索参数")
        top_k = st.slider("返回结果数量", 1, 20, 5, 1)
        rerank_top_k = st.slider("重排序候选数量", 5, 50, 15, 5)
        
        # 显示配置
        st.subheader("💾 当前配置")
        st.json({
            "向量权重": vector_weight,
            "BM25权重": bm25_weight,
            "结果数量": top_k,
            "候选数量": rerank_top_k
        })
    
    # 初始化系统
    @st.cache_resource
    def init_rag_system():
        config = {
            "milvus_uri": "./milvus_lite_medical_fixed.db",
            "collection_name": "medical_rag_fixed",
            "data_file": "./data/cleaned/cleaned_data.json",
            "embedding_model": "/root/autodl-tmp/models/BAAI/bge-m3"
        }
        
        search_config = SearchConfig(
            vector_weight=0.7,
            bm25_weight=0.3,
            top_k=5,
            rerank_top_k=15
        )
        
        system = HybridRAGSystem(
            milvus_uri=config["milvus_uri"],
            collection_name=config["collection_name"],
            data_file=config["data_file"],
            embedding_model_name=config["embedding_model"],
            config=search_config
        )
        
        system.initialize()
        return system
    
    # 加载系统
    with st.spinner("🚀 初始化系统中..."):
        try:
            rag_system = init_rag_system()
            st.success("✅ 系统初始化成功!")
        except Exception as e:
            st.error(f"❌ 系统初始化失败: {e}")
            st.stop()
    
    # 主要界面
    st.header("💬 智能医学问答")
    
    # 查询输入
    col1, col2 = st.columns([4, 1])
    
    with col1:
        query = st.text_input(
            "请输入您的医学问题:",
            placeholder="例如: 白血病的治疗方法有哪些？",
            key="search_query"
        )
    
    with col2:
        search_button = st.button("🔍 搜索", type="primary")
    
    # 预设查询示例
    st.subheader("📝 示例查询")
    example_queries = [
        "急性白血病的诊断标准",
        "骨髓移植术后护理要点", 
        "化疗药物副作用管理",
        "血小板减少症治疗方案",
        "白血病患者营养指导"
    ]
    
    example_cols = st.columns(len(example_queries))
    for i, example_query in enumerate(example_queries):
        with example_cols[i]:
            if st.button(example_query, key=f"example_{i}"):
                query = example_query
                search_button = True
    
    # 执行搜索
    if search_button and query:
        # 更新系统配置
        rag_system.config.vector_weight = vector_weight
        rag_system.config.bm25_weight = bm25_weight
        rag_system.config.top_k = top_k
        rag_system.config.rerank_top_k = rerank_top_k
        
        with st.spinner(f"🔍 正在搜索: {query}"):
            try:
                result = rag_system.search(query, return_details=True)
                
                if result.get("results"):
                    # 搜索统计信息
                    st.success(f"✅ 找到 {len(result['results'])} 个相关结果")
                    
                    # 搜索详情
                    with st.expander("🔧 搜索详情", expanded=False):
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("耗时", f"{result['total_time']:.2f}s")
                        with col2:
                            st.metric("向量权重", f"{vector_weight:.1f}")
                        with col3:
                            st.metric("BM25权重", f"{bm25_weight:.1f}")
                        
                        if result['enhanced_query'] != query:
                            st.info(f"🔧 **查询增强**: {result['enhanced_query']}")
                    
                    # 搜索结果
                    st.header("📋 检索结果")
                    
                    for i, doc in enumerate(result["results"], 1):
                        with st.container():
                            # 结果标题和分数
                            col1, col2 = st.columns([4, 1])
                            with col1:
                                st.subheader(f"{i}. {doc['title']}")
                            with col2:
                                score_color = "green" if doc['relevance_score'] > 0.7 else "orange" if doc['relevance_score'] > 0.4 else "red"
                                st.markdown(f"**相关性**: <span style='color: {score_color}'>{doc['relevance_score']:.3f}</span>", unsafe_allow_html=True)
                            
                            # 文档内容
                            if doc.get('abstract'):
                                st.markdown(f"**📝 摘要**: {doc['abstract']}")
                            
                            if doc.get('content'):
                                with st.expander("📖 查看完整内容"):
                                    st.markdown(doc['content'])
                            
                            # 分隔线
                            if i < len(result["results"]):
                                st.divider()
                
                else:
                    st.warning(f"❌ 抱歉，未找到与 '{query}' 相关的结果")
                    if "error" in result:
                        st.error(f"错误详情: {result['error']}")
                        
            except Exception as e:
                st.error(f"❌ 搜索失败: {e}")
    
    # 页脚信息
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
        🏥 医疗混合检索RAG系统 | 基于向量检索 + BM25 + 智能重排序<br>
        💡 支持中文医学文档检索 | 🚀 实时查询增强
        </div>
        """, 
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--streamlit":
        # 运行Streamlit应用
        create_streamlit_app()
    else:
        # 运行命令行测试
        main()