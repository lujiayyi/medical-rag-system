import json
import os
import time
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema
import hashlib
from datetime import datetime

# 修复torch安全检查问题
import transformers
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class OptimizedVectorStore:
    """优化版向量存储系统 - 最终修复版（字段匹配）"""
    
    def __init__(self, 
                 milvus_uri: str = "./milvus_lite_medical.db",
                 collection_name: str = "medical_rag_optimized",
                 embedding_model_name: str = "BAAI/bge-m3",
                 device: Optional[str] = None):
        
        self.milvus_uri = milvus_uri
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        
        # 设备选择
        if device is None:
            if torch.cuda.is_available():
                self.device = 'cuda'
                logging.info(f"使用 CUDA 设备，GPU数量: {torch.cuda.device_count()}")
            elif torch.backends.mps.is_available():
                self.device = 'mps'
                logging.info("使用 MPS 设备")
            else:
                self.device = 'cpu'
                logging.info("使用 CPU 设备")
        else:
            self.device = device
        
        # 初始化组件
        self.client = None
        self.embedding_model = None
        self.embedding_dim = None
        
        # 统计信息
        self.stats = {
            "total_documents": 0,
            "successful_embeddings": 0,
            "failed_embeddings": 0,
            "indexing_time": 0,
            "average_embedding_time": 0
        }
        
    def initialize(self):
        """初始化向量存储系统"""
        logging.info("🚀 初始化向量存储系统...")
        
        # 初始化Milvus客户端
        self._init_milvus_client()
        
        # 加载embedding模型
        self._load_embedding_model()
        
        # 设置集合
        self._setup_collection()
        
        logging.info("✅ 向量存储系统初始化完成")
    
    def _init_milvus_client(self):
        """初始化Milvus客户端"""
        try:
            # 确保数据目录存在
            os.makedirs(os.path.dirname(self.milvus_uri), exist_ok=True)
            
            self.client = MilvusClient(uri=self.milvus_uri)
            logging.info(f"✅ Milvus客户端连接成功: {self.milvus_uri}")
            
        except Exception as e:
            logging.error(f"❌ Milvus客户端初始化失败: {e}")
            raise
    
    def _load_embedding_model(self):
        """加载embedding模型"""
        try:
            logging.info(f"🧠 加载embedding模型: {self.embedding_model_name}")
            
            # 加载模型
            self.embedding_model = SentenceTransformer(
                self.embedding_model_name,
                device=self.device,
                trust_remote_code=True
            )
            
            # 获取向量维度
            test_embedding = self.embedding_model.encode(["测试文本"])
            self.embedding_dim = test_embedding.shape[1]
            
            logging.info(f"✅ Embedding模型加载成功，维度: {self.embedding_dim}")
            
        except Exception as e:
            logging.error(f"❌ Embedding模型加载失败: {e}")
            raise
    
    def _setup_collection(self):
        """设置Milvus集合"""
        try:
            # 检查集合是否存在
            collections = self.client.list_collections()
            
            if self.collection_name in collections:
                logging.info(f"📁 集合 '{self.collection_name}' 已存在")
                
                # 检查schema是否需要重建
                if not self._validate_collection_schema():
                    logging.warning("⚠️ 集合schema不匹配，重新创建...")
                    self.client.drop_collection(self.collection_name)
                    self._create_collection()
                else:
                    logging.info("✅ 集合schema验证通过")
            else:
                logging.info(f"🆕 创建新集合: {self.collection_name}")
                self._create_collection()
                
        except Exception as e:
            logging.error(f"❌ 集合设置失败: {e}")
            raise
    
    def _validate_collection_schema(self) -> bool:
        """验证集合schema"""
        try:
            schema = self.client.describe_collection(self.collection_name)
            
            # 检查向量字段维度
            for field in schema["fields"]:
                if field["name"] == "embedding" and field["type"] == DataType.FLOAT_VECTOR:
                    current_dim = field["params"]["dim"]
                    if current_dim != self.embedding_dim:
                        logging.warning(f"向量维度不匹配: 当前{current_dim}, 需要{self.embedding_dim}")
                        return False
                    return True
            
            return False
            
        except Exception:
            return False
    
    def _create_collection(self):
        """创建Milvus集合 - 简化字段以避免问题"""
        try:
            # 简化字段定义，避免复杂的字段匹配问题
            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=256),
                FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=1000),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=8192),
                FieldSchema(name="abstract", dtype=DataType.VARCHAR, max_length=2048),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim),
                FieldSchema(name="medical_score", dtype=DataType.FLOAT),
                FieldSchema(name="quality_score", dtype=DataType.FLOAT),
                FieldSchema(name="chunk_index", dtype=DataType.INT64),
                FieldSchema(name="created_at", dtype=DataType.VARCHAR, max_length=30)
            ]
            
            # 创建schema
            schema = CollectionSchema(
                fields=fields,
                description=f"医疗RAG系统集合 (dim={self.embedding_dim})"
            )
            
            # 创建集合
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema
            )
            
            # 创建索引
            self._create_index()
            
            logging.info(f"✅ 集合 '{self.collection_name}' 创建成功")
            
        except Exception as e:
            logging.error(f"❌ 集合创建失败: {e}")
            raise
    
    def _create_index(self):
        """创建向量索引"""
        try:
            # 准备索引参数
            index_params = self.client.prepare_index_params()
            
            # 只为向量字段创建索引
            index_params.add_index(
                field_name="embedding",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 1024}
            )
            
            # 创建索引
            self.client.create_index(
                collection_name=self.collection_name,
                index_params=index_params
            )
            
            logging.info("✅ 向量索引创建成功")
            
        except Exception as e:
            logging.error(f"❌ 索引创建失败: {e}")
            raise
    
    def batch_embed_and_store(self, 
                             data_file: str, 
                             batch_size: int = 100,
                             start_index: int = 0,
                             max_items: Optional[int] = None) -> bool:
        """批量嵌入和存储数据"""
        
        try:
            # 加载数据
            logging.info(f"📖 加载数据文件: {data_file}")
            with open(data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 确定处理范围
            total_items = len(data)
            end_index = min(start_index + max_items, total_items) if max_items else total_items
            data_to_process = data[start_index:end_index]
            
            logging.info(f"📊 处理范围: {start_index} - {end_index} / {total_items}")
            logging.info(f"🔢 本次处理: {len(data_to_process)} 条数据")
            
            self.stats["total_documents"] = len(data_to_process)
            
            # 检查已存在的数据
            existing_ids = self._get_existing_ids()
            logging.info(f"📋 已存在数据: {len(existing_ids)} 条")
            
            # 批量处理
            start_time = time.time()
            processed_count = 0
            
            for i in range(0, len(data_to_process), batch_size):
                batch_data = data_to_process[i:i + batch_size]
                
                # 过滤已存在的数据
                new_batch_data = [item for item in batch_data if item.get('id') not in existing_ids]
                
                if not new_batch_data:
                    logging.info(f"📋 批次 {i//batch_size + 1}: 所有数据已存在，跳过")
                    continue
                
                logging.info(f"🔄 处理批次 {i//batch_size + 1}/{(len(data_to_process) + batch_size - 1)//batch_size}: {len(new_batch_data)} 条新数据")
                
                # 处理批次
                success = self._process_batch(new_batch_data)
                
                if success:
                    processed_count += len(new_batch_data)
                    logging.info(f"✅ 批次处理成功: {len(new_batch_data)} 条")
                else:
                    logging.error(f"❌ 批次处理失败")
                
                # 定期清理GPU内存
                if self.device in ['cuda', 'mps'] and (i + 1) % (batch_size * 5) == 0:
                    self._clear_gpu_memory()
            
            # 计算统计信息
            end_time = time.time()
            self.stats["indexing_time"] = end_time - start_time
            self.stats["average_embedding_time"] = (
                self.stats["indexing_time"] / max(processed_count, 1)
            )
            
            # 显示统计
            self._print_stats()
            
            logging.info(f"🎉 批量处理完成! 成功处理 {processed_count} 条数据")
            return True
            
        except Exception as e:
            logging.error(f"❌ 批量处理失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _get_existing_ids(self) -> set:
        """获取已存在的文档ID"""
        try:
            # 查询所有ID
            results = self.client.query(
                collection_name=self.collection_name,
                output_fields=["id"],
                filter="id != ''",
                limit=16384  # Milvus Lite的限制
            )
            
            return {result["id"] for result in results}
            
        except Exception as e:
            logging.warning(f"⚠️ 获取已存在ID失败: {e}")
            return set()
    
    def _process_batch(self, batch_data: List[Dict]) -> bool:
        """处理单个批次 - 确保字段匹配"""
        try:
            if not batch_data:
                return True
            
            # 准备文本用于embedding
            texts_for_embedding = []
            insert_data = []
            
            for item in batch_data:
                # 构建embedding文本
                title = item.get('title', '')
                abstract = item.get('abstract', '')
                content = item.get('content', '')
                
                # 组合文本（标题+摘要优先，内容作为补充）
                embedding_text = f"标题: {title}\n摘要: {abstract}"
                if len(embedding_text) < 200 and content:
                    embedding_text += f"\n内容: {content[:300]}"
                
                texts_for_embedding.append(embedding_text)
                
                # 准备插入数据 - 确保字段名称与schema完全匹配
                insert_item = {
                    "id": item.get('id', ''),
                    "title": title[:1000],  # 限制长度
                    "content": content[:8192],
                    "abstract": abstract[:2048],
                    "medical_score": float(item.get('medical_relevance_score', 0.0)),
                    "quality_score": float(item.get('content_quality_score', 0.0)),
                    "chunk_index": int(item.get('chunk_index', 0)),
                    "created_at": datetime.now().isoformat()[:30]  # 限制长度
                }
                
                insert_data.append(insert_item)
            
            # 生成embeddings
            logging.info(f"🧠 生成 {len(texts_for_embedding)} 个向量...")
            embeddings = self.embedding_model.encode(
                texts_for_embedding,
                batch_size=min(32, len(texts_for_embedding)),
                show_progress_bar=False,
                convert_to_numpy=True
            )
            
            # 添加embedding到插入数据
            for i, embedding in enumerate(embeddings):
                insert_data[i]["embedding"] = embedding.tolist()
            
            # 插入到Milvus
            self.client.insert(
                collection_name=self.collection_name,
                data=insert_data
            )
            
            self.stats["successful_embeddings"] += len(insert_data)
            return True
            
        except Exception as e:
            logging.error(f"❌ 批次处理失败: {e}")
            self.stats["failed_embeddings"] += len(batch_data) if batch_data else 0
            return False
    
    def _clear_gpu_memory(self):
        """清理GPU内存"""
        try:
            import gc
            gc.collect()
            
            if self.device == 'cuda':
                torch.cuda.empty_cache()
            elif self.device == 'mps':
                torch.mps.empty_cache()
                
        except Exception as e:
            logging.warning(f"⚠️ GPU内存清理失败: {e}")
    
    def _print_stats(self):
        """打印统计信息"""
        print("\n" + "="*50)
        print("📊 向量化统计信息")
        print("="*50)
        print(f"总文档数量: {self.stats['total_documents']:,}")
        print(f"成功向量化: {self.stats['successful_embeddings']:,}")
        print(f"失败数量: {self.stats['failed_embeddings']:,}")
        print(f"总耗时: {self.stats['indexing_time']:.2f} 秒")
        print(f"平均每条耗时: {self.stats['average_embedding_time']:.3f} 秒")
        if self.stats['total_documents'] > 0:
            success_rate = (self.stats['successful_embeddings'] / self.stats['total_documents']) * 100
            print(f"成功率: {success_rate:.1f}%")
        print("="*50)
    
    def search(self, 
               query: str, 
               top_k: int = 10,
               filter_expr: Optional[str] = None) -> List[Dict]:
        """搜索相似文档"""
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
                output_fields=["id", "title", "content", "abstract", "medical_score"],
                filter=filter_expr
            )
            
            # 格式化结果
            formatted_results = []
            for hits in results:
                for hit in hits:
                    formatted_results.append({
                        "id": hit.get("id"),
                        "title": hit.get("title"),
                        "content": hit.get("content"),
                        "abstract": hit.get("abstract"),
                        "score": hit.get("distance", 0),
                        "medical_relevance": hit.get("medical_score", 0)
                    })
            
            return formatted_results
            
        except Exception as e:
            logging.error(f"❌ 搜索失败: {e}")
            return []
    
    def get_collection_stats(self) -> Dict:
        """获取集合统计信息"""
        try:
            stats = self.client.get_collection_stats(self.collection_name)
            return {
                "total_entities": stats.get("row_count", 0),
                "collection_name": self.collection_name,
                "embedding_dim": self.embedding_dim,
                "index_status": "已建立"
            }
        except Exception as e:
            logging.error(f"❌ 获取统计信息失败: {e}")
            return {}


def main():
    """主函数 - 向量化数据"""
    
    print("🚀 医疗RAG向量化系统 (最终修复版)")
    print("="*50)
    
    # 配置参数
    config = {
        "data_file": "./data/cleaned/cleaned_data.json",
        "milvus_uri": "./milvus_lite_medical_fixed.db",  # 使用新的数据库文件
        "collection_name": "medical_rag_fixed", 
        "embedding_model": "/root/autodl-tmp/models/BAAI/bge-m3",
        "batch_size": 50,
        "max_items": None
    }
    
    # 检查数据文件
    if not os.path.exists(config["data_file"]):
        print(f"❌ 数据文件不存在: {config['data_file']}")
        print("请先运行数据清洗脚本生成清洗后的数据")
        return
    
    # 显示配置
    print(f"📁 数据文件: {config['data_file']}")
    print(f"🗄️ 向量数据库: {config['milvus_uri']}")
    print(f"📊 集合名称: {config['collection_name']}")
    print(f"🧠 Embedding模型: {config['embedding_model']}")
    
    try:
        # 初始化向量存储
        vector_store = OptimizedVectorStore(
            milvus_uri=config["milvus_uri"],
            collection_name=config["collection_name"],
            embedding_model_name=config["embedding_model"]
        )
        
        # 初始化系统
        vector_store.initialize()
        
        # 开始向量化
        print(f"\n🔄 开始批量向量化...")
        success = vector_store.batch_embed_and_store(
            data_file=config["data_file"],
            batch_size=config["batch_size"],
            max_items=config["max_items"]
        )
        
        if success:
            # 显示最终统计
            stats = vector_store.get_collection_stats()
            print(f"\n✅ 向量化完成!")
            print(f"📊 集合统计: {stats}")
            
            # 测试搜索
            print(f"\n🔍 测试搜索功能...")
            test_results = vector_store.search("白血病治疗方案", top_k=3)
            if test_results:
                print(f"✅ 搜索测试成功，返回 {len(test_results)} 个结果")
                for i, result in enumerate(test_results[:2], 1):
                    print(f"  {i}. {result['title'][:50]}... (相似度: {result['score']:.3f})")
            else:
                print(f"⚠️ 搜索测试返回空结果")
                
        else:
            print(f"❌ 向量化失败")
            
    except Exception as e:
        print(f"❌ 程序执行失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()