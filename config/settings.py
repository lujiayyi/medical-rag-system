import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelPaths:
    """模型路径配置"""
    embedding_model: str = "/root/autodl-tmp/models/BAAI/bge-m3"
    reranker_model: str = "/root/autodl-tmp/models/bge-reranker-v2-m3"
    query_enhancer_model: str = "/root/autodl-tmp/models/Qwen2.5-0.5B-Instruct"

@dataclass
class DataPaths:
    """数据路径配置"""
    base_dir: Path = Path(".")
    milvus_uri: str = "./milvus_lite_medical_fixed.db"
    collection_name: str = "medical_rag_fixed"
    data_file: str = "./data/cleaned/cleaned_data.json"
    
    def __post_init__(self):
        self.base_dir = Path(self.base_dir).resolve()
        
        if not os.path.isabs(self.milvus_uri):
            self.milvus_uri = str(self.base_dir / self.milvus_uri)
        
        if not os.path.isabs(self.data_file):
            self.data_file = str(self.base_dir / self.data_file)

@dataclass
class SearchConfig:
    """搜索配置"""
    vector_weight: float = 0.7
    bm25_weight: float = 0.3
    top_k: int = 10
    rerank_top_k: int = 20
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    
    def __post_init__(self):
        assert self.vector_weight + self.bm25_weight == 1.0, "权重之和必须为1.0"
        assert self.top_k <= self.rerank_top_k, "top_k不能大于rerank_top_k"

@dataclass
class SystemConfig:
    """系统配置"""
    model_paths: ModelPaths = None
    data_paths: DataPaths = None
    search_config: SearchConfig = None
    device: Optional[str] = None
    log_level: str = "INFO"
    
    def __post_init__(self):
        if self.model_paths is None:
            self.model_paths = ModelPaths()
        if self.data_paths is None:
            self.data_paths = DataPaths()
        if self.search_config is None:
            self.search_config = SearchConfig()

def get_default_config() -> SystemConfig:
    """获取默认系统配置"""
    return SystemConfig()

def validate_paths(config: SystemConfig) -> bool:
    """验证路径有效性"""
    paths_to_check = [
        config.data_paths.data_file,
        config.data_paths.milvus_uri
    ]
    
    for path in paths_to_check:
        if not os.path.exists(path):
            print(f"⚠️ 路径不存在: {path}")
            return False
    
    return True