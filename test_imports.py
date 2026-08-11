#!/usr/bin/env python3
"""
测试模块导入和基本功能
"""

import sys
from pathlib import Path

def test_imports():
    """测试所有模块导入"""
    print("🧪 测试模块导入...")
    
    try:
        print("📦 测试配置模块...")
        from config.settings import SystemConfig, get_default_config
        print("✅ 配置模块导入成功")
        
        print("📦 测试工具模块...")
        from utils.device_utils import get_optimal_device
        from utils.logging_config import setup_logging
        print("✅ 工具模块导入成功")
        
        print("📦 测试核心模块...")
        from core.text_processor import TextProcessor
        print("✅ 文本处理器导入成功")
        
        from core.retrievers.vector_retriever import VectorRetriever
        from core.retrievers.bm25_retriever import BM25Retriever
        from core.retrievers.hybrid_retriever import HybridRetriever
        print("✅ 检索器模块导入成功")
        
        from core.rankers.document_reranker import DocumentReranker
        from core.enhancers.query_enhancer import QueryEnhancer
        print("✅ 重排序和增强模块导入成功")
        
        print("📦 测试服务模块...")
        from services.rag_service import MedicalRAGService
        print("✅ RAG服务导入成功")
        
        print("📦 测试前端模块...")
        from frontend.components.search_interface import SearchInterface
        from frontend.components.config_panel import ConfigPanel
        from frontend.components.results_display import ResultsDisplay
        from frontend.components.system_info import SystemInfoPanel
        print("✅ 前端组件导入成功")
        
        print("\n🎉 所有模块导入测试通过!")
        return True
        
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return False
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False

def test_basic_functionality():
    """测试基本功能"""
    print("\n🧪 测试基本功能...")
    
    try:
        from config.settings import get_default_config
        from core.text_processor import TextProcessor
        
        config = get_default_config()
        print(f"✅ 配置加载成功: vector_weight={config.search_config.vector_weight}")
        
        processor = TextProcessor()
        test_text = "白血病是一种血液系统恶性肿瘤"
        tokens = processor.tokenize_chinese(test_text)
        relevance = processor.calculate_medical_relevance(test_text)
        
        print(f"✅ 文本处理测试通过: tokens={len(tokens)}, relevance={relevance:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 功能测试失败: {e}")
        return False

def main():
    """主函数"""
    print("🚀 医疗RAG系统 - 模块测试")
    print("="*50)
    
    success = True
    
    success &= test_imports()
    success &= test_basic_functionality()
    
    print("\n" + "="*50)
    if success:
        print("🎉 所有测试通过! 系统重构成功")
        print("\n📖 使用方法:")
        print("  命令行模式: python main.py --mode cli")
        print("  Web界面:   python main.py --mode web")
    else:
        print("❌ 测试失败，请检查依赖和代码")
    
    return success

if __name__ == "__main__":
    main()