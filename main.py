#!/usr/bin/env python3
"""
医疗混合检索RAG系统
主入口文件
"""

import sys
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from services.rag_service import MedicalRAGService
from config.settings import get_default_config
from utils.logging_config import setup_logging

def run_cli_test():
    """运行命令行测试"""
    
    print("🚀 医疗混合检索RAG系统测试")
    print("="*60)
    
    try:
        config = get_default_config()
        rag_service = MedicalRAGService(config)
        
        if not rag_service.initialize():
            print("❌ 系统初始化失败")
            return
        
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
            
            result = rag_service.search(query, return_details=True)
            
            if result.get("results"):
                print(f"✅ 找到 {len(result['results'])} 个相关结果")
                print(f"⏱️ 耗时: {result['total_time']:.2f}s")
                print(f"🔧 增强查询: {result['enhanced_query']}")
                
                for j, doc in enumerate(result["results"][:3], 1):
                    print(f"\n  {j}. {doc['title']}")
                    print(f"     相关性: {doc['relevance_score']:.3f}")
                    print(f"     摘要: {doc['abstract'][:100] if doc['abstract'] else '无摘要'}...")
            else:
                print(f"❌ 未找到相关结果")
                if "error" in result:
                    print(f"错误: {result['error']}")
        
        print(f"\n🎉 测试完成!")
        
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
                result = rag_service.search(user_query, return_details=True)
                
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
                        print(f"   📝 摘要: {doc['abstract'][:150] if doc['abstract'] else '无摘要'}...")
                        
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
        
        rag_service.cleanup()
        
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")
        import traceback
        traceback.print_exc()

def run_streamlit_app():
    """运行Streamlit应用"""
    import subprocess
    
    app_path = Path(__file__).parent / "frontend" / "streamlit_app.py"
    
    print(f"🚀 启动Streamlit应用...")
    print(f"📂 应用路径: {app_path}")
    
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", str(app_path)
    ])

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="医疗混合检索RAG系统")
    parser.add_argument(
        "--mode", 
        choices=["cli", "web"], 
        default="cli",
        help="运行模式: cli(命令行测试) 或 web(Web界面)"
    )
    
    args = parser.parse_args()
    
    setup_logging()
    
    if args.mode == "web":
        run_streamlit_app()
    else:
        run_cli_test()

if __name__ == "__main__":
    main()