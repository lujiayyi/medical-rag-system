#!/usr/bin/env python3
"""
前端组件测试脚本
"""

import sys
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

def test_imports():
    """测试所有前端组件导入"""
    try:
        print("🔄 测试前端组件导入...")
        
        from frontend.components.search_interface import SearchInterface
        print("✅ SearchInterface 导入成功")
        
        from frontend.components.results_display import ResultsDisplay
        print("✅ ResultsDisplay 导入成功")
        
        from frontend.components.config_panel import ConfigPanel
        print("✅ ConfigPanel 导入成功")
        
        from frontend.components.feedback_panel import FeedbackPanel, FeedbackAnalytics
        print("✅ FeedbackPanel 导入成功")
        
        from frontend.components.system_info import SystemInfoPanel
        print("✅ SystemInfoPanel 导入成功")
        
        print("\n✅ 所有前端组件导入测试通过！")
        return True
        
    except Exception as e:
        print(f"❌ 导入测试失败: {e}")
        return False

def test_component_creation():
    """测试组件创建"""
    try:
        print("\n🔄 测试组件创建...")
        
        from frontend.components.search_interface import SearchInterface
        from frontend.components.results_display import ResultsDisplay
        from frontend.components.config_panel import ConfigPanel
        from frontend.components.feedback_panel import FeedbackPanel, FeedbackAnalytics
        from frontend.components.system_info import SystemInfoPanel
        
        # 创建组件实例
        search_interface = SearchInterface()
        results_display = ResultsDisplay()
        config_panel = ConfigPanel()
        feedback_panel = FeedbackPanel()
        feedback_analytics = FeedbackAnalytics()
        system_info = SystemInfoPanel()
        
        print("✅ 所有组件创建成功")
        
        # 验证组件有必要的方法
        assert hasattr(search_interface, 'render'), "SearchInterface 缺少 render 方法"
        assert hasattr(results_display, 'render'), "ResultsDisplay 缺少 render 方法"
        assert hasattr(config_panel, 'render'), "ConfigPanel 缺少 render 方法"
        assert hasattr(feedback_panel, 'render'), "FeedbackPanel 缺少 render 方法"
        assert hasattr(feedback_panel, 'render_compact'), "FeedbackPanel 缺少 render_compact 方法"
        
        print("✅ 所有组件方法验证通过")
        return True
        
    except Exception as e:
        print(f"❌ 组件创建测试失败: {e}")
        return False

def test_core_services():
    """测试核心服务导入"""
    try:
        print("\n🔄 测试核心服务导入...")
        
        from core.generators.answer_generator import MedicalAnswerGenerator
        print("✅ MedicalAnswerGenerator 导入成功")
        
        from core.feedback.feedback_manager import FeedbackManager
        print("✅ FeedbackManager 导入成功")
        
        from services.rag_service import MedicalRAGService
        print("✅ MedicalRAGService 导入成功")
        
        print("\n✅ 核心服务导入测试通过！")
        return True
        
    except Exception as e:
        print(f"❌ 核心服务导入测试失败: {e}")
        return False

def check_file_structure():
    """检查文件结构"""
    print("\n🔄 检查文件结构...")
    
    required_files = [
        "frontend/streamlit_app.py",
        "frontend/components/search_interface.py", 
        "frontend/components/results_display.py",
        "frontend/components/config_panel.py",
        "frontend/components/feedback_panel.py",
        "frontend/components/system_info.py",
        "core/generators/answer_generator.py",
        "core/feedback/feedback_manager.py",
        "services/rag_service.py"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
        else:
            print(f"✅ {file_path}")
    
    if missing_files:
        print(f"\n❌ 缺少文件:")
        for file_path in missing_files:
            print(f"   - {file_path}")
        return False
    
    print("\n✅ 所有必需文件都存在！")
    return True

def main():
    """主测试函数"""
    print("=" * 50)
    print("前端系统测试")
    print("=" * 50)
    
    tests = [
        check_file_structure,
        test_imports,
        test_component_creation,
        test_core_services
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ 测试异常: {e}")
    
    print("\n" + "=" * 50)
    print(f"测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！前端系统准备就绪")
        print("\n📝 使用说明:")
        print("1. 运行: streamlit run frontend/streamlit_app.py")
        print("2. 现在支持:")
        print("   - 独立的文献检索按钮")
        print("   - 独立的AI答案生成按钮")  
        print("   - 完整的反馈收集系统")
        print("   - 现代化专业界面设计")
        return True
    else:
        print("⚠️  部分测试失败，请检查上述错误信息")
        return False

if __name__ == "__main__":
    main()