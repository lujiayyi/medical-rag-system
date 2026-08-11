import streamlit as st
from typing import Dict

class SystemInfoPanel:
    """系统信息面板组件"""
    
    def render(self, system_info: Dict):
        """渲染系统信息"""
        
        st.subheader("📊 系统状态")
        
        col1, col2 = st.columns(2)
        
        with col1:
            status_icon = "✅" if system_info["initialized"] else "❌"
            st.metric("系统状态", f"{status_icon} {'运行中' if system_info['initialized'] else '未初始化'}")
        
        with col2:
            st.metric("文档数量", f"{system_info['document_count']:,}")
        
        st.subheader("🔧 组件状态")
        
        components = system_info.get("components", {})
        
        for component_name, status in components.items():
            display_name = self._get_component_display_name(component_name)
            status_text = "✅ 正常" if status else "❌ 异常"
            st.write(f"**{display_name}**: {status_text}")
        
        st.subheader("💻 设备信息")
        
        device_info = system_info.get("device_info", {})
        
        st.write(f"**计算设备**: {device_info.get('device', 'unknown')}")
        
        if device_info.get('cuda_available'):
            st.write(f"**CUDA版本**: {device_info.get('cuda_version', 'unknown')}")
            st.write(f"**GPU数量**: {device_info.get('gpu_count', 0)}")
            
            if device_info.get('gpu_names'):
                st.write(f"**GPU型号**: {', '.join(device_info['gpu_names'])}")
        
        st.subheader("⚙️ 当前配置")
        
        config = system_info.get("config", {})
        
        config_display = {
            "向量权重": config.get("vector_weight", 0),
            "BM25权重": config.get("bm25_weight", 0),
            "返回结果数": config.get("top_k", 0),
            "重排序候选数": config.get("rerank_top_k", 0)
        }
        
        st.json(config_display)
    
    def _get_component_display_name(self, component_name: str) -> str:
        """获取组件显示名称"""
        name_mapping = {
            "vector_retriever": "向量检索器",
            "bm25_retriever": "BM25检索器", 
            "hybrid_retriever": "混合检索器",
            "reranker": "文档重排序器",
            "query_enhancer": "查询增强器"
        }
        
        return name_mapping.get(component_name, component_name)