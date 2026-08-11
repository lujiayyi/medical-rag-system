import streamlit as st
from typing import Dict, Optional
from config.settings import SearchConfig

class ConfigPanel:
    """配置面板组件"""
    
    def render(self, current_config: SearchConfig) -> Optional[Dict]:
        """渲染配置面板"""
        
        st.markdown("**检索权重配置**")
        
        vector_weight = st.slider(
            "向量检索权重", 
            min_value=0.0, 
            max_value=1.0, 
            value=current_config.vector_weight, 
            step=0.1,
            help="向量检索在混合检索中的权重"
        )
        
        bm25_weight = 1.0 - vector_weight
        st.write(f"BM25权重: {bm25_weight:.1f}")
        
        st.markdown("**检索参数**")
        
        top_k = st.slider(
            "返回结果数量", 
            min_value=1, 
            max_value=20, 
            value=current_config.top_k, 
            step=1,
            help="最终返回给用户的结果数量"
        )
        
        rerank_top_k = st.slider(
            "重排序候选数量", 
            min_value=max(5, top_k), 
            max_value=50, 
            value=max(current_config.rerank_top_k, top_k), 
            step=5,
            help="进入重排序阶段的候选文档数量"
        )
        
        st.markdown("**当前配置**")
        config_display = {
            "向量权重": f"{vector_weight:.1f}",
            "BM25权重": f"{bm25_weight:.1f}",
            "结果数量": top_k,
            "候选数量": rerank_top_k
        }
        st.json(config_display)
        
        config_changed = (
            vector_weight != current_config.vector_weight or
            top_k != current_config.top_k or
            rerank_top_k != current_config.rerank_top_k
        )
        
        if config_changed:
            return {
                "vector_weight": vector_weight,
                "bm25_weight": bm25_weight,
                "top_k": top_k,
                "rerank_top_k": rerank_top_k
            }
        
        return None