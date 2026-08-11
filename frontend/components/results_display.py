import streamlit as st
from typing import Dict

class ResultsDisplay:
    """结果显示组件"""
    
    def render(self, result: Dict, query: str):
        """渲染搜索结果"""
        
        # 结果概览
        st.markdown(f"""
        <div style="background: #ecfdf5; border: 1px solid #10b981; border-radius: 6px; padding: 1rem; margin-bottom: 1rem;">
            <div style="color: #047857; font-weight: 600;">✓ 检索完成</div>
            <div style="color: #065f46;">共找到 {len(result['results'])} 篇相关医学文献</div>
        </div>
        """, unsafe_allow_html=True)
        
        # 显示AI生成的答案（如果有的话）
        if result.get('answer_info'):
            self._render_ai_answer(result['answer_info'], query)
        
        self._render_search_details(result)
        
        st.markdown("""
        <div style="border-bottom: 2px solid #e5e7eb; padding-bottom: 0.5rem; margin-bottom: 1.5rem;">
            <h2 style="margin: 0; color: #1f2937;">📜 检索结果</h2>
        </div>
        """, unsafe_allow_html=True)
        
        for i, doc in enumerate(result["results"], 1):
            self._render_document(doc, i)
            
            if i < len(result["results"]):
                st.divider()
    
    def _render_search_details(self, result: Dict):
        """渲染搜索详情"""
        with st.expander("搜索详情", expanded=False):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("耗时", f"{result['total_time']:.2f}s")
            
            with col2:
                st.metric("向量权重", f"{result['config']['vector_weight']:.1f}")
            
            with col3:
                st.metric("BM25权重", f"{result['config']['bm25_weight']:.1f}")
            
            if result['enhanced_query'] != result['query']:
                st.info(f"**查询增强**: {result['enhanced_query']}")
    
    def _render_document(self, doc: Dict, index: int):
        """渲染单个文档"""
        # 使用卡片式设计
        score = doc['relevance_score']
        score_color = self._get_score_color(score)
        
        st.markdown(f"""
        <div style="background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 1.5rem; margin-bottom: 1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                <h4 style="margin: 0; color: #1f2937; font-size: 1.1rem;">{index}. {doc['title']}</h4>
                <div style="background: {score_color}; color: white; padding: 0.25rem 0.75rem; border-radius: 20px; font-size: 0.8rem; font-weight: 600;">
                    相关性: {score:.3f}
                </div>
            </div>
        """, unsafe_allow_html=True)
            
        # 摘要内容
        if doc.get('abstract'):
            st.markdown(f"""
            <div style="color: #4b5563; line-height: 1.6; margin-bottom: 1rem;">
                <strong style="color: #374151;">摘要:</strong> {doc['abstract']}
            </div>
            """, unsafe_allow_html=True)
        
        # 完整内容
        if doc.get('content'):
            with st.expander("查看完整文献内容", expanded=False):
                st.markdown(f"""
                <div style="background: #f9fafb; padding: 1rem; border-radius: 6px; line-height: 1.6;">
                    {doc['content']}
                </div>
                """, unsafe_allow_html=True)
        
        # 医学相关性
        if doc.get('medical_relevance', 0) > 0:
            st.caption(f"🩺 医学相关性: {doc['medical_relevance']:.3f}")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _get_score_color(self, score: float) -> str:
        """根据分数获取颜色"""
        if score > 0.7:
            return "#10b981"  # green-500
        elif score > 0.4:
            return "#f59e0b"  # amber-500
        else:
            return "#ef4444"  # red-500
    
    def _render_ai_answer(self, answer_info: Dict, query: str):
        """渲染AI生成的答案"""
        # 专业答案头部
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 1.5rem; border-radius: 10px; margin-bottom: 1.5rem;">
            <h2 style="margin: 0; font-size: 1.5rem;">🤖 AI 智能分析</h2>
            <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">基于相关文献的专业医学回答</p>
        </div>
        """, unsafe_allow_html=True)
        
        # 答案内容
        with st.container():
            # 问题和答案显示
            answer_text = answer_info.get('answer', '暂无答案')
            
            st.markdown("""
            <div style="background: #f8fafc; padding: 1rem; border-radius: 8px; border-left: 4px solid #3b82f6; margin-bottom: 1rem;">
                <div style="font-weight: 600; color: #1e40af; margin-bottom: 0.5rem;">问题:</div>
                <div style="color: #374151;">{}</div>
            </div>
            """.format(query), unsafe_allow_html=True)
            
            st.markdown("""
            <div style="background: #fefefe; padding: 1.5rem; border-radius: 8px; border: 1px solid #e5e7eb; margin-bottom: 1rem;">
                <div style="font-weight: 600; color: #059669; margin-bottom: 1rem;">专业回答:</div>
                <div style="line-height: 1.6; color: #374151;">{}</div>
            </div>
            """.format(answer_text), unsafe_allow_html=True)
            
            # 答案质量信息
            col1, col2, col3 = st.columns(3)
            
            with col1:
                confidence = answer_info.get('confidence', 0)
                confidence_color = self._get_confidence_color(confidence)
                st.markdown(
                    f"**可信度**: <span style='color: {confidence_color}'>{confidence:.2f}</span>",
                    unsafe_allow_html=True
                )
            
            with col2:
                sources_used = answer_info.get('sources_used', 0)
                st.metric("参考文献数", sources_used)
            
            with col3:
                generation_method = answer_info.get('generation_method', 'unknown')
                method_display = "AI生成" if generation_method == "llm" else "摘要生成"
                st.metric("生成方式", method_display)
        
        # 添加专业声明
        st.markdown("""
        <div style="background: #fef3c7; border: 1px solid #f59e0b; border-radius: 6px; padding: 0.75rem; margin-top: 1rem;">
            <div style="color: #92400e; font-size: 0.9rem;">
                <strong>ℹ️ 医学声明:</strong> 此回答仅供参考，不能替代专业医学诊断。如有疑问，请咨询专业医师。
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
    
    def _get_confidence_color(self, confidence: float) -> str:
        """根据可信度获取颜色"""
        if confidence > 0.8:
            return "green"
        elif confidence > 0.6:
            return "orange"
        else:
            return "red"