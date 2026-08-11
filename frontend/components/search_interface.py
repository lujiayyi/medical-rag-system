import streamlit as st
from typing import Dict

class SearchInterface:
    """搜索界面组件"""
    
    def __init__(self):
        self.example_queries = [
            "急性白血病的诊断标准",
            "骨髓移植术后护理要点", 
            "化疗药物副作用管理",
            "血小板减少症治疗方案",
            "白血病患者营养指导",
            "慢性粒细胞白血病治疗指南"
        ]
    
    def render(self) -> Dict[str, any]:
        """渲染搜索界面"""
        # 专业搜索区域
        st.markdown("""
        <div style="background: #f8fafc; padding: 1.5rem; border-radius: 8px; border-left: 4px solid #3b82f6; margin-bottom: 1.5rem;">
            <h3 style="margin: 0 0 1rem 0; color: #1e40af;">智能医学问答系统</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # 输入区域
        query = st.text_input(
            "请输入您的医学问题",
            placeholder="例如: 急性白血病的诊断标准和治疗方案",
            key="search_query",
            help="请尽量描述具体的医学问题，以获得更准确的答案"
        )
        
        # 功能按钮区域
        col1, col2, col3 = st.columns([1, 1, 1])
        
        search_only = False
        search_with_answer = False
        
        with col1:
            search_only = st.button(
                "📚 仅检索文献", 
                help="只检索相关文献，不生成AI答案",
                use_container_width=True
            )
        
        with col2:
            search_with_answer = st.button(
                "🤖 检索+AI答案", 
                type="primary",
                help="检索文献并生成AI智能答案",
                use_container_width=True
            )
        
        with col3:
            # 高级选项
            with st.popover("⚙️ 高级选项"):
                st.markdown("**答案生成设置**")
                
                generate_detailed = st.checkbox(
                    "生成详细答案", 
                    value=True,
                    help="生成更详细的AI答案"
                )
                
                include_sources = st.checkbox(
                    "显示参考来源", 
                    value=True,
                    help="在答案中显示参考文献来源"
                )
                
                enable_feedback = st.checkbox(
                    "启用反馈系统", 
                    value=True,
                    help="允许用户对答案进行评价和反馈"
                )
        
        self._render_examples()
        
        # 处理示例查询
        example_query = st.session_state.get('selected_example', None)
        if example_query:
            query = example_query
            search_with_answer = True  # 示例查询默认生成答案
            del st.session_state['selected_example']
        
        return {
            'query': query,
            'search_only': search_only,
            'search_with_answer': search_with_answer,
            'generate_detailed': generate_detailed if 'generate_detailed' in locals() else True,
            'include_sources': include_sources if 'include_sources' in locals() else True,
            'enable_feedback': enable_feedback if 'enable_feedback' in locals() else True
        }
    
    def _render_examples(self):
        """渲染示例查询"""
        st.markdown("#### 常见医学问题示例")
        st.caption("点击下方问题快速开始检索")
        
        # 使用卡片式布局
        cols = st.columns(3)  # 改为3列显示
        
        for i, example_query in enumerate(self.example_queries):
            with cols[i % 3]:
                # 使用更好看的按钮样式
                if st.button(
                    example_query, 
                    key=f"example_{i}",
                    help=f"点击检索: {example_query}",
                    use_container_width=True
                ):
                    st.session_state['selected_example'] = example_query
                    st.rerun()