import streamlit as st
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from services.rag_service import MedicalRAGService
from config.settings import SystemConfig, SearchConfig, get_default_config
from frontend.components.search_interface import SearchInterface
from frontend.components.config_panel import ConfigPanel
from frontend.components.results_display import ResultsDisplay
from frontend.components.system_info import SystemInfoPanel
from frontend.components.feedback_panel import FeedbackPanel, FeedbackAnalytics

class MedicalRAGApp:
    """医疗RAG系统Streamlit应用"""
    
    def __init__(self):
        self.rag_service = None
        self.search_interface = SearchInterface()
        self.config_panel = ConfigPanel()
        self.results_display = ResultsDisplay()
        self.system_info = SystemInfoPanel()
        self.feedback_panel = FeedbackPanel()
        self.feedback_analytics = FeedbackAnalytics()
        
        self._setup_page()
    
    def _setup_page(self):
        """设置页面配置"""
        st.set_page_config(
            page_title="医疗智能问答系统",
            page_icon="🏥",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # 添加自定义CSS样式
        st.markdown("""
        <style>
        .main {
            padding-top: 1rem;
        }
        .stApp {
            background-color: #fafafa;
        }
        .sidebar .sidebar-content {
            background-color: #f8fafc;
        }
        .stButton > button {
            width: 100%;
            border-radius: 6px;
            border: 1px solid #e5e7eb;
            background: white;
            color: #374151;
            font-weight: 500;
        }
        .stButton > button:hover {
            background-color: #f3f4f6;
            border-color: #d1d5db;
        }
        .stButton > button[data-baseweb="button"][data-kind="primary"] {
            background-color: #3b82f6;
            border-color: #3b82f6;
            color: white;
        }
        .stButton > button[data-baseweb="button"][data-kind="primary"]:hover {
            background-color: #2563eb;
            border-color: #2563eb;
        }
        .stMetric {
            background-color: white;
            padding: 1rem;
            border-radius: 8px;
            border: 1px solid #e5e7eb;
        }
        .stExpander {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            background-color: white;
        }
        .stTextInput > div > div > input {
            border-radius: 6px;
            border: 1px solid #d1d5db;
        }
        .stTextInput > div > div > input:focus {
            border-color: #3b82f6;
            box-shadow: 0 0 0 1px #3b82f6;
        }
        </style>
        """, unsafe_allow_html=True)
        
        # 专业页面头部
        st.markdown("""
        <div style="background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%); padding: 1.5rem; border-radius: 10px; margin-bottom: 2rem;">
            <h1 style="color: white; margin: 0; font-size: 2.5rem; font-weight: 600;">医疗智能问答系统</h1>
            <p style="color: #e2e8f0; margin: 0.5rem 0 0 0; font-size: 1.1rem;">基于混合检索与AI生成的专业医学文档检索平台</p>
        </div>
        """, unsafe_allow_html=True)
    
    @st.cache_resource
    def _initialize_rag_service(_self):
        """初始化RAG服务（缓存）"""
        try:
            with st.spinner("正在初始化系统..."):
                config = get_default_config()
                service = MedicalRAGService(config)
                
                if service.initialize():
                    st.success("系统初始化成功")
                    return service
                else:
                    st.error("系统初始化失败")
                    return None
                    
        except Exception as e:
            st.error(f"初始化失败: {e}")
            return None
    
    def run(self):
        """运行应用"""
        
        self.rag_service = self._initialize_rag_service()
        
        if not self.rag_service:
            st.stop()
        
        with st.sidebar:
            st.markdown("### ⚙️ 系统配置")
            
            config_updates = self.config_panel.render(self.rag_service.config.search_config)
            
            if config_updates:
                self.rag_service.update_search_config(**config_updates)
                st.rerun()
            
            st.divider()
            
            # 反馈统计
            with st.expander("📊 反馈统计", expanded=False):
                try:
                    feedback_stats = self.rag_service.feedback_manager.get_feedback_stats()
                    self.feedback_analytics.render_stats(feedback_stats)
                except Exception as e:
                    st.error(f"无法加载反馈统计: {e}")
            
            with st.expander("ℹ️ 系统信息", expanded=False):
                self.system_info.render(self.rag_service.get_system_info())
        
        search_result = self.search_interface.render()
        
        query = search_result['query']
        search_only = search_result['search_only']
        search_with_answer = search_result['search_with_answer']
        
        if (search_only or search_with_answer) and query:
            self._perform_search(
                query, 
                generate_answer=search_with_answer,
                detailed_answer=search_result.get('generate_detailed', True),
                include_sources=search_result.get('include_sources', True),
                enable_feedback=search_result.get('enable_feedback', True)
            )
    
    def _perform_search(self, query: str, generate_answer: bool = True, 
                       detailed_answer: bool = True, include_sources: bool = True,
                       enable_feedback: bool = True):
        """执行搜索"""
        search_type = "AI智能问答" if generate_answer else "文献检索"
        
        with st.spinner(f"正在进行{search_type}: {query}"):
            try:
                result = self.rag_service.search(
                    query, 
                    return_details=True, 
                    generate_answer=generate_answer
                )
                
                if result.get("results"):
                    # 显示搜索结果
                    self.results_display.render(result, query)
                    
                    # 显示反馈系统
                    if enable_feedback:
                        self._render_feedback_section(query, result)
                    
                    # 显示操作按钮
                    self._render_action_buttons(query, result, generate_answer)
                    
                else:
                    st.warning(f"未找到与 '{query}' 相关的结果")
                    if "error" in result:
                        st.error(f"错误详情: {result['error']}")
                
            except Exception as e:
                st.error(f"搜索失败: {e}")
    
    def _render_feedback_section(self, query: str, result: Dict):
        """渲染反馈区域"""
        st.markdown("---")
        
        # 查看是否有AI答案
        answer = result.get('answer_info', {}).get('answer', '')
        
        if answer:
            # 有AI答案时显示紧凑反馈
            self.feedback_panel.render_compact(
                query=query,
                answer=answer,
                retrieved_docs=result.get('results', []),
                feedback_callback=self._handle_feedback
            )
        else:
            # 没有AI答案时显示文献反馈
            st.markdown("### 文献质量评价")
            col1, col2, col3, col4, col5 = st.columns(5)
            
            feedback_key = f"doc_feedback_{hash(query)}"
            rating = None
            
            with col1:
                if st.button("★ 1星", key=f"{feedback_key}_1"):
                    rating = 1
            with col2:
                if st.button("★★ 2星", key=f"{feedback_key}_2"):
                    rating = 2
            with col3:
                if st.button("★★★ 3星", key=f"{feedback_key}_3"):
                    rating = 3
            with col4:
                if st.button("★★★★ 4星", key=f"{feedback_key}_4"):
                    rating = 4
            with col5:
                if st.button("★★★★★ 5星", key=f"{feedback_key}_5"):
                    rating = 5
            
            if rating:
                # 处理文献反馈
                feedback_data = {
                    "query": query,
                    "answer": "仅文献检索，未生成AI答案",
                    "retrieved_docs": result.get('results', []),
                    "overall_rating": rating,
                    "feedback_type": "document_only"
                }
                
                success = self._handle_feedback(feedback_data)
                if success:
                    st.success(f"感谢您的评价！您给此次检索打了 {rating} 星")
    
    def _render_action_buttons(self, query: str, result: Dict, had_answer: bool):
        """渲染操作按钮"""
        st.markdown("---")
        st.markdown("### 相关操作")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if not had_answer:
                if st.button("🤖 生成AI答案", use_container_width=True):
                    with st.spinner("正在生成AI答案..."):
                        ai_result = self.rag_service.search(query, return_details=True, generate_answer=True)
                        if ai_result.get('answer_info'):
                            st.rerun()
        
        with col2:
            if st.button("🔄 重新搜索", use_container_width=True):
                st.session_state['search_query'] = query
                st.rerun()
        
        with col3:
            if st.button("📊 查看统计", use_container_width=True):
                # 显示详细统计
                with st.expander("搜索统计详情", expanded=True):
                    st.json({
                        "查询": query,
                        "结果数量": len(result.get('results', [])),
                        "检索时间": f"{result.get('total_time', 0):.2f}秒",
                        "有AI答案": bool(result.get('answer_info')),
                        "增强查询": result.get('enhanced_query', query)
                    })
        
        with col4:
            if st.button("📝 详细反馈", use_container_width=True):
                # 显示详细反馈面板
                answer = result.get('answer_info', {}).get('answer', '')
                self.feedback_panel.render(
                    query=query,
                    answer=answer or "仅进行了文献检索",
                    retrieved_docs=result.get('results', []),
                    feedback_callback=self._handle_feedback
                )
    
    def _handle_feedback(self, feedback_data: dict) -> bool:
        """处理用户反馈"""
        try:
            # 创建反馈条目
            feedback_entry = self.rag_service.feedback_manager.create_feedback_entry(
                query=feedback_data['query'],
                answer=feedback_data['answer'],
                retrieved_docs=feedback_data['retrieved_docs'],
                session_id=feedback_data.get('session_id')
            )
            
            # 更新反馈信息
            success = self.rag_service.feedback_manager.update_feedback(
                feedback_id=feedback_entry.id,
                user_rating=feedback_data.get('overall_rating'),
                relevance_rating=feedback_data.get('relevance_rating'),
                accuracy_rating=feedback_data.get('accuracy_rating'),
                helpful_docs=feedback_data.get('helpful_docs'),
                unhelpful_docs=feedback_data.get('unhelpful_docs'),
                user_comment=feedback_data.get('user_comment')
            )
            
            if success:
                # 保存反馈
                return self.rag_service.feedback_manager.save_feedback(feedback_entry)
            return False
            
        except Exception as e:
            st.error(f"反馈处理失败: {e}")
            return False

def main():
    """主函数"""
    app = MedicalRAGApp()
    app.run()

if __name__ == "__main__":
    main()