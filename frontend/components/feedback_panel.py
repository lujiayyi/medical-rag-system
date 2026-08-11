import streamlit as st
from typing import Dict, List, Optional, Callable
import uuid

class FeedbackPanel:
    """专业反馈收集面板"""
    
    def __init__(self):
        self.feedback_data = {}
    
    def render(self, 
               query: str, 
               answer: str, 
               retrieved_docs: List[Dict],
               feedback_callback: Optional[Callable] = None,
               session_id: Optional[str] = None) -> Dict:
        """渲染反馈面板"""
        
        feedback_key = f"feedback_{hash(query + answer)}"
        
        # 创建可折叠的反馈区域
        with st.expander("评价此次问答", expanded=False):
            st.markdown("### 请为本次问答打分")
            
            # 整体评分
            col1, col2 = st.columns(2)
            
            with col1:
                overall_rating = st.select_slider(
                    "整体满意度",
                    options=[1, 2, 3, 4, 5],
                    value=3,
                    format_func=lambda x: self._rating_text(x),
                    key=f"{feedback_key}_overall"
                )
            
            with col2:
                relevance_rating = st.select_slider(
                    "答案相关性",
                    options=[1, 2, 3, 4, 5],
                    value=3,
                    format_func=lambda x: self._rating_text(x),
                    key=f"{feedback_key}_relevance"
                )
            
            # 详细评价
            col3, col4 = st.columns(2)
            
            with col3:
                accuracy_rating = st.select_slider(
                    "专业准确性",
                    options=[1, 2, 3, 4, 5],
                    value=3,
                    format_func=lambda x: self._rating_text(x),
                    key=f"{feedback_key}_accuracy"
                )
            
            with col4:
                completeness_rating = st.select_slider(
                    "答案完整性",
                    options=[1, 2, 3, 4, 5],
                    value=3,
                    format_func=lambda x: self._rating_text(x),
                    key=f"{feedback_key}_completeness"
                )
            
            # 文档有用性评价
            if retrieved_docs:
                st.markdown("### 参考文献评价")
                st.caption("请标记对您有帮助的文献（可多选）")
                
                helpful_docs = []
                unhelpful_docs = []
                
                for i, doc in enumerate(retrieved_docs[:5]):  # 只显示前5个文档
                    doc_title = doc.get('title', f'文档 {i+1}')
                    
                    col_doc1, col_doc2, col_doc3 = st.columns([3, 1, 1])
                    
                    with col_doc1:
                        st.write(f"**{i+1}.** {doc_title[:60]}...")
                    
                    with col_doc2:
                        if st.checkbox("有用", key=f"{feedback_key}_helpful_{i}"):
                            helpful_docs.append(i)
                    
                    with col_doc3:
                        if st.checkbox("无用", key=f"{feedback_key}_unhelpful_{i}"):
                            unhelpful_docs.append(i)
            
            # 文字评论
            st.markdown("### 其他建议")
            user_comment = st.text_area(
                "请提供具体的改进建议或意见：",
                placeholder="例如：答案过于简略，希望提供更多治疗方案细节...",
                key=f"{feedback_key}_comment",
                height=80
            )
            
            # 提交按钮
            col_submit1, col_submit2, col_submit3 = st.columns([1, 1, 2])
            
            with col_submit2:
                submit_feedback = st.button(
                    "提交评价",
                    type="primary",
                    key=f"{feedback_key}_submit",
                    help="提交后将帮助我们改进系统"
                )
            
            # 处理反馈提交
            if submit_feedback:
                feedback_data = {
                    "session_id": session_id or str(uuid.uuid4()),
                    "query": query,
                    "answer": answer,
                    "retrieved_docs": retrieved_docs,
                    "overall_rating": overall_rating,
                    "relevance_rating": relevance_rating,
                    "accuracy_rating": accuracy_rating,
                    "completeness_rating": completeness_rating,
                    "helpful_docs": helpful_docs if 'helpful_docs' in locals() else [],
                    "unhelpful_docs": unhelpful_docs if 'unhelpful_docs' in locals() else [],
                    "user_comment": user_comment.strip() if user_comment else None
                }
                
                # 调用回调函数
                if feedback_callback:
                    success = feedback_callback(feedback_data)
                    if success:
                        st.success("感谢您的评价！您的反馈将帮助我们持续改进。")
                        st.balloons()
                    else:
                        st.error("反馈提交失败，请稍后重试。")
                else:
                    st.info("反馈已收集，等待处理。")
                
                return feedback_data
            
        return {}
    
    def _rating_text(self, rating: int) -> str:
        """评分文字描述"""
        rating_map = {
            1: "很差",
            2: "较差", 
            3: "一般",
            4: "良好",
            5: "优秀"
        }
        return f"{rating} - {rating_map[rating]}"
    
    def render_compact(self, 
                      query: str,
                      answer: str, 
                      retrieved_docs: List[Dict],
                      feedback_callback: Optional[Callable] = None) -> Dict:
        """渲染紧凑版反馈"""
        
        feedback_key = f"compact_feedback_{hash(query + answer)}"
        
        st.markdown("---")
        st.markdown("**快速评价：** 此次回答是否对您有帮助？")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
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
        
        # 详细评价按钮
        st.markdown("")
        col_detail1, col_detail2, col_detail3 = st.columns([1, 1, 1])
        with col_detail2:
            if st.button("详细评价", key=f"{feedback_key}_detail", use_container_width=True):
                st.session_state[f'show_detailed_feedback_{feedback_key}'] = True
        
        # 如果用户点击了评分
        if rating:
            feedback_data = {
                "query": query,
                "answer": answer,
                "retrieved_docs": retrieved_docs,
                "overall_rating": rating,
                "feedback_type": "quick"
            }
            
            if feedback_callback:
                success = feedback_callback(feedback_data)
                if success:
                    st.success("感谢您的快速评价！")
                else:
                    st.error("评价提交失败。")
            
            return feedback_data
        
        # 显示详细反馈面板
        if st.session_state.get(f'show_detailed_feedback_{feedback_key}', False):
            return self.render(query, answer, retrieved_docs, feedback_callback)
        
        return {}

class FeedbackAnalytics:
    """反馈分析组件"""
    
    def render_stats(self, feedback_stats: Dict):
        """渲染反馈统计"""
        st.subheader("用户反馈统计")
        
        if feedback_stats["total_feedbacks"] == 0:
            st.info("暂无用户反馈数据")
            return
        
        # 主要指标
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "总反馈数",
                feedback_stats["total_feedbacks"],
                delta=feedback_stats.get("recent_feedbacks", 0),
                delta_color="normal"
            )
        
        with col2:
            avg_rating = feedback_stats["avg_user_rating"]
            st.metric(
                "平均评分",
                f"{avg_rating:.1f}/5.0",
                delta=f"{avg_rating-3:.1f}" if avg_rating else None,
                delta_color="normal" if avg_rating >= 3 else "inverse"
            )
        
        with col3:
            st.metric(
                "相关性评分",
                f"{feedback_stats['avg_relevance_rating']:.1f}/5.0"
            )
        
        with col4:
            feedback_rate = feedback_stats.get("feedback_rate", 0)
            st.metric(
                "反馈率",
                f"{feedback_rate:.1%}"
            )
        
        # 评分分布
        if feedback_stats.get("rating_distribution"):
            st.subheader("评分分布")
            
            rating_data = feedback_stats["rating_distribution"]
            ratings = list(range(1, 6))
            counts = [rating_data.get(r, 0) for r in ratings]
            
            import pandas as pd
            df = pd.DataFrame({
                "评分": [f"{r}星" for r in ratings],
                "数量": counts
            })
            
            st.bar_chart(df.set_index("评分"))
    
    def render_trends(self, trends_data: Dict):
        """渲染趋势分析"""
        st.subheader("反馈趋势分析")
        
        if not trends_data or trends_data.get("message"):
            st.info("暂无足够的数据进行趋势分析")
            return
        
        # 最有用的文档
        if trends_data.get("most_helpful_docs"):
            st.markdown("#### 最受用户认可的文献")
            for i, (doc_title, count) in enumerate(trends_data["most_helpful_docs"][:5], 1):
                st.write(f"{i}. **{doc_title}** - 被标记有用 {count} 次")
        
        # 改进建议
        if trends_data.get("improvement_suggestions"):
            st.markdown("#### 系统改进建议")
            for suggestion in trends_data["improvement_suggestions"]:
                st.warning(f"💡 {suggestion}")
        
        # 低评分查询（管理员可见）
        if trends_data.get("low_rating_queries") and st.checkbox("显示问题查询（管理员）"):
            st.markdown("#### 需要改进的查询")
            for query_info in trends_data["low_rating_queries"][-3:]:
                with st.expander(f"评分 {query_info['rating']}/5 - {query_info['query'][:50]}..."):
                    st.write(f"**查询**: {query_info['query']}")
                    if query_info.get('comment'):
                        st.write(f"**用户反馈**: {query_info['comment']}")