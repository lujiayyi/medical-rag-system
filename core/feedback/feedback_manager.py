import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from utils.logging_config import get_logger

logger = get_logger(__name__)

@dataclass
class FeedbackEntry:
    """用户反馈条目"""
    id: str
    query: str
    answer: str
    retrieved_docs: List[Dict]
    user_rating: Optional[int] = None  # 1-5星评分
    relevance_rating: Optional[int] = None  # 答案相关性评分
    accuracy_rating: Optional[int] = None  # 答案准确性评分
    helpful_docs: Optional[List[int]] = None  # 用户认为有用的文档索引
    unhelpful_docs: Optional[List[int]] = None  # 用户认为无用的文档索引
    user_comment: Optional[str] = None  # 用户评论
    timestamp: float = None
    session_id: Optional[str] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
        if self.helpful_docs is None:
            self.helpful_docs = []
        if self.unhelpful_docs is None:
            self.unhelpful_docs = []

class FeedbackManager:
    """用户反馈管理器"""
    
    def __init__(self, feedback_file: str = "data/feedback.jsonl"):
        self.feedback_file = Path(feedback_file)
        self.feedback_file.parent.mkdir(parents=True, exist_ok=True)
        
        # 确保文件存在
        if not self.feedback_file.exists():
            self.feedback_file.touch()
        
        logger.info(f"📝 反馈管理器初始化完成: {self.feedback_file}")
    
    def save_feedback(self, feedback: FeedbackEntry) -> bool:
        """保存用户反馈"""
        try:
            with open(self.feedback_file, 'a', encoding='utf-8') as f:
                json.dump(asdict(feedback), f, ensure_ascii=False)
                f.write('\n')
            
            logger.info(f"✅ 反馈已保存: {feedback.id}")
            return True
            
        except Exception as e:
            logger.error(f"❌ 反馈保存失败: {e}")
            return False
    
    def create_feedback_entry(self, 
                            query: str, 
                            answer: str, 
                            retrieved_docs: List[Dict],
                            session_id: Optional[str] = None) -> FeedbackEntry:
        """创建反馈条目"""
        feedback_id = f"fb_{int(time.time() * 1000)}"
        
        return FeedbackEntry(
            id=feedback_id,
            query=query,
            answer=answer,
            retrieved_docs=retrieved_docs,
            session_id=session_id
        )
    
    def update_feedback(self, 
                       feedback_id: str,
                       user_rating: Optional[int] = None,
                       relevance_rating: Optional[int] = None,
                       accuracy_rating: Optional[int] = None,
                       helpful_docs: Optional[List[int]] = None,
                       unhelpful_docs: Optional[List[int]] = None,
                       user_comment: Optional[str] = None) -> bool:
        """更新反馈信息"""
        try:
            # 读取所有反馈
            feedbacks = self.load_all_feedback()
            
            # 找到并更新对应的反馈
            updated = False
            for feedback_data in feedbacks:
                if feedback_data.get('id') == feedback_id:
                    if user_rating is not None:
                        feedback_data['user_rating'] = user_rating
                    if relevance_rating is not None:
                        feedback_data['relevance_rating'] = relevance_rating
                    if accuracy_rating is not None:
                        feedback_data['accuracy_rating'] = accuracy_rating
                    if helpful_docs is not None:
                        feedback_data['helpful_docs'] = helpful_docs
                    if unhelpful_docs is not None:
                        feedback_data['unhelpful_docs'] = unhelpful_docs
                    if user_comment is not None:
                        feedback_data['user_comment'] = user_comment
                    
                    updated = True
                    break
            
            if updated:
                # 重写文件
                with open(self.feedback_file, 'w', encoding='utf-8') as f:
                    for feedback_data in feedbacks:
                        json.dump(feedback_data, f, ensure_ascii=False)
                        f.write('\n')
                
                logger.info(f"✅ 反馈已更新: {feedback_id}")
                return True
            else:
                logger.warning(f"⚠️ 未找到反馈: {feedback_id}")
                return False
                
        except Exception as e:
            logger.error(f"❌ 反馈更新失败: {e}")
            return False
    
    def load_all_feedback(self) -> List[Dict]:
        """加载所有反馈"""
        feedbacks = []
        try:
            if self.feedback_file.exists():
                with open(self.feedback_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            feedbacks.append(json.loads(line.strip()))
        except Exception as e:
            logger.error(f"❌ 反馈加载失败: {e}")
        
        return feedbacks
    
    def get_feedback_stats(self) -> Dict:
        """获取反馈统计"""
        feedbacks = self.load_all_feedback()
        
        if not feedbacks:
            return {
                "total_feedbacks": 0,
                "avg_user_rating": 0,
                "avg_relevance_rating": 0,
                "avg_accuracy_rating": 0,
                "rating_distribution": {},
                "recent_feedbacks": 0
            }
        
        # 计算统计信息
        total = len(feedbacks)
        user_ratings = [f['user_rating'] for f in feedbacks if f.get('user_rating')]
        relevance_ratings = [f['relevance_rating'] for f in feedbacks if f.get('relevance_rating')]
        accuracy_ratings = [f['accuracy_rating'] for f in feedbacks if f.get('accuracy_rating')]
        
        # 最近24小时的反馈
        recent_threshold = time.time() - 86400
        recent_feedbacks = sum(1 for f in feedbacks if f.get('timestamp', 0) > recent_threshold)
        
        # 评分分布
        rating_dist = {}
        for rating in user_ratings:
            rating_dist[rating] = rating_dist.get(rating, 0) + 1
        
        return {
            "total_feedbacks": total,
            "avg_user_rating": sum(user_ratings) / len(user_ratings) if user_ratings else 0,
            "avg_relevance_rating": sum(relevance_ratings) / len(relevance_ratings) if relevance_ratings else 0,
            "avg_accuracy_rating": sum(accuracy_ratings) / len(accuracy_ratings) if accuracy_ratings else 0,
            "rating_distribution": rating_dist,
            "recent_feedbacks": recent_feedbacks,
            "feedback_rate": len(user_ratings) / total if total > 0 else 0
        }
    
    def analyze_feedback_trends(self) -> Dict:
        """分析反馈趋势"""
        feedbacks = self.load_all_feedback()
        
        if not feedbacks:
            return {"message": "暂无反馈数据"}
        
        # 分析有用/无用文档
        helpful_docs_count = {}
        unhelpful_docs_count = {}
        
        for feedback in feedbacks:
            # 统计有用文档
            for doc_idx in feedback.get('helpful_docs', []):
                if doc_idx < len(feedback.get('retrieved_docs', [])):
                    doc_title = feedback['retrieved_docs'][doc_idx].get('title', f'文档{doc_idx}')
                    helpful_docs_count[doc_title] = helpful_docs_count.get(doc_title, 0) + 1
            
            # 统计无用文档
            for doc_idx in feedback.get('unhelpful_docs', []):
                if doc_idx < len(feedback.get('retrieved_docs', [])):
                    doc_title = feedback['retrieved_docs'][doc_idx].get('title', f'文档{doc_idx}')
                    unhelpful_docs_count[doc_title] = unhelpful_docs_count.get(doc_title, 0) + 1
        
        # 获取评分较低的查询
        low_rating_queries = []
        for feedback in feedbacks:
            if feedback.get('user_rating') and feedback['user_rating'] <= 2:
                low_rating_queries.append({
                    "query": feedback['query'][:100],
                    "rating": feedback['user_rating'],
                    "comment": feedback.get('user_comment', '')
                })
        
        return {
            "most_helpful_docs": sorted(helpful_docs_count.items(), key=lambda x: x[1], reverse=True)[:10],
            "most_unhelpful_docs": sorted(unhelpful_docs_count.items(), key=lambda x: x[1], reverse=True)[:10],
            "low_rating_queries": low_rating_queries[-10:],  # 最近10个低评分查询
            "improvement_suggestions": self._generate_suggestions(feedbacks)
        }
    
    def _generate_suggestions(self, feedbacks: List[Dict]) -> List[str]:
        """生成改进建议"""
        suggestions = []
        
        # 分析评分
        user_ratings = [f['user_rating'] for f in feedbacks if f.get('user_rating')]
        if user_ratings:
            avg_rating = sum(user_ratings) / len(user_ratings)
            if avg_rating < 3:
                suggestions.append("用户整体满意度较低，需要改进答案质量")
            elif avg_rating < 4:
                suggestions.append("用户满意度一般，可以优化答案的准确性和相关性")
        
        # 分析反馈率
        feedback_rate = len(user_ratings) / len(feedbacks) if feedbacks else 0
        if feedback_rate < 0.3:
            suggestions.append("用户反馈率较低，建议优化反馈界面和流程")
        
        # 分析常见问题
        low_ratings = [f for f in feedbacks if f.get('user_rating') and f['user_rating'] <= 2]
        if len(low_ratings) / len(feedbacks) > 0.2:
            suggestions.append("低评分比例较高，建议检查检索和生成算法")
        
        return suggestions
    
    def export_feedback(self, output_file: Optional[str] = None) -> str:
        """导出反馈数据"""
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"data/feedback_export_{timestamp}.json"
        
        try:
            feedbacks = self.load_all_feedback()
            stats = self.get_feedback_stats()
            trends = self.analyze_feedback_trends()
            
            export_data = {
                "export_time": datetime.now().isoformat(),
                "statistics": stats,
                "trends": trends,
                "raw_feedback": feedbacks
            }
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"✅ 反馈数据已导出: {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"❌ 反馈导出失败: {e}")
            return ""