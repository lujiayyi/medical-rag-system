import json
import re
import os
import hashlib
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict, Counter
import numpy as np
from datetime import datetime
import logging
from tqdm import tqdm
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class AdvancedJSONCleaner:
    """高级医学JSON数据清洗器"""
    
    def __init__(self, input_file: str, output_dir: str = "./data/cleaned"):
        self.input_file = Path(input_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 统计信息
        self.stats = {
            "original_count": 0,
            "duplicate_removed": 0,
            "low_quality_removed": 0,
            "short_content_removed": 0,
            "non_medical_removed": 0,
            "final_count": 0,
            "medical_relevance_improved": 0
        }
        
        # 医学关键词库
        self.medical_keywords = self._load_medical_keywords()
        self.non_medical_patterns = self._load_non_medical_patterns()
        
    def _load_medical_keywords(self) -> Set[str]:
        """加载医学关键词库"""
        keywords = {
            # 血液疾病
            "白血病", "急性白血病", "慢性白血病", "急性淋巴细胞白血病", "急性髓系白血病",
            "慢性粒细胞白血病", "慢性淋巴细胞白血病", "骨髓增生异常综合征", "再生障碍性贫血",
            "淋巴瘤", "霍奇金淋巴瘤", "非霍奇金淋巴瘤", "多发性骨髓瘤", "MDS", "ALL", "AML", "CML", "CLL",
            "M1", "M2", "M3", "M4", "M5", "M6", "M7", "急非淋", "急淋", "慢粒", "慢淋",
            
            # 治疗方案
            "化疗", "放疗", "免疫治疗", "靶向治疗", "造血干细胞移植", "骨髓移植", "自体移植", "异基因移植",
            "诱导化疗", "巩固化疗", "维持治疗", "支持治疗", "姑息治疗", "DA方案", "HA方案", "MA方案",
            "CHOP方案", "R-CHOP方案", "超CVAD方案", "FLAG方案", "CAG方案",
            
            # 药物名称
            "阿糖胞苷", "柔红霉素", "米托蒽醌", "伊达比星", "高三尖杉酯碱", "甲氨蝶呤", "环磷酰胺",
            "长春新碱", "泼尼松", "地塞米松", "伊马替尼", "达沙替尼", "尼洛替尼", "博舒替尼",
            "利妥昔单抗", "阿仑珠单抗", "硼替佐米", "来那度胺", "沙利度胺", "维A酸", "砷剂",
            "羟基脲", "干扰素", "白介素", "粒细胞刺激因子", "促红细胞生成素",
            
            # 检查项目
            "血常规", "骨髓穿刺", "骨髓活检", "流式细胞术", "染色体检查", "分子生物学检测",
            "免疫组化", "FISH", "PCR", "基因突变检测", "融合基因检测", "腰椎穿刺", "脑脊液检查",
            "CT", "MRI", "PET-CT", "B超", "心电图", "肺功能", "肝功能", "肾功能",
            
            # 症状体征
            "发热", "贫血", "出血", "感染", "乏力", "消瘦", "淋巴结肿大", "肝脾肿大",
            "骨痛", "皮疹", "牙龈出血", "鼻出血", "月经过多", "紫癜", "瘀斑", "头痛", "恶心", "呕吐",
            "腹痛", "腹泻", "便血", "咳嗽", "胸痛", "呼吸困难", "心悸", "水肿",
            
            # 实验室指标
            "白细胞", "红细胞", "血小板", "血红蛋白", "血细胞比容", "网织红细胞",
            "中性粒细胞", "淋巴细胞", "单核细胞", "嗜酸性粒细胞", "嗜碱性粒细胞",
            "原始细胞", "幼稚细胞", "异型细胞", "WBC", "RBC", "PLT", "HGB", "HCT",
            "乳酸脱氢酶", "β2微球蛋白", "铁蛋白", "叶酸", "维生素B12", "EPO", "TPO",
            
            # 医学术语
            "缓解", "复发", "耐药", "预后", "生存率", "无病生存", "总生存", "完全缓解", "部分缓解",
            "疾病进展", "微小残留病", "移植物抗宿主病", "排异反应", "并发症", "感染", "出血", "CR", "PR", "PD", "SD",
            "骨髓抑制", "粒细胞缺乏", "血小板减少", "中性粒细胞减少", "免疫抑制",
            
            # 医疗机构和人员
            "医生", "医师", "护士", "专家", "教授", "主任", "科室", "血液科", "肿瘤科", "儿科",
            "医院", "门诊", "住院", "病房", "ICU", "无菌室", "层流病房", "移植中心", "血液病中心"
        }
        return keywords
    
    def _load_non_medical_patterns(self) -> List[str]:
        """加载非医学内容模式"""
        patterns = [
            r"点击.*?关注",
            r"分享.*?朋友圈", 
            r"阅读原文",
            r"查看.*?历史消息",
            r"微信.*?公众号",
            r"扫描.*?二维码",
            r"长按.*?识别",
            r"转发.*?收藏",
            r"点赞.*?在看",
            r"来源[:：].*",
            r"编辑[:：].*",
            r"作者[:：].*",
            r"声明[:：].*",
            r"免责.*?声明",
            r"版权.*?所有",
            r"广告.*?推广",
            r"商务.*?合作",
            r"联系.*?我们",
            r"官方.*?网站",
            r"下载.*?APP",
            r"注册.*?登录",
            r"更多.*?精彩",
            r"敬请.*?期待",
            r"持续.*?关注",
            r"★.*?点击.*?按键",
            r"关注本公众号",
            r"添加朋友",
            r"搜索.*?baixuebingcn",
            r"人形图标",
            r"右上角.*?按键",
            r"传递正能量",
            r"予人玫瑰.*?手有余香"
        ]
        return patterns

    def analyze_data_structure(self, sample_size: int = 1000) -> Dict:
        """分析JSON数据结构"""
        logging.info("🔍 分析数据结构...")
        
        with open(self.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        total_count = len(data)
        sample_data = data[:min(sample_size, total_count)]
        
        analysis = {
            "total_records": total_count,
            "sample_size": len(sample_data),
            "field_analysis": defaultdict(lambda: {"count": 0, "empty_count": 0, "avg_length": 0, "lengths": []}),
            "data_quality": {
                "empty_content": 0,
                "short_content": 0,
                "duplicate_ids": 0,
                "missing_fields": 0
            }
        }
        
        seen_ids = set()
        
        for item in tqdm(sample_data, desc="分析样本数据"):
            # 字段分析
            for field in ["id", "title", "abstract", "content", "chunk_index", "total_chunks"]:
                if field in item:
                    analysis["field_analysis"][field]["count"] += 1
                    value = str(item[field]) if item[field] is not None else ""
                    if not value.strip():
                        analysis["field_analysis"][field]["empty_count"] += 1
                    else:
                        length = len(value)
                        analysis["field_analysis"][field]["lengths"].append(length)
            
            # 数据质量检查
            content = item.get('content', '')
            if not content or not content.strip():
                analysis["data_quality"]["empty_content"] += 1
            elif len(content.strip()) < 50:
                analysis["data_quality"]["short_content"] += 1
            
            # ID重复检查
            item_id = item.get('id', '')
            if item_id in seen_ids:
                analysis["data_quality"]["duplicate_ids"] += 1
            seen_ids.add(item_id)
            
            # 缺失字段检查
            required_fields = ["id", "title", "abstract", "content"]
            missing = sum(1 for field in required_fields if field not in item or not item[field])
            if missing > 0:
                analysis["data_quality"]["missing_fields"] += 1
        
        # 计算平均长度
        for field_data in analysis["field_analysis"].values():
            if field_data["lengths"]:
                field_data["avg_length"] = np.mean(field_data["lengths"])
                field_data["median_length"] = np.median(field_data["lengths"])
                field_data["max_length"] = max(field_data["lengths"])
                field_data["min_length"] = min(field_data["lengths"])
        
        return analysis

    def deep_content_analysis(self, sample_size: int = 5000) -> Dict:
        """深度内容分析"""
        logging.info("📊 开始深度内容分析...")
        
        with open(self.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        sample_data = data[:min(sample_size, len(data))]
        
        analysis = {
            "medical_relevance_scores": [],
            "content_quality_scores": [],
            "duplicate_candidates": [],
            "low_quality_items": [],
            "non_medical_items": [],
            "medical_entity_coverage": defaultdict(int),
            "word_frequency": Counter(),
            "content_length_distribution": [],
            "title_abstract_consistency": []
        }
        
        content_hashes = defaultdict(list)
        
        for i, item in enumerate(tqdm(sample_data, desc="深度分析内容")):
            content = item.get('content', '')
            title = item.get('title', '')
            abstract = item.get('abstract', '')
            
            # 医学相关性评分
            medical_score = self._calculate_medical_relevance(content)
            analysis["medical_relevance_scores"].append(medical_score)
            
            # 内容质量评分
            quality_score = self._calculate_content_quality(content, title, abstract)
            analysis["content_quality_scores"].append(quality_score)
            
            # 重复检测
            content_hash = self._get_content_hash(content)
            content_hashes[content_hash].append(i)
            
            # 低质量内容检测
            if quality_score < 0.3:
                analysis["low_quality_items"].append(i)
            
            # 非医学内容检测
            if medical_score < 0.2:
                analysis["non_medical_items"].append(i)
            
            # 医学实体统计
            for keyword in self.medical_keywords:
                if keyword in content.lower():
                    analysis["medical_entity_coverage"][keyword] += 1
            
            # 词频统计
            words = jieba.lcut(content)
            analysis["word_frequency"].update(words)
            
            # 内容长度分布
            analysis["content_length_distribution"].append(len(content))
            
            # 标题-摘要一致性
            consistency = self._calculate_title_abstract_consistency(title, abstract, content)
            analysis["title_abstract_consistency"].append(consistency)
        
        # 识别重复内容
        for content_hash, indices in content_hashes.items():
            if len(indices) > 1:
                analysis["duplicate_candidates"].extend(indices[1:])  # 保留第一个，标记其余为重复
        
        return analysis

    def _calculate_medical_relevance(self, content: str) -> float:
        """计算医学相关性分数"""
        if not content:
            return 0.0
        
        content_lower = content.lower()
        total_chars = len(content)
        
        # 医学关键词覆盖度
        medical_keywords_found = [kw for kw in self.medical_keywords if kw in content_lower]
        keyword_score = min(len(medical_keywords_found) / 15, 1.0)  # 最多15个关键词满分
        
        # 非医学内容惩罚
        non_medical_penalty = 0
        for pattern in self.non_medical_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            non_medical_penalty += len(matches) * 0.05
        
        # 医学术语密度
        medical_char_count = sum(len(kw) for kw in medical_keywords_found)
        density_score = min(medical_char_count / total_chars * 20, 1.0) if total_chars > 0 else 0
        
        # 专业术语复杂度
        complex_terms = ['骨髓移植', '造血干细胞', '免疫分型', '分子生物学', '染色体检查', '流式细胞术']
        complexity_score = min(sum(1 for term in complex_terms if term in content_lower) / 6, 1.0)
        
        # 综合评分
        final_score = max(0, (keyword_score * 0.4 + density_score * 0.3 + complexity_score * 0.3) - non_medical_penalty)
        return final_score

    def _calculate_content_quality(self, content: str, title: str, abstract: str) -> float:
        """计算内容质量分数"""
        if not content:
            return 0.0
        
        quality_score = 0.0
        
        # 长度适中性 (0-1分)
        content_len = len(content)
        if 100 <= content_len <= 2000:
            length_score = 1.0
        elif content_len < 50:
            length_score = 0.0
        elif content_len < 100:
            length_score = content_len / 100
        else:
            length_score = max(0.5, 1.0 - (content_len - 2000) / 5000)
        
        quality_score += length_score * 0.2
        
        # 内容完整性 (0-1分)
        sentences = [s.strip() for s in content.split('。') if s.strip()]
        if len(sentences) >= 3:
            completeness_score = 1.0
        else:
            completeness_score = len(sentences) / 3
        
        quality_score += completeness_score * 0.2
        
        # 信息密度 (0-1分)
        unique_words = len(set(jieba.lcut(content)))
        total_words = len(jieba.lcut(content))
        info_density = unique_words / total_words if total_words > 0 else 0
        density_score = min(info_density * 2, 1.0)  # 词汇多样性
        
        quality_score += density_score * 0.2
        
        # 结构化程度 (0-1分)
        structure_indicators = ['：', '、', '。', '，', '；']
        structure_score = min(sum(content.count(ind) for ind in structure_indicators) / 20, 1.0)
        
        quality_score += structure_score * 0.2
        
        # 标题-内容一致性 (0-1分)
        consistency_score = self._calculate_title_content_consistency(title, content)
        quality_score += consistency_score * 0.2
        
        return quality_score

    def _calculate_title_content_consistency(self, title: str, content: str) -> float:
        """计算标题与内容的一致性"""
        if not title or not content:
            return 0.0
        
        title_words = set(jieba.lcut(title.lower()))
        content_words = set(jieba.lcut(content.lower()))
        
        if not title_words:
            return 0.0
        
        # 计算标题词汇在内容中的覆盖率
        overlap = len(title_words.intersection(content_words))
        consistency = overlap / len(title_words)
        
        return min(consistency, 1.0)

    def _calculate_title_abstract_consistency(self, title: str, abstract: str, content: str) -> float:
        """计算标题、摘要、内容的一致性"""
        if not all([title, abstract, content]):
            return 0.0
        
        title_words = set(jieba.lcut(title.lower()))
        abstract_words = set(jieba.lcut(abstract.lower()))
        content_words = set(jieba.lcut(content.lower()))
        
        # 三者的交集
        common_words = title_words.intersection(abstract_words).intersection(content_words)
        
        # 计算一致性分数
        if title_words:
            title_consistency = len(common_words) / len(title_words)
        else:
            title_consistency = 0
        
        if abstract_words:
            abstract_consistency = len(common_words) / len(abstract_words)
        else:
            abstract_consistency = 0
        
        return (title_consistency + abstract_consistency) / 2

    def _get_content_hash(self, content: str) -> str:
        """获取内容哈希值"""
        # 标准化内容
        normalized = re.sub(r'\s+', ' ', content.lower().strip())
        return hashlib.md5(normalized.encode()).hexdigest()

    def clean_and_enhance_data(self, 
                              min_medical_relevance: float = 0.3,
                              min_content_quality: float = 0.3,
                              min_content_length: int = 50,
                              remove_duplicates: bool = True) -> List[Dict]:
        """清洗和增强数据"""
        
        logging.info("🧹 开始数据清洗和增强...")
        
        # 加载数据
        with open(self.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.stats["original_count"] = len(data)
        logging.info(f"原始数据量: {len(data)} 条")
        
        cleaned_data = []
        seen_hashes = set()
        
        for i, item in enumerate(tqdm(data, desc="清洗数据")):
            content = item.get('content', '')
            title = item.get('title', '')
            abstract = item.get('abstract', '')
            
            # 1. 基本质量过滤
            if len(content.strip()) < min_content_length:
                self.stats["short_content_removed"] += 1
                continue
            
            # 2. 医学相关性过滤
            medical_score = self._calculate_medical_relevance(content)
            if medical_score < min_medical_relevance:
                self.stats["non_medical_removed"] += 1
                continue
            
            # 3. 内容质量过滤
            quality_score = self._calculate_content_quality(content, title, abstract)
            if quality_score < min_content_quality:
                self.stats["low_quality_removed"] += 1
                continue
            
            # 4. 重复内容过滤
            if remove_duplicates:
                content_hash = self._get_content_hash(content)
                if content_hash in seen_hashes:
                    self.stats["duplicate_removed"] += 1
                    continue
                seen_hashes.add(content_hash)
            
            # 5. 内容增强
            enhanced_item = self._enhance_item(item, medical_score, quality_score)
            cleaned_data.append(enhanced_item)
        
        self.stats["final_count"] = len(cleaned_data)
        
        logging.info(f"清洗完成:")
        logging.info(f"  - 原始数据: {self.stats['original_count']} 条")
        logging.info(f"  - 移除短内容: {self.stats['short_content_removed']} 条")
        logging.info(f"  - 移除非医学内容: {self.stats['non_medical_removed']} 条")
        logging.info(f"  - 移除低质量内容: {self.stats['low_quality_removed']} 条")
        logging.info(f"  - 移除重复内容: {self.stats['duplicate_removed']} 条")
        logging.info(f"  - 最终数据: {self.stats['final_count']} 条")
        
        return cleaned_data

    def _enhance_item(self, item: Dict, medical_score: float, quality_score: float) -> Dict:
        """增强单个数据项"""
        enhanced = item.copy()
        
        # 清理内容
        content = enhanced.get('content', '')
        title = enhanced.get('title', '')
        abstract = enhanced.get('abstract', '')
        
        # 清理非医学内容
        cleaned_content = self._clean_non_medical_content(content)
        cleaned_title = self._clean_non_medical_content(title)
        cleaned_abstract = self._clean_non_medical_content(abstract)
        
        # 更新清理后的内容
        enhanced['content'] = cleaned_content
        enhanced['title'] = cleaned_title
        enhanced['abstract'] = cleaned_abstract
        
        # 添加质量分数
        enhanced['medical_relevance_score'] = round(medical_score, 3)
        enhanced['content_quality_score'] = round(quality_score, 3)
        
        # 提取医学实体
        medical_entities = self._extract_medical_entities(cleaned_content)
        enhanced['medical_entities'] = medical_entities
        
        # 添加处理时间戳
        enhanced['cleaned_at'] = datetime.now().isoformat()
        
        return enhanced

    def _clean_non_medical_content(self, text: str) -> str:
        """清理非医学内容"""
        if not text:
            return text
        
        cleaned = text
        
        # 移除非医学模式
        for pattern in self.non_medical_patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # 清理多余的空白字符
        cleaned = re.sub(r'\s+', ' ', cleaned)
        cleaned = re.sub(r'\n\s*\n+', '\n\n', cleaned)
        
        return cleaned.strip()

    def _extract_medical_entities(self, content: str) -> Dict[str, List[str]]:
        """提取医学实体"""
        entities = {
            "diseases": [],
            "treatments": [],
            "drugs": [],
            "symptoms": [],
            "examinations": []
        }
        
        content_lower = content.lower()
        
        # 疾病实体
        disease_keywords = ["白血病", "淋巴瘤", "骨髓瘤", "贫血", "M1", "M2", "M3", "M4", "M5", "ALL", "AML", "CML", "CLL"]
        for keyword in disease_keywords:
            if keyword in content_lower:
                entities["diseases"].append(keyword)
        
        # 治疗实体
        treatment_keywords = ["化疗", "放疗", "移植", "手术", "免疫治疗", "靶向治疗"]
        for keyword in treatment_keywords:
            if keyword in content_lower:
                entities["treatments"].append(keyword)
        
        # 药物实体
        drug_keywords = ["阿糖胞苷", "柔红霉素", "伊马替尼", "达沙替尼", "利妥昔单抗"]
        for keyword in drug_keywords:
            if keyword in content_lower:
                entities["drugs"].append(keyword)
        
        # 症状实体
        symptom_keywords = ["发热", "贫血", "出血", "感染", "乏力", "淋巴结肿大"]
        for keyword in symptom_keywords:
            if keyword in content_lower:
                entities["symptoms"].append(keyword)
        
        # 检查实体
        exam_keywords = ["血常规", "骨髓穿刺", "CT", "MRI", "流式细胞术"]
        for keyword in exam_keywords:
            if keyword in content_lower:
                entities["examinations"].append(keyword)
        
        return entities

    def save_cleaned_data(self, cleaned_data: List[Dict], output_filename: str = "cleaned_data.json"):
        """保存清洗后的数据"""
        output_path = self.output_dir / output_filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
        
        # 保存统计信息
        stats_path = self.output_dir / "cleaning_stats.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, ensure_ascii=False, indent=2)
        
        logging.info(f"✅ 清洗后数据已保存到: {output_path}")
        logging.info(f"📊 清洗统计已保存到: {stats_path}")
        
        return output_path

    def run_full_cleaning_pipeline(self):
        """运行完整的清洗流程"""
        logging.info("🚀 开始完整的数据清洗流程...")
        
        # 1. 数据结构分析
        structure_analysis = self.analyze_data_structure()
        print("\n📋 数据结构分析:")
        print(f"  总记录数: {structure_analysis['total_records']}")
        print(f"  空内容: {structure_analysis['data_quality']['empty_content']}")
        print(f"  短内容: {structure_analysis['data_quality']['short_content']}")
        print(f"  重复ID: {structure_analysis['data_quality']['duplicate_ids']}")
        
        # 2. 深度内容分析
        content_analysis = self.deep_content_analysis()
        medical_scores = content_analysis['medical_relevance_scores']
        quality_scores = content_analysis['content_quality_scores']
        
        print(f"\n🔬 内容质量分析:")
        print(f"  平均医学相关性: {np.mean(medical_scores):.3f}")
        print(f"  平均内容质量: {np.mean(quality_scores):.3f}")
        print(f"  低质量项目: {len(content_analysis['low_quality_items'])}")
        print(f"  非医学项目: {len(content_analysis['non_medical_items'])}")
        print(f"  重复候选: {len(content_analysis['duplicate_candidates'])}")
        
        # 3. 确定清洗参数
        medical_threshold = max(0.2, np.percentile(medical_scores, 25))  # 25%分位数
        quality_threshold = max(0.2, np.percentile(quality_scores, 25))
        
        print(f"\n🎯 清洗参数:")
        print(f"  医学相关性阈值: {medical_threshold:.3f}")
        print(f"  内容质量阈值: {quality_threshold:.3f}")
        
        # 4. 执行清洗
        cleaned_data = self.clean_and_enhance_data(
            min_medical_relevance=medical_threshold,
            min_content_quality=quality_threshold,
            min_content_length=50,
            remove_duplicates=True
        )
        
        # 5. 保存结果
        output_path = self.save_cleaned_data(cleaned_data)
        
        print(f"\n✅ 清洗完成!")
        print(f"  清洗率: {(1 - len(cleaned_data)/structure_analysis['total_records'])*100:.1f}%")
        print(f"  输出文件: {output_path}")
        
        return cleaned_data, output_path


# 主执行函数
def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='医学JSON数据高级清洗工具')
    parser.add_argument('--input', '-i', 
                       default='/root/medical-rag-system/data/processed_data.json',
                       help='输入JSON文件路径')
    parser.add_argument('--output', '-o', 
                       default='./data/cleaned',
                       help='输出目录')
    parser.add_argument('--medical-threshold', '-m', 
                       type=float, default=None,
                       help='医学相关性阈值 (0-1)')
    parser.add_argument('--quality-threshold', '-q', 
                       type=float, default=None,
                       help='内容质量阈值 (0-1)')
    parser.add_argument('--min-length', '-l', 
                       type=int, default=50,
                       help='最小内容长度')
    parser.add_argument('--no-duplicates', 
                       action='store_true',
                       help='不移除重复内容')
    parser.add_argument('--analysis-only', 
                       action='store_true',
                       help='仅进行分析，不执行清洗')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    print(f"🔧 输入文件: {args.input}")
    print(f"📁 输出目录: {args.output}")
    
    # 创建清洗器
    cleaner = AdvancedJSONCleaner(args.input, args.output)
    
    if args.analysis_only:
        # 仅分析模式
        print("\n📊 执行数据分析...")
        structure_analysis = cleaner.analyze_data_structure()
        content_analysis = cleaner.deep_content_analysis()
        
        print(f"\n📋 数据结构分析:")
        print(f"  总记录数: {structure_analysis['total_records']:,}")
        for field, info in structure_analysis['field_analysis'].items():
            if info['count'] > 0:
                print(f"  {field}: 平均长度 {info.get('avg_length', 0):.0f} 字符")
        
        medical_scores = content_analysis['medical_relevance_scores']
        quality_scores = content_analysis['content_quality_scores']
        
        print(f"\n🔬 内容质量分析:")
        print(f"  平均医学相关性: {np.mean(medical_scores):.3f}")
        print(f"  医学相关性中位数: {np.median(medical_scores):.3f}")
        print(f"  平均内容质量: {np.mean(quality_scores):.3f}")
        print(f"  内容质量中位数: {np.median(quality_scores):.3f}")
        print(f"  低质量项目: {len(content_analysis['low_quality_items']):,}")
        print(f"  非医学项目: {len(content_analysis['non_medical_items']):,}")
        print(f"  重复候选: {len(content_analysis['duplicate_candidates']):,}")
        
        # 保存分析结果
        analysis_path = Path(args.output) / "analysis_report.json"
        analysis_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(analysis_path, 'w', encoding='utf-8') as f:
            json.dump({
                "structure_analysis": structure_analysis,
                "content_analysis": {
                    "medical_relevance_stats": {
                        "mean": float(np.mean(medical_scores)),
                        "median": float(np.median(medical_scores)),
                        "std": float(np.std(medical_scores)),
                        "min": float(np.min(medical_scores)),
                        "max": float(np.max(medical_scores))
                    },
                    "quality_stats": {
                        "mean": float(np.mean(quality_scores)),
                        "median": float(np.median(quality_scores)),
                        "std": float(np.std(quality_scores)),
                        "min": float(np.min(quality_scores)),
                        "max": float(np.max(quality_scores))
                    },
                    "low_quality_count": len(content_analysis['low_quality_items']),
                    "non_medical_count": len(content_analysis['non_medical_items']),
                    "duplicate_count": len(content_analysis['duplicate_candidates'])
                }
            }, f, ensure_ascii=False, indent=2)
        
        print(f"\n📊 分析报告已保存到: {analysis_path}")
        
    else:
        # 完整清洗模式
        if args.medical_threshold is not None and args.quality_threshold is not None:
            # 使用指定阈值
            cleaned_data = cleaner.clean_and_enhance_data(
                min_medical_relevance=args.medical_threshold,
                min_content_quality=args.quality_threshold,
                min_content_length=args.min_length,
                remove_duplicates=not args.no_duplicates
            )
            output_path = cleaner.save_cleaned_data(cleaned_data)
            print(f"✅ 使用自定义阈值完成清洗: {output_path}")
        else:
            # 使用自动分析的阈值
            cleaned_data, output_path = cleaner.run_full_cleaning_pipeline()


if __name__ == "__main__":
    main()