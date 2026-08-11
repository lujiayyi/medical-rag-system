import os
import json
import re
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from bs4 import BeautifulSoup
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from markdown import markdown
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import logging
import hashlib
from datetime import datetime

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class OptimizedContentExtractor:
    """优化版内容提取器，专门针对医学Markdown文档"""
    
    @staticmethod
    def clean_medical_text(text: str) -> str:
        """清理医学文档文本，保留重要医学信息"""
        if not text:
            return ""
            
        # 保留重要的医学术语模式
        medical_patterns = [
            r'白血病.*?治疗',
            r'化疗.*?方案',
            r'移植.*?手术',
            r'感染.*?处理',
            r'药物.*?治疗',
            r'症状.*?表现',
            r'诊断.*?标准',
            r'预后.*?评估',
            r'并发症.*?预防',
            r'康复.*?指导'
        ]
        
        # 需要移除的无用模式
        patterns_to_remove = [
            r'\[.*?\]\(.*?\)',                  # Markdown 链接
            r'https?://\S+',                   # 网址
            r'www\.\S+',                       # www网址
            r'阅读原文',                        # 常见尾缀
            r'点击.*?关注',                     # 关注提示
            r'分享.*?朋友圈',                   # 分享提示
            r'查看.*?历史消息',                 # 查看提示
            r'微信号：[\w\-]+',                 # 微信号
            r'公众号：[\w\-]+',                 # 公众号
            r'\*{3,}',                         # 分隔线
            r'-{3,}',                          # 分隔线
            r'={3,}',                          # 分隔线
            r'javascript:void\(0\);',          # JS代码
            r'\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}',  # 时间戳
        ]
        
        # 先保存重要医学信息
        preserved_content = []
        for pattern in medical_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            preserved_content.extend(matches)
        
        # 移除无用内容
        for pattern in patterns_to_remove:
            text = re.sub(pattern, ' ', text, flags=re.DOTALL | re.IGNORECASE)
        
        # 清理多余空格和换行
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n+', '\n\n', text)
        
        # 合并保存的重要信息
        if preserved_content:
            text = text + ' ' + ' '.join(preserved_content)
            
        return text.strip()
    
    @staticmethod
    def extract_medical_entities(text: str) -> Dict[str, List[str]]:
        """提取医学实体"""
        entities = {
            'diseases': [],
            'treatments': [],
            'symptoms': [],
            'drugs': [],
            'examinations': []
        }
        
        # 疾病模式
        disease_patterns = [
            r'白血病', r'急性.*?白血病', r'慢性.*?白血病', r'M\d型', r'CML', r'ALL', r'AML',
            r'感染', r'并发症', r'复发', r'缓解', r'移植物抗宿主病', r'排异反应'
        ]
        
        # 治疗方案模式
        treatment_patterns = [
            r'化疗', r'移植', r'骨髓移植', r'造血干细胞移植', r'放疗', r'中医治疗',
            r'DA方案', r'HA方案', r'MA方案', r'巩固治疗', r'维持治疗'
        ]
        
        # 症状模式
        symptom_patterns = [
            r'发热', r'贫血', r'出血', r'感染', r'乏力', r'食欲不振',
            r'恶心', r'呕吐', r'腹泻', r'口腔溃疡', r'皮疹'
        ]
        
        # 药物模式
        drug_patterns = [
            r'柔红霉素', r'阿糖胞苷', r'甲氨蝶呤', r'环磷酰胺', r'伊马替尼',
            r'伏立康唑', r'丙球蛋白', r'重组.*?因子', r'抗生素'
        ]
        
        # 检查模式
        examination_patterns = [
            r'血常规', r'骨髓穿刺', r'腰椎穿刺', r'CT检查', r'B超',
            r'免疫分型', r'染色体检查', r'分子生物学检测'
        ]
        
        pattern_dict = {
            'diseases': disease_patterns,
            'treatments': treatment_patterns,
            'symptoms': symptom_patterns,
            'drugs': drug_patterns,
            'examinations': examination_patterns
        }
        
        for category, patterns in pattern_dict.items():
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                entities[category].extend(matches)
        
        return entities

    @staticmethod
    def generate_medical_summary(content: str, max_length: int = 300) -> str:
        """生成医学专业摘要"""
        if not content:
            return ""
        
        # 按句子分割
        sentences = re.split(r'([。!！？?])', content)
        sentences = [''.join(i) for i in zip(sentences[0::2], sentences[1::2] + [''])]
        sentences = [s.strip() for s in sentences if s.strip() and len(s) > 10]
        
        if not sentences:
            return content[:max_length] if len(content) <= max_length else content[:max_length] + "..."
        
        if len(sentences) == 1:
            return sentences[0][:max_length] if len(sentences[0]) > max_length else sentences[0]
        
        # 使用TF-IDF计算句子重要性
        try:
            vectorizer = TfidfVectorizer(
                token_pattern=r'(?u)\b\w+\b',
                max_features=1000,
                stop_words=None
            )
            tfidf_matrix = vectorizer.fit_transform(sentences)
            
            # 计算句子得分
            sentence_scores = []
            for i, sentence in enumerate(sentences):
                # TF-IDF分数
                tfidf_score = tfidf_matrix[i].sum()
                
                # 医学关键词加权
                medical_keywords = [
                    '白血病', '化疗', '治疗', '移植', '症状', '诊断', '药物', 
                    '康复', '预后', '并发症', '感染', '缓解', '复发'
                ]
                medical_score = sum(1 for keyword in medical_keywords if keyword in sentence)
                
                # 位置权重（开头和结尾的句子权重更高）
                position_weight = 1.5 if i < len(sentences) * 0.2 or i > len(sentences) * 0.8 else 1.0
                
                # 长度权重（适中长度的句子权重更高）
                length_weight = 1.2 if 20 <= len(sentence) <= 100 else 1.0
                
                total_score = tfidf_score * medical_score * position_weight * length_weight
                sentence_scores.append(total_score)
                
        except Exception:
            # 如果TF-IDF失败，使用简单的关键词统计
            sentence_scores = []
            medical_keywords = ['白血病', '化疗', '治疗', '移植', '症状', '诊断']
            for i, sentence in enumerate(sentences):
                score = sum(1 for keyword in medical_keywords if keyword in sentence)
                position_weight = 1.5 if i < len(sentences) * 0.2 else 1.0
                sentence_scores.append(score * position_weight)
        
        # 选择最重要的句子
        top_sentences = []
        total_length = 0
        
        # 按分数排序句子
        scored_sentences = list(zip(sentences, sentence_scores, range(len(sentences))))
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        
        for sentence, score, original_index in scored_sentences:
            if total_length + len(sentence) <= max_length:
                top_sentences.append((original_index, sentence))
                total_length += len(sentence)
            elif total_length < max_length * 0.8:  # 如果还没达到80%长度，尝试截断句子
                remaining_length = max_length - total_length - 3
                if remaining_length > 20:
                    truncated = sentence[:remaining_length] + "..."
                    top_sentences.append((original_index, truncated))
                break
        
        # 按原始顺序排序并连接
        top_sentences.sort(key=lambda x: x[0])
        return ''.join(sentence for _, sentence in top_sentences)

    @staticmethod
    def extract_date_from_filename(filename: str) -> Optional[str]:
        """从文件名中提取日期"""
        date_pattern = r'(\d{4}-\d{2}-\d{2})'
        match = re.search(date_pattern, filename)
        return match.group(1) if match else None

    @staticmethod
    def clean_filename_for_title(filename: str) -> str:
        """清理文件名，提取适合标题的部分"""
        # 移除日期前缀
        cleaned = re.sub(r'^\d{4}-\d{2}-\d{2}_?', '', filename)
        # 替换特殊字符
        cleaned = re.sub(r'[_\|]', ' ', cleaned)
        # 规范化空格
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned

    @staticmethod
    def extract_from_markdown(filepath: Path) -> Tuple[str, str, str, Dict]:
        """从Markdown文件中提取标题、正文、摘要和元数据"""
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                md_content = f.read()
            
            # 转换为HTML
            html_content = markdown(md_content, extensions=['extra', 'meta'])
            soup = BeautifulSoup(html_content, 'lxml')
            
            # 提取标题
            title = None
            # 尝试从Markdown标题提取
            title_match = re.search(r'^\s*#\s+(.+?)\n', md_content, re.MULTILINE)
            if title_match:
                title = title_match.group(1).strip()
            else:
                # 尝试从链接标题提取
                link_match = re.search(r'\[([^\]]+)\]\([^)]+\)', md_content)
                if link_match:
                    title = link_match.group(1).strip()
                else:
                    # 使用文件名
                    title = OptimizedContentExtractor.clean_filename_for_title(filepath.stem)
            
            # 清理标题
            title = OptimizedContentExtractor.clean_medical_text(title)
            if not title:
                title = OptimizedContentExtractor.clean_filename_for_title(filepath.stem)
            
            # 提取正文内容
            content = soup.get_text(separator='\n', strip=True)
            content = OptimizedContentExtractor.clean_medical_text(content)
            
            if not content.strip():
                logging.warning(f"从 {filepath.name} 提取的内容为空")
                content = title
            
            # 生成摘要
            summary = OptimizedContentExtractor.generate_medical_summary(content)
            if not summary:
                summary = content[:200] + "..." if len(content) > 200 else content
            
            # 提取元数据
            metadata = {
                'filename': filepath.name,
                'file_date': OptimizedContentExtractor.extract_date_from_filename(filepath.name),
                'file_size': filepath.stat().st_size,
                'word_count': len(content),
                'medical_entities': OptimizedContentExtractor.extract_medical_entities(content)
            }
            
            return title, content, summary, metadata
            
        except Exception as e:
            logging.error(f"处理Markdown文件 {filepath} 时出错: {e}")
            title = OptimizedContentExtractor.clean_filename_for_title(filepath.stem)
            return title, title, title[:100], {'filename': filepath.name, 'error': str(e)}

class OptimizedSemanticTextChunker:
    """优化版语义文本分块器"""
    
    def __init__(self, max_chunk_size: int = 512, min_chunk_size: int = 100, overlap_size: int = 50):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_size = overlap_size
        
    def split_text(self, text: str) -> List[Dict]:
        """将文本分割成语义连贯的块，返回包含元数据的块"""
        if not text:
            return [{"text": "", "chunk_info": {"index": 0, "total": 1, "overlap": False}}]
        
        # 按段落分割
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        if not paragraphs:
            paragraphs = [text]
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for paragraph in paragraphs:
            # 按句子分割段落
            sentences = re.split(r'([。！？.!?]+)', paragraph)
            sentences = [''.join(i) for i in zip(sentences[0::2], sentences[1::2] + [''])]
            sentences = [s.strip() for s in sentences if s.strip()]
            
            for sentence in sentences:
                sentence_length = len(sentence)
                
                # 如果单个句子就超过最大长度，需要进一步分割
                if sentence_length > self.max_chunk_size:
                    if current_chunk:
                        chunks.append(''.join(current_chunk))
                        current_chunk = []
                        current_length = 0
                    
                    # 按标点符号进一步分割长句子
                    sub_parts = re.split(r'([，,；;、])', sentence)
                    sub_parts = [''.join(i) for i in zip(sub_parts[0::2], sub_parts[1::2] + [''])]
                    
                    temp_chunk = []
                    temp_length = 0
                    
                    for part in sub_parts:
                        if temp_length + len(part) <= self.max_chunk_size:
                            temp_chunk.append(part)
                            temp_length += len(part)
                        else:
                            if temp_chunk:
                                chunks.append(''.join(temp_chunk))
                            temp_chunk = [part]
                            temp_length = len(part)
                    
                    if temp_chunk:
                        chunks.append(''.join(temp_chunk))
                    continue
                
                # 检查添加当前句子是否会超过最大长度
                if current_length + sentence_length > self.max_chunk_size:
                    if current_chunk:
                        chunks.append(''.join(current_chunk))
                    current_chunk = [sentence]
                    current_length = sentence_length
                else:
                    current_chunk.append(sentence)
                    current_length += sentence_length
        
        # 添加最后一个块
        if current_chunk:
            chunks.append(''.join(current_chunk))
        
        # 如果没有块，返回原文
        if not chunks:
            chunks = [text[:self.max_chunk_size]]
        
        # 合并过小的块并添加重叠
        optimized_chunks = self._optimize_chunks(chunks)
        
        # 添加元数据
        result_chunks = []
        total_chunks = len(optimized_chunks)
        
        for i, chunk_text in enumerate(optimized_chunks):
            chunk_info = {
                "index": i,
                "total": total_chunks,
                "length": len(chunk_text),
                "overlap": i > 0,  # 除了第一个块，其他都有重叠
                "word_count": len(chunk_text),
                "medical_score": self._calculate_medical_relevance(chunk_text)
            }
            
            result_chunks.append({
                "text": chunk_text,
                "chunk_info": chunk_info
            })
        
        return result_chunks
    
    def _optimize_chunks(self, chunks: List[str]) -> List[str]:
        """优化块的大小和重叠"""
        if not chunks:
            return chunks
        
        optimized = []
        i = 0
        
        while i < len(chunks):
            current_chunk = chunks[i]
            
            # 如果当前块太小且不是最后一个，尝试与下一个合并
            if (len(current_chunk) < self.min_chunk_size and 
                i < len(chunks) - 1 and 
                len(current_chunk) + len(chunks[i + 1]) <= self.max_chunk_size):
                current_chunk = current_chunk + chunks[i + 1]
                i += 2
            else:
                i += 1
            
            # 添加重叠（除了第一个块）
            if optimized and self.overlap_size > 0:
                # 从上一个块的末尾取一部分作为重叠
                prev_chunk = optimized[-1]
                if len(prev_chunk) > self.overlap_size:
                    overlap_text = prev_chunk[-self.overlap_size:]
                    # 找到完整的句子边界
                    overlap_sentences = re.split(r'([。！？.!?]+)', overlap_text)
                    if len(overlap_sentences) > 1:
                        overlap_text = ''.join(overlap_sentences[-2:])  # 取最后一个完整句子
                    current_chunk = overlap_text + current_chunk
            
            optimized.append(current_chunk)
        
        return optimized
    
    def _calculate_medical_relevance(self, text: str) -> float:
        """计算文本的医学相关性分数"""
        medical_keywords = [
            '白血病', '化疗', '治疗', '移植', '症状', '诊断', '药物', 
            '康复', '预后', '并发症', '感染', '缓解', '复发', '检查',
            '医生', '医院', '患者', '病人', '疾病', '健康'
        ]
        
        text_lower = text.lower()
        keyword_count = sum(1 for keyword in medical_keywords if keyword in text_lower)
        
        return min(keyword_count / len(medical_keywords), 1.0)

class OptimizedDocumentProcessor:
    """优化版文档处理器 - 轻量级版本，无需模型"""
    
    def __init__(self, input_dir: str, output_json: str, max_chunk_size: int = 512, use_model: bool = False):
        self.input_dir = Path(input_dir)
        self.output_json = Path(output_json)
        self.chunker = OptimizedSemanticTextChunker(max_chunk_size=max_chunk_size)
        self.extractor = OptimizedContentExtractor()
        self.processed_files = set()
        self.error_files = []
        self.use_model = use_model
        
        # 如果使用模型，延迟加载
        self.model = None
        self.tokenizer = None
        
        if use_model:
            self._load_model()
        
    def _load_model(self):
        """加载Qwen3-14B模型用于高质量摘要生成"""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
            import torch
            
            model_path = "/root/autodl-tmp/models/Qwen3-14B"
            print(f"正在加载本地模型 {model_path}...")
            
            # 智能设备选择 - 14B模型需要更多显存
            if torch.cuda.is_available():
                device = 'cuda'
                torch_dtype = torch.float16  # 14B模型必须使用float16节省显存
                print(f"使用 CUDA 设备加速 (GPU数量: {torch.cuda.device_count()})")
                
                # 检查显存
                for i in range(torch.cuda.device_count()):
                    gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                    print(f"GPU {i}: {gpu_memory:.1f}GB 显存")
                    
            elif torch.backends.mps.is_available():
                device = 'mps'
                torch_dtype = torch.float32
                print("使用 MPS 设备加速 (注意: 14B模型可能内存不足)")
            else:
                device = 'cpu'
                torch_dtype = torch.float32
                print("使用 CPU 设备 (警告: 14B模型在CPU上会非常慢)")
            
            # 加载tokenizer
            print("加载 tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True  # 只使用本地文件
            )
            
            # 加载模型 - 14B模型需要特殊配置
            print("加载模型 (这可能需要几分钟)...")
            
            if device == 'cuda' and torch.cuda.device_count() > 1:
                # 多GPU配置
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    torch_dtype=torch_dtype,
                    device_map="auto",  # 自动分配到多GPU
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                    max_memory={i: "20GiB" for i in range(torch.cuda.device_count())}  # 限制每个GPU使用的显存
                )
            elif device == 'cuda':
                # 单GPU配置
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    torch_dtype=torch_dtype,
                    device_map="cuda:0",
                    low_cpu_mem_usage=True,
                    local_files_only=True
                )
            else:
                # CPU/MPS配置
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=True
                )
                if device != 'cuda':
                    self.model = self.model.to(device)
            
            # 设置pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 14B模型使用更保守的生成参数
            print("创建生成pipeline...")
            self.pipe = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_new_tokens=60,  # 减少生成长度以节省时间
                temperature=0.2,    # 更低的温度确保稳定输出
                do_sample=False,
                device=0 if device == 'cuda' else -1,
                torch_dtype=torch_dtype,
                batch_size=1        # 14B模型使用批大小1避免显存不足
            )
            
            print("✅ Qwen3-14B模型加载完成！")
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            print("将使用基于规则的摘要生成作为备选方案")
            self.use_model = False
            self.model = None
            self.tokenizer = None
            self.pipe = None
    
    def _generate_model_summary(self, content: str, max_length: int = 200) -> str:
        """使用Qwen3-14B生成高质量医学摘要"""
        if not self.use_model or not self.pipe:
            return self.extractor.generate_medical_summary(content, max_length)
        
        try:
            # 清理和截断输入内容 - 14B模型可以处理更长的上下文
            clean_content = content[:1200]  # 增加输入长度，14B模型理解能力更强
            
            # 构建更精确的医学摘要提示 - 针对Qwen3优化
            prompt = f"""作为医学专家，请为以下医学文档生成一个简洁准确的摘要。重点提取：
1. 疾病类型和分期
2. 治疗方案和药物
3. 关键症状和体征
4. 治疗效果和预后
5. 重要的医学指标

医学文档内容：
{clean_content}

专业医学摘要："""
            
            # 使用pipeline生成 - 14B模型参数调整
            result = self.pipe(
                prompt,
                max_new_tokens=80,  # 增加生成长度，14B模型质量更高
                temperature=0.1,    # 极低温度确保准确性
                do_sample=False,
                top_p=0.8,
                repetition_penalty=1.1,
                truncation=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
            
            # 提取生成的摘要
            generated_text = result[0]['generated_text']
            summary = generated_text.split("专业医学摘要：")[-1].strip()
            
            # 清理生成的摘要
            summary = re.sub(r'\n+', ' ', summary)
            summary = re.sub(r'\s+', ' ', summary)
            summary = summary.replace('###', '').replace('**', '').strip()
            
            # 移除可能的重复开头
            if summary.lower().startswith(('摘要：', '总结：', '概要：')):
                summary = summary[3:].strip()
            
            # 质量检查 - 14B模型生成质量应该更高
            medical_keywords = [
                '白血病', '治疗', '化疗', '症状', '诊断', '移植', '药物', 
                '康复', '感染', '缓解', '复发', '患者', '临床', '疗效'
            ]
            has_medical_content = any(keyword in summary for keyword in medical_keywords)
            
            # 检查摘要质量
            if (len(summary) < 20 or 
                len(summary) > max_length * 2 or 
                not has_medical_content or
                summary.count('。') < 1):  # 至少包含一个完整句子
                
                print(f"⚠️  模型生成质量不佳，使用备选方法")
                return self.extractor.generate_medical_summary(content, max_length)
            
            # 截断到指定长度
            if len(summary) > max_length:
                # 在句号处截断
                sentences = summary.split('。')
                truncated = ''
                for sentence in sentences:
                    if len(truncated + sentence + '。') <= max_length:
                        truncated += sentence + '。'
                    else:
                        break
                summary = truncated if truncated else summary[:max_length]
            
            return summary
            
        except Exception as e:
            print(f"⚠️  模型摘要生成失败: {e}，使用备选方法")
            return self.extractor.generate_medical_summary(content, max_length)
    
    def _generate_file_hash(self, filepath: Path) -> str:
        """生成文件哈希值用于去重"""
        hasher = hashlib.md5()
        try:
            with open(filepath, 'rb') as f:
                hasher.update(f.read())
            return hasher.hexdigest()
        except Exception:
            return filepath.name
    
    def process_file(self, filepath: Path) -> List[Dict]:
        """处理单个Markdown文件"""
        try:
            # 检查文件是否已处理（基于哈希值去重）
            file_hash = self._generate_file_hash(filepath)
            if file_hash in self.processed_files:
                logging.info(f"文件 {filepath.name} 已处理过，跳过")
                return []
            
            self.processed_files.add(file_hash)
            
            # 提取内容
            title, content, summary, metadata = self.extractor.extract_from_markdown(filepath)
            
            # 如果内容太短，跳过
            if len(content.strip()) < 50:
                logging.warning(f"文件 {filepath.name} 内容过短，跳过")
                return []
            
            # 分块
            chunks = self.chunker.split_text(content)
            
            results = []
            for chunk_data in chunks:
                chunk_text = chunk_data["text"]
                chunk_info = chunk_data["chunk_info"]
                
                # 生成摘要 - 可选择使用模型或规则方法
                if self.use_model:
                    chunk_summary = self._generate_model_summary(chunk_text, max_length=150)
                else:
                    chunk_summary = self.extractor.generate_medical_summary(
                        chunk_text, 
                        max_length=150
                    ) if len(chunk_text) > 200 else chunk_text
                
                doc_data = {
                    "id": f"{filepath.stem}_{chunk_info['index']}_{file_hash[:8]}",
                    "title": title,
                    "abstract": chunk_summary,
                    "content": chunk_text,
                    "chunk_index": chunk_info['index'],
                    "total_chunks": chunk_info['total'],
                    "has_overlap": chunk_info['overlap'],
                    "medical_relevance_score": chunk_info['medical_score'],
                    "metadata": {
                        **metadata,
                        "chunk_info": chunk_info,
                        "processing_time": datetime.now().isoformat(),
                        "file_hash": file_hash
                    }
                }
                results.append(doc_data)
            
            return results
            
        except Exception as e:
            logging.error(f"处理文件 {filepath} 时出错: {e}")
            self.error_files.append(str(filepath))
            return []
    
    def process_files(self, max_workers: int = None, batch_size: int = 200) -> None:
        """批量处理所有Markdown文件 - 针对Qwen3-14B优化"""
        logging.info(f"开始处理Markdown文件，目录：{self.input_dir}")
        
        # 创建输出目录
        self.output_json.parent.mkdir(parents=True, exist_ok=True)
        
        # 获取所有MD文件
        md_files = list(self.input_dir.glob('*.md'))
        total_files = len(md_files)
        logging.info(f"找到 {total_files} 个Markdown文件")
        
        if total_files == 0:
            logging.warning("未找到任何Markdown文件")
            return
        
        # 14B模型使用更保守的并发设置
        if max_workers is None:
            if self.use_model:
                max_workers = 2  # 14B模型严格限制并发数
            else:
                max_workers = min(32, (os.cpu_count() or 1) + 4)
        
        all_data = []
        processed_count = 0
        error_count = 0
        
        # 14B模型使用更小的批次大小
        effective_batch_size = batch_size if not self.use_model else min(batch_size, 100)
        
        logging.info(f"📊 处理配置：并发数={max_workers}, 批次大小={effective_batch_size}")
        
        # 分批处理文件
        for batch_start in range(0, total_files, effective_batch_size):
            batch_files = md_files[batch_start:batch_start + effective_batch_size]
            batch_data = []
            
            logging.info(f"处理批次 {batch_start//effective_batch_size + 1}: 文件 {batch_start + 1} 到 {min(batch_start + effective_batch_size, total_files)}")
            
            # 14B模型进一步减少并发
            current_max_workers = max_workers if not self.use_model else min(max_workers, 2)
            
            with ThreadPoolExecutor(max_workers=current_max_workers) as executor:
                future_to_file = {
                    executor.submit(self.process_file, filepath): filepath 
                    for filepath in batch_files
                }
                
                with tqdm(total=len(batch_files), desc=f"批次 {batch_start//effective_batch_size + 1}") as pbar:
                    for future in as_completed(future_to_file):
                        filepath = future_to_file[future]
                        try:
                            results = future.result()
                            if results:
                                batch_data.extend(results)
                                processed_count += 1
                            else:
                                error_count += 1
                        except Exception as e:
                            logging.error(f"处理文件 {filepath} 时出错: {e}")
                            error_count += 1
                        pbar.update(1)
            
            all_data.extend(batch_data)
            
            # 定期保存中间结果和清理内存 - 14B模型特别重要
            if len(batch_data) > 0:
                intermediate_file = self.output_json.with_suffix(f'.batch_{batch_start//effective_batch_size}.json')
                try:
                    with intermediate_file.open('w', encoding='utf-8') as f:
                        json.dump(batch_data, f, ensure_ascii=False, indent=2)
                    logging.info(f"已保存批次数据到 {intermediate_file}")
                    
                    # 强制清理内存 - 14B模型必须
                    if self.use_model:
                        import gc
                        import torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            # 显示当前显存使用情况
                            for i in range(torch.cuda.device_count()):
                                memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
                                memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
                                print(f"GPU {i}: 已分配 {memory_allocated:.1f}GB, 已保留 {memory_reserved:.1f}GB")
                        elif torch.backends.mps.is_available():
                            torch.mps.empty_cache()
                            
                except Exception as e:
                    logging.error(f"保存批次数据时出错: {e}")
        
        logging.info(f"处理完成。成功处理 {processed_count} 个文件，失败 {error_count} 个，生成 {len(all_data)} 个数据块。")
        
        # 保存最终结果
        try:
            with self.output_json.open('w', encoding='utf-8') as f:
                json.dump(all_data, f, ensure_ascii=False, indent=2)
            logging.info(f"结果已保存到 {self.output_json}")
            
            # 保存处理统计信息
            stats = {
                "total_files": total_files,
                "processed_files": processed_count,
                "error_files": error_count,
                "total_chunks": len(all_data),
                "error_file_list": self.error_files,
                "processing_time": datetime.now().isoformat(),
                "use_model": self.use_model,
                "model_path": "/root/autodl-tmp/models/Qwen3-14B",
                "average_chunks_per_file": len(all_data) / max(processed_count, 1),
                "max_workers": current_max_workers,
                "batch_size": effective_batch_size
            }
            
            stats_file = self.output_json.with_suffix('.stats.json')
            with stats_file.open('w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            logging.info(f"处理统计信息已保存到 {stats_file}")
            
        except Exception as e:
            logging.error(f"保存最终结果时出错: {e}")
        
        finally:
            # 最终清理
            if self.use_model:
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    print("🧹 已清理GPU显存")
                elif torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                    print("🧹 已清理MPS缓存")

# 配置参数
INPUT_DIR = '/root/autodl-tmp/md'  # 您的MD文件目录
OUTPUT_JSON = './data/processed_data.json'
MAX_CHUNK_SIZE = 512

# 执行处理
if __name__ == "__main__":
    # Qwen3-14B模型增强版本 - 极高质量摘要生成
    processor = OptimizedDocumentProcessor(
        INPUT_DIR, 
        OUTPUT_JSON, 
        MAX_CHUNK_SIZE, 
        use_model=True  # 使用Qwen3-14B生成高质量摘要
    )
    
    # 针对6万个文件和14B大模型的优化参数
    # - 严格限制并发数避免显存问题 (max_workers=2)
    # - 小批次大小便于内存管理 (batch_size=100)
    # - 频繁清理显存
    processor.process_files(max_workers=2, batch_size=100)