# 医疗智能问答RAG系统

一个专为医疗领域设计的端到端智能问答系统，基于检索增强生成（RAG）技术，能够理解用户医学咨询并生成专业、准确的答案。

## ✨ 核心功能

- 🤖 **智能问答**：不仅检索相关文档，更能生成连贯、专业的医学答案
- 🏥 **医疗领域专精**：针对中文医疗查询和知识库深度优化
- 🔍 **混合检索架构**：向量检索 + BM25检索，确保召回的全面性和准确性
- 🧠 **高级查询理解**：意图识别、医学术语标准化、同义词映射
- 📊 **智能重排序**：基于语义相关性对检索结果进行二次排序
- 📝 **用户反馈系统**：收集用户评价，持续优化系统性能
- 🚀 **高性能架构**：支持大规模医疗知识库，响应速度1-3秒
- 🖥️ **多模式交互**：Web界面 + 命令行 + API接口

## 效果演示

### 系统架构图

<p align="center">
  <img src="demo_img/system.png" alt="医疗RAG系统架构图" width="85%">
</p>

### 首页展示

<p align="center">
  <img src="demo_img/mainpage.png" alt="系统首页" width="85%">
</p>

### 用户对话示例

<p align="center">
  <img src="demo_img/test.png" alt="用户对话示例" width="85%">
</p>

### 用户反馈机制

<p align="center">
  <img src="demo_img/feedback.png" alt="用户反馈机制" width="85%">
</p>

## 🏗️ 项目架构

```
medical-rag-system/
├── main.py                     # 程序入口和CLI测试
├── requirements.txt            # 依赖管理
├── config/                     # 配置管理
│   ├── __init__.py
│   └── settings.py            # 系统配置
├── core/                      # 核心功能模块
│   ├── __init__.py
│   ├── text_processor.py      # 中文文本处理
│   ├── enhancers/            # 查询增强模块
│   │   ├── __init__.py
│   │   └── query_enhancer.py    # 高级查询增强器
│   ├── retrievers/           # 检索器模块
│   │   ├── __init__.py
│   │   ├── vector_retriever.py    # 向量检索
│   │   ├── bm25_retriever.py      # BM25检索
│   │   └── hybrid_retriever.py    # 混合检索
│   ├── rankers/              # 重排序模块
│   │   ├── __init__.py
│   │   └── document_reranker.py
│   ├── generators/           # 答案生成模块
│   │   ├── __init__.py
│   │   └── answer_generator.py    # 医学答案生成器
│   └── feedback/            # 反馈管理模块
│       ├── __init__.py
│       └── feedback_manager.py   # 用户反馈管理
├── services/                  # 服务层
│   ├── __init__.py
│   └── rag_service.py        # RAG主服务
├── frontend/                 # Web界面
│   ├── __init__.py
│   ├── streamlit_app.py      # Streamlit应用
│   └── components/          # UI组件
│       ├── __init__.py
│       ├── search_interface.py
│       ├── config_panel.py
│       ├── results_display.py
│       └── system_info.py
├── utils/                    # 工具模块
│   ├── __init__.py
│   ├── logging_config.py     # 日志配置
│   └── device_utils.py       # 设备工具
├── data/                     # 数据目录
│   └── cleaned/             # 清洗后的数据
├── data_preprocess/         # 数据预处理脚本
└── test_imports.py          # 导入测试
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repository_url>
cd medical-rag-system

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备

确保您的医疗数据文件位于正确位置：
- 清洗后的数据：`data/cleaned/cleaned_data.json`
- 向量数据库：`milvus_lite_medical_fixed.db`

### 3. 运行系统

**命令行模式（测试和调试）：**
```bash
python main.py --mode cli
```

**Web界面模式：**
```bash
python main.py --mode web
# 或直接运行
streamlit run frontend/streamlit_app.py
```

## 📦 核心依赖

### 必需依赖
- **streamlit**: Web界面框架
- **torch**: 深度学习框架
- **transformers**: 预训练模型
- **sentence-transformers**: 句子嵌入模型
- **pymilvus**: 向量数据库客户端
- **rank_bm25**: BM25检索实现
- **jieba**: 中文分词
- **numpy**: 数值计算
- **scikit-learn**: 机器学习工具

### 可选依赖
- **beautifulsoup4**: HTML解析（数据预处理）
- **markdown**: Markdown文档处理
- **pandas**: 数据分析
- **pytest**: 单元测试

## ⚙️ 配置说明

系统配置在 `config/settings.py` 中定义：

```python
# 主要配置项
class SearchConfig:
    vector_weight: float = 0.7    # 向量检索权重
    bm25_weight: float = 0.3      # BM25检索权重
    top_k: int = 10               # 最终返回结果数
    rerank_top_k: int = 50        # 重排序候选数
```

## 🔧 使用方法

### 🖥️ Web界面（推荐）
```bash
# 启动Web应用
python main.py --mode web
# 或直接运行
streamlit run frontend/streamlit_app.py
```
在浏览器中访问 `http://localhost:8501`，享受友好的图形界面。

### 💻 命令行模式
```bash
# 交互式问答
python main.py --mode cli
```
支持预设测试和实时问答交互。

### 🔗 API调用
```python
from services.rag_service import MedicalRAGService
from config.settings import get_default_config

# 初始化服务
config = get_default_config()
rag_service = MedicalRAGService(config)

if rag_service.initialize():
    # 智能问答（推荐）
    result = rag_service.search(
        "白血病如何治疗？",
        generate_answer=True,
        return_details=True
    )

    print(f"答案: {result['answer']}")
    print(f"置信度: {result['confidence']}")
    print(f"参考文献数: {len(result['sources'])}")

    # 提交用户反馈
    rag_service.update_feedback(
        result["feedback_id"],
        user_rating=5,        # 整体评分 1-5
        relevance_rating=4,   # 相关性评分
        accuracy_rating=5     # 准确性评分
    )
```

## 🎯 系统特性

### 智能问答能力
- **理解用户意图**：自动识别症状咨询、诊断查询、治疗方案、预防措施等不同意图
- **医学术语标准化**：自动将口语化描述转换为标准医学术语
- **上下文生成**：基于检索到的权威文献生成连贯、专业的回答
- **置信度评估**：为每个答案提供可信度评分

### 性能指标
- **响应速度**：单次问答1-3秒内完成
- **准确性**：混合检索 + 重排序确保高召回率和精确度
- **扩展性**：支持10万+医疗文档的大规模知识库
- **用户满意度**：通过反馈系统持续优化

### 技术优势
- **容错机制**：组件故障时自动降级，确保系统稳定运行
- **资源优化**：智能GPU/CPU调度，支持多种硬件环境
- **实时监控**：性能统计和反馈分析，支持系统调优

## 🛠️ 开发和调试

### 运行测试
```bash
python test_imports.py  # 检查导入
pytest                  # 运行单元测试（如果有）
```

### 调试模式
系统包含详细的日志记录，可以通过配置调整日志级别：
```python
config.log_level = "DEBUG"
```

## 💬 使用示例

### 典型问答场景

**用户**: "最近总是感觉胸口闷，是心脏病吗？"

**系统处理流程**:
1. **意图识别**: 症状咨询
2. **查询增强**: "胸口闷" → "胸闷、心悸、心脏疾病"
3. **混合检索**: 从知识库检索相关文献
4. **智能生成**: 基于权威文献生成专业回答

**系统回答**:
> 胸闷可能由多种原因引起，包括心脏疾病、呼吸系统疾病、焦虑等。根据医学文献，心脏病确实是胸闷的重要原因之一，特别是冠心病、心律失常等。
>
> 建议您：
> 1. 如症状持续或加重，及时就医进行心电图、心脏彩超等检查
> 2. 注意观察是否伴有胸痛、气短、心悸等症状
> 3. 避免剧烈运动，保持心情平和
>
> *本回答基于3篇相关医学文献，置信度：85%*

## 📊 数据格式

系统支持的医学文档格式：
```json
[
    {
        "id": "med_001",
        "title": "冠心病的诊断与治疗指南",
        "content": "详细的医学内容...",
        "abstract": "本文介绍了冠心病的最新诊疗标准",
        "medical_relevance_score": 0.92,
        "category": "心血管疾病",
        "keywords": ["冠心病", "心电图", "介入治疗"]
    }
]
```

## 🤝 贡献指南

1. Fork 项目
2. 创建特性分支：`git checkout -b feature/AmazingFeature`
3. 提交更改：`git commit -m 'Add some AmazingFeature'`
4. 推送到分支：`git push origin feature/AmazingFeature`
5. 打开 Pull Request

## 📄 许可证

本项目采用 MIT 许可证。详细信息请查看 [LICENSE](LICENSE) 文件。

## ⚠️ 注意事项

- 本系统专为医疗领域设计，请确保数据的隐私性和合规性
- 首次运行可能需要下载预训练模型，请确保网络连接稳定
- 建议在具有足够内存（8GB+）的环境中运行
- 向量数据库文件较大，请确保有足够的存储空间

## 🆘 问题反馈

如果您遇到问题或有改进建议，请：
1. 查看现有的 Issues
2. 创建新的 Issue 并提供详细信息
3. 或通过邮件联系开发团队

---
*本系统仅供研究和学习使用，不应用于实际医疗诊断或治疗建议。*
