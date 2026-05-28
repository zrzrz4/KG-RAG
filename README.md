# Advanced RAG System

Knowledge Graph + FAISS + Hybrid Search + Reranking 的生产级 RAG 系统。

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| **向量数据库** | FAISS (Flat / IVF_PQ / HNSW) | Facebook AI 相似性搜索 |
| **稀疏检索** | BM25 (rank_bm25 + jieba) | 中文关键词检索 |
| **混合检索** | Reciprocal Rank Fusion | BM25 + Dense 加权融合 |
| **重排序** | BGE-Reranker / Cross-Encoder | 二阶段精排 |
| **知识图谱** | Neo4j / NetworkX | 实体关系抽取，图增强生成 |
| **Embedding** | BGE-small-zh-v1.5 | 本地中文向量化模型 |
| **网页爬取** | httpx + trafilatura | 异步爬取 + 智能正文提取 |
| **LLM** | OpenAI 兼容 API | 支持 mimo / GPT-4o / Ollama |
| **API** | FastAPI | 异步 REST API |
| **UI** | Streamlit | 交互式问答界面 |

## 架构

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Web Scraper │────▶│  Doc Processor│────▶│  Embedding       │
│  httpx       │     │  Recursive    │     │  BGE-small-zh    │
│  trafilatura │     │  Chunking     │     │                  │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                   │
                    ┌──────────────┐               │
                    │ Knowledge    │◀──────────────┤
                    │ Graph        │               │
                    │ Neo4j / NX   │               ▼
                    └──────┬───────┘     ┌─────────────────┐
                           │             │  FAISS Index     │
                           │             │  BM25 Index      │
                           │             │  (Hybrid Search) │
                           │             └────────┬────────┘
                           │                      │
                           ▼                      ▼
                    ┌──────────────────────────────────────┐
                    │         RAG Query Pipeline           │
                    │  Retrieve → Rerank → KG Augment →    │
                    │  → LLM Generate                      │
                    └──────────────────────────────────────┘
```

## 快速开始

### 1. 安装

```bash
cd advanced-rag
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

### 2. 配置

```bash
cp .env.example .env
# 编辑 .env 填入 API Key
```

### 3. 运行演示

```bash
# 纯检索演示（不需要 API Key）
python scripts/full_pipeline_demo.py

# 完整 RAG（爬取 + 检索 + LLM 生成）
python scripts/e2e_test.py
```

### 4. 启动服务

```bash
# API 服务
uvicorn src.api:app --port 8000 --reload

# Web UI
streamlit run src/ui.py --port 8501
```

## 核心特性

### 混合检索 (Hybrid Search)
- **Dense**: FAISS 向量检索 (BGE Embedding)
- **Sparse**: BM25 关键词检索 (jieba 分词)
- **Fusion**: Reciprocal Rank Fusion 加权融合

### 知识图谱增强 (KG-Augmented RAG)
- LLM 驱动的实体/关系抽取
- Neo4j 图数据库或 NetworkX 本地模式
- 多跳图查询扩展上下文

### 语义分块 (Semantic Chunking)
- 基于 Embedding 相似度的智能分句
- 递归分块 / 滑动窗口可选

### 二阶段重排序 (Reranking)
- Cross-Encoder / BGE-Reranker 精排

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/ingest/urls` | 导入指定 URL |
| POST | `/ingest/crawl` | 从种子 URL 爬取 |
| POST | `/query` | 查询问答 |
| GET  | `/stats` | 系统状态 |
| POST | `/save` | 持久化索引 |
| GET  | `/health` | 健康检查 |

## 项目结构

```
advanced-rag/
├── config/settings.yaml       # 全局配置
├── src/
│   ├── config.py              # Pydantic 配置模型
│   ├── embeddings.py          # Embedding 服务
│   ├── document_processor.py  # 文档处理 + 分块
│   ├── scraper.py             # 网页爬取
│   ├── vector_store.py        # FAISS + BM25 + 混合检索
│   ├── knowledge_graph.py     # 知识图谱
│   ├── reranker.py            # 重排序器
│   ├── rag_pipeline.py        # RAG 主流程
│   ├── api.py                 # FastAPI 接口
│   └── ui.py                  # Streamlit UI
├── scripts/
│   ├── quick_scrape_test.py   # 爬取测试
│   ├── full_pipeline_demo.py  # 检索演示
│   └── e2e_test.py            # 完整 RAG 测试
├── .env                       # 环境变量
├── docker-compose.yml         # Docker 部署
└── pyproject.toml
```
