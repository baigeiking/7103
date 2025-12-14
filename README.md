# AutoRAG（基于 RAG 的智能学习系统）

一个面向学习场景的 RAG 项目：支持将 PPT/PDF/电子书等资料处理为可检索知识，并提供智能问答、智能出题、知识点讲解、评估与 Web（Streamlit）界面。

## 功能概览

- 文档处理：PPT（`.pptx`）、PDF（`.pdf`）、电子书（`.pdf/.epub/.txt`）
- RAG 方案：`llm_agent`（LLM 驱动的检索代理）、`traditional`（向量检索）
- 应用能力：问答（QA）、出题（Question）、知识点讲解（Explain）、评估（Eval）
- 知识库：`store/` 下维护结构化知识库与向量索引，支持检索/统计/导出/重建
- Web：Streamlit 一键启动交互界面

## 快速开始

### 1) 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) 配置环境变量（`.env`）

项目通过 `src/config.py` 读取根目录 `.env`；至少需要配置一个 API Key（`OPENAI_COMPATIBLE_API_KEY`/`OPENAI_API_KEY`/`ANTHROPIC_API_KEY`/`OPENROUTER_API_KEY`）。

推荐先复制模板：

```bash
cp env.template .env
```

示例（OpenRouter）：

```bash
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_key
OPENROUTER_MODEL=deepseek/deepseek-chat-v3.1
OPENROUTER_FAST_MODEL=microsoft/Phi-3-mini-128k-instruct
```

可运行配置检查：

```bash
python main.py config --check
```

## 使用方式（CLI）

查看完整命令：

```bash
python main.py -h
```

### 处理本地资料（生成 `data/processed/`）

```bash
python main.py process --type all --input ./data/raw
```

### 智能问答

```bash
python main.py qa --data ./data/processed --rag-type llm_agent --interactive
```

### 智能出题

```bash
python main.py question --data ./data/processed --count 5 --difficulty 中等
```

### 知识点讲解

```bash
python main.py explain --data ./data/processed --knowledge-point "利率互换"
```

### 评估（对比两种 RAG）

```bash
python main.py eval --data ./data/processed --rag-types both --questions 20
```

## 知识库（`store/`）模式

将原始资料放入 `store/documents/` 后，可通过命令处理并更新知识库：

```bash
python main.py docs
```

常用管理命令示例：

```bash
python main.py store --action stats
python main.py store --action search --query "你的关键词"
python main.py store --action export --output knowledge_base_export.json
python main.py store --action rebuild
```

## Web 界面（Streamlit）

```bash
python main.py web --port 8501
```

默认使用 `./store/documents` 作为数据入口；进入页面后点击“初始化系统”即可自动处理文档并构建/加载知识库索引。

## 测试

```bash
bash scripts/run_tests.sh
```

## 更多文档

- `docs/PROJECT_STRUCTURE.md`
- `docs/LLM_PERFORMANCE_OPTIMIZATION.md`
