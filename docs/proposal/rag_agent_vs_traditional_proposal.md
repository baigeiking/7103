# 基于 LLM 的 RAG Agent 与传统 RAG 的对比研究提案

## 1. 背景与目标

本项目目前实现了两种检索增强生成（RAG）系统：
1.  **Traditional RAG** (`src/rag/traditional_rag.py`): 基于传统的向量相似度检索（Vector Search），利用 Embedding 模型将查询和文档转化为向量进行匹配。
2.  **LLM RAG Agent** (`src/rag/llm_rag_agent.py`): 基于 LLM 的智能体检索，利用大语言模型的推理能力进行多阶段的决策（数据源选择 -> 文件夹筛选 -> 标签召回 -> 二次精炼）。

本提案旨在详细分析并验证 LLM RAG Agent 相比传统 RAG 的优势，通过设计严谨的实验来量化评估两者的性能差异。

## 2. LLM RAG Agent 的核心优势分析

基于对项目代码的深入分析，LLM RAG Agent 在设计逻辑上具有以下显著优势：

### 2.1 强大的语义理解与意图路由 (Intelligent Routing)
*   **传统 RAG**: 依赖 Embedding 模型（如 `sentence-transformers`）将查询映射到向量空间。对于涉及多个领域的复杂查询，向量可能会被“拉扯”到错误的语义中心，或者无法区分查询中的指令部分与内容部分。
*   **LLM RAG Agent**: 第一步即通过 `_select_data_source` 利用 LLM 明确判断用户意图（是找概念、做题还是深究理论），将查询精准路由到 `ppt`、`exam` 或 `ebook` 数据源。这避免了全库检索带来的噪声干扰。

### 2.2 模拟人类的层级检索策略 (Hierarchical Retrieval)
*   **传统 RAG**: 通常采用“扁平化”索引，将所有切片混在一起检索。这可能导致检索结果碎片化，缺乏上下文连贯性。
*   **LLM RAG Agent**: 采用了 `Select Source -> Filter Folders -> Retrieve by Tags -> Refine` 的层级策略。这模拟了人类专家查阅资料的过程（先找书架 -> 再找书 -> 再翻章节）。通过 `summary.txt` 和标签进行粗筛，能够更好地定位到高相关性的知识块，而不是零散的句子。

### 2.3 显式的相关性推理与噪声过滤 (Reasoning & Filtering)
*   **传统 RAG**: 仅基于向量距离（Cosine Similarity）进行过滤。向量距离有时无法反映逻辑上的相关性（例如，“苹果不是水果”和“苹果是水果”向量很近）。
*   **LLM RAG Agent**: 在 `_check_folder_relevance` 和 `_judge_tag_relevance` 等步骤中，强制要求 LLM 输出 `reason`。这种显式的推理过程可以有效识别并过滤掉那些“看起来相关但实际上无关”的文档（Adversarial Examples），从而提高 Precision。

### 2.4 更好的可解释性 (Explainability)
*   **传统 RAG**: 黑盒模型，难以解释为什么召回了文档 A 而不是文档 B。
*   **LLM RAG Agent**: 每一步决策都有 LLM 生成的理由记录（如“选择该文件夹是因为概述中提到了...2”），便于调试和优化知识库结构。

## 3. 实验设计

为了验证上述优势，建议执行以下实验计划。

### 3.1 实验对象
*   **Baseline**: `TraditionalRAG` (配置: `chromadb`, `sentence-transformers/all-MiniLM-L6-v2`, top_k=5)
*   **Experiment**: `LLMRAGAgent` (配置: 同一 LLM Backend, top_k=5)

### 3.2 数据集准备
利用 `src/evaluation/evaluator.py` 中的 `generate_test_questions` 方法，构建包含 3 类难度的测试集（共 50 题）：
1.  **Level 1 (Fact Retrieval)**: 简单的事实性问题，关键词明确（如“什么是二叉树？”）。
    *   *预期*: 两者效果相当，Traditional RAG 更快。
2.  **Level 2 (Concept Understanding)**: 描述性问题，需要理解上下文（如“比较 TCP 和 UDP 的区别”）。
    *   *预期*: Agent 略优，能召回更完整的章节。
3.  **Level 3 (Reasoning & Routing)**: 模糊查询或跨源查询（如“我想练习一下关于动态规划的题目”）。
    *   *预期*: Agent 显著优于 Traditional RAG，因为 Agent 能准确识别“练习题目”应路由到 `exam` 目录，而传统 RAG 可能会检索到 `ppt` 中的定义。

### 3.3 评估指标 (Metrics)

实验将使用 `RAGEvaluator` 进行自动化评估，关注以下核心指标：

1.  **检索质量 (Retrieval Quality)**
    *   **Recall@K**: 正确的文档是否出现在 Top-K 结果中？（关键指标，验证 Agent 的查全率）
    *   **Precision@K**: 返回的结果中有多少是真正相关的？（验证 Agent 的噪声过滤能力）

2.  **生成质量 (Generation Quality)**
    *   **Answer Accuracy (0-1)**: 使用 LLM-as-a-judge 评估答案的准确性。
    *   **Answer Relevance (0-1)**: 答案是否直接回答了问题。

3.  **系统性能 (Performance)**
    *   **Latency (s)**: 平均响应时间。
    *   **Token Usage**: 估算 Token 消耗量（成本分析）。

### 3.4 实验步骤
1.  **数据生成**: 运行脚本生成 50 个测试用例，并人工校验 Ground Truth 的合理性。
2.  **基准测试**: 运行 `TraditionalRAG`，记录所有指标和 Bad Cases。
3.  **Agent 测试**: 运行 `LLMRAGAgent`，记录所有指标和 Bad Cases。
4.  **对比分析**: 重点分析 Level 3 问题中，Agent 的路由决策日志，验证其是否做出了正确的推理。

## 4. 预期结果

基于系统架构分析，我们预期实验结果如下：

| 指标 | Traditional RAG | LLM RAG Agent | 分析 |
| :--- | :--- | :--- | :--- |
| **Recall (简单查询)** | High | High | 简单匹配场景下向量检索效率极高，Agent 优势不明显。 |
| **Recall (复杂意图)** | Low/Medium | **High** | Agent 能够理解“练习”、“复习”等意图词，通过路由找到正确数据源。 |
| **Precision** | Medium | **High** | Agent 的多级过滤能有效剔除无关文档，减少幻觉输入。 |
| **Latency** | **Low (<2s)** | High (>10s) | Agent 需要多次串行 LLM 调用，速度是主要劣势。 |
| **可解释性** | Low | **High** | Agent 能提供清晰的检索路径。 |

## 5. 结论

虽然 LLM RAG Agent 在延迟和成本上高于传统 RAG，但预期其在**意图理解**、**复杂查询处理**和**噪声过滤**方面将展现出显著优势。对于追求高精度和智能交互的教育助教场景（如本项目），Agent 架构更具潜力。建议在实验验证后，探索混合模式（Hybrid RAG），即在 Agent 的叶子节点使用向量检索，以平衡效果与效率。

