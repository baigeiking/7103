"""
传统向量RAG系统
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

from .base_rag import BaseRAG
from ..utils import get_default_llm_client, get_vector_store, get_default_embedding_model

class TraditionalRAG(BaseRAG):
    """传统向量RAG系统"""

    def __init__(self, data_path: str = None, llm_client=None, vector_store_type: str = "chromadb"):
        super().__init__(data_path)
        self.llm_client = llm_client or get_default_llm_client()
        self.vector_store_type = vector_store_type
        self.vector_store = None
        self.embedding_model = get_default_embedding_model()
        self.is_initialized = False

    def initialize(self, data_path: str = None, force_rebuild: bool = False) -> None:
        """初始化传统RAG系统"""
        if data_path:
            self.data_path = Path(data_path)

        if not self.data_path or not self.data_path.exists():
            raise ValueError(f"数据路径不存在: {self.data_path}")

        # 加载预处理数据
        self.load_processed_data(str(self.data_path))

        # 初始化向量数据库
        vector_db_path = self.data_path / "vector_db"
        self.vector_store = get_vector_store(self.vector_store_type)

        # 检查是否需要重建向量数据库
        if force_rebuild or not vector_db_path.exists():
            print("正在构建向量数据库...")
            self._build_vector_database()
            print("向量数据库构建完成")
        else:
            print("正在加载现有向量数据库...")
            try:
                self.vector_store.load(str(vector_db_path))
                print("向量数据库加载完成")
            except Exception as e:
                print(f"加载向量数据库失败: {str(e)}，正在重新构建...")
                self._build_vector_database()

        self.is_initialized = True

    def _build_vector_database(self) -> None:
        """构建向量数据库"""
        documents = []

        # 遍历所有处理过的数据
        for data_type, docs in self.processed_data.items():
            for doc in docs:
                # 使用tag字段作为检索内容，如果tag为空则使用raw内容的前200字符
                content = doc.get("tag", "").strip()
                if not content:
                    content = doc.get("raw", "")[:200]

                if content:  # 只添加有内容的文档
                    documents.append({
                        "id": doc.get("index", ""),
                        "content": content,
                        "raw_content": doc.get("raw", ""),
                        "metadata": {
                            "index": doc.get("index", ""),
                            "tag": doc.get("tag", ""),
                            "infor": doc.get("infor", ""),
                            "data_type": data_type,
                            "token_count": doc.get("token_count", 0)
                        }
                    })

        if not documents:
            raise ValueError("没有找到可用于构建向量数据库的文档")

        # 为文档添加向量
        texts = [doc["content"] for doc in documents]
        try:
            embeddings = self.embedding_model.encode(texts)
        except Exception as e:
            print(f"生成向量时出错: {str(e)}")
            raise

        # 将向量添加到文档中
        for i, doc in enumerate(documents):
            doc["vector"] = embeddings[i]

        # 添加到向量数据库
        self.vector_store.add_documents(documents)

        # 保存向量数据库
        vector_db_path = self.data_path / "vector_db"
        self.vector_store.save(str(vector_db_path))

    def retrieve(self, query: str, **kwargs) -> List[Dict[str, Any]]:
        """向量相似度检索"""
        if not self.is_initialized:
            raise RuntimeError("RAG系统未初始化，请先调用initialize()方法")

        top_k = kwargs.get("top_k", 5)
        similarity_threshold = kwargs.get("similarity_threshold", 0.0)

        try:
            # 将查询转换为向量
            query_vector = self.embedding_model.encode([query])[0]

            # 在向量数据库中搜索
            results = self.vector_store.similarity_search(query_vector, k=top_k * 2)  # 搜索更多结果用于过滤

            # 过滤和格式化结果
            filtered_results = []
            for result in results:
                # 计算相似度分数（转换为0-1范围）
                distance = result.get("distance", 1.0)
                similarity = max(0.0, 1.0 - distance / 2.0)  # 简单的距离到相似度转换

                if similarity >= similarity_threshold:
                    # 获取原始文档内容
                    metadata = result.get("metadata", {})
                    raw_content = metadata.get("raw_content", "")

                    filtered_results.append({
                        "index": metadata.get("index", ""),
                        "content": raw_content,
                        "metadata": {
                            "tag": metadata.get("tag", ""),
                            "infor": metadata.get("infor", ""),
                            "data_type": metadata.get("data_type", ""),
                            "similarity": similarity,
                            "distance": distance
                        }
                    })

            # 返回top_k个结果
            return filtered_results[:top_k]

        except Exception as e:
            print(f"向量检索时出错: {str(e)}")
            return []

    def generate_answer(self, query: str, retrieved_docs: List[Dict[str, Any]], **kwargs) -> str:
        """基于检索结果生成答案"""
        if not retrieved_docs:
            return "抱歉，没有找到相关的学习资料来回答您的问题。"

        # 构建上下文
        context_parts = []
        sources = []

        for i, doc in enumerate(retrieved_docs, 1):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            similarity = metadata.get("similarity", 0.0)
            data_type = metadata.get("data_type", "")
            index = metadata.get("index", "")

            context_parts.append(f"资料{i}（相似度: {similarity:.2f}）：\n{content}")
            sources.append(f"{data_type}/{index}")

        context = "\n\n".join(context_parts)

        prompt = f"""基于以下检索到的学习资料，请回答用户的问题：

用户问题：{query}

相关资料：
{context}

请根据上述资料提供准确、详细的回答。如果资料内容不足以完全回答问题，请明确说明。

回答要求：
1. 基于提供的资料内容进行回答
2. 引用具体的资料内容支持你的回答
3. 如果多个资料有不同观点，请分别说明
4. 语言简洁清晰"""

        try:
            response = self.llm_client.generate_response(prompt)

            # 添加来源信息
            source_info = f"\n\n信息来源：{', '.join(sources)}"
            return response + source_info

        except Exception as e:
            return f"生成答案时出错: {str(e)}"

    def search_similar_documents(self, doc_index: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """根据文档索引搜索相似文档"""
        target_doc = self.get_doc_by_index(doc_index)
        if not target_doc:
            return []

        # 使用文档的raw内容作为查询
        content = target_doc.get("raw", "")
        if content:
            # 只取前200字符进行搜索
            query = content[:200]
            return self.retrieve(query, top_k=top_k)

        return []

    def get_retrieval_stats(self) -> Dict[str, Any]:
        """获取检索统计信息"""
        if not self.is_initialized:
            return {"error": "RAG系统未初始化"}

        return {
            "vector_store_type": self.vector_store_type,
            "total_documents": self.get_data_summary().get("total", 0),
            "embedding_model": self.embedding_model.model_name if hasattr(self.embedding_model, 'model_name') else "unknown"
        }

    def update_document(self, doc_index: str, new_content: str) -> bool:
        """更新文档内容（需要重新索引）"""
        try:
            # 这里可以实现增量更新逻辑
            # 简单起见，重新构建整个向量数据库
            print("正在更新向量数据库...")
            self._build_vector_database()
            print("向量数据库更新完成")
            return True
        except Exception as e:
            print(f"更新文档时出错: {str(e)}")
            return False