"""
基于知识库的RAG系统
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

from .knowledge_store import KnowledgeStore
from .document_manager import DocumentManager
from ..rag.base_rag import BaseRAG
from ..utils import get_default_llm_client, get_vector_store, get_default_embedding_model

class StoreRAG(BaseRAG):
    """基于知识库的RAG系统"""

    def __init__(self, store_path: str = None, vector_store_type: str = "chromadb", llm_client=None):
        super().__init__()
        self.knowledge_store = KnowledgeStore(store_path)
        self.vector_store_type = vector_store_type
        self.llm_client = llm_client or get_default_llm_client()
        self.embedding_model = get_default_embedding_model()
        self.vector_store = None
        self.is_initialized = False

    def initialize(self, data_path: str = None, force_rebuild: bool = False) -> None:
        """初始化StoreRAG系统"""
        print("正在初始化基于知识库的RAG系统...")

        # 在初始化向量数据库前，确保处理所有未处理的原始文档
        new_documents_processed = self._process_documents_if_needed()

        # 初始化向量数据库
        vector_db_path = self.knowledge_store.embeddings_dir
        self.vector_store = get_vector_store(self.vector_store_type)

        # 检查是否需要重建向量数据库
        should_rebuild = force_rebuild or new_documents_processed or not self._vector_db_exists()

        if should_rebuild:
            print("构建向量数据库...")
            self._build_vector_database()
        else:
            print("加载现有向量数据库...")
            try:
                self.vector_store.load(str(vector_db_path))
                print("向量数据库加载完成")
            except Exception as e:
                print(f"加载向量数据库失败: {str(e)}，正在重新构建...")
                self._build_vector_database()

        self.is_initialized = True
        print(f"StoreRAG系统初始化完成，知识库包含 {self.knowledge_store.kb_index['total_documents']} 个文档")

    def _vector_db_exists(self) -> bool:
        """检查向量数据库是否存在"""
        vector_db_path = self.knowledge_store.embeddings_dir

        if self.vector_store_type == "chromadb":
            # ChromaDB没有明确的文件存在检查方式
            return any(vector_db_path.glob("*"))
        elif self.vector_store_type == "faiss":
            return (vector_db_path / "index.faiss").exists() and (vector_db_path / "documents.pkl").exists()

        return False

    def _build_vector_database(self) -> None:
        """构建向量数据库"""
        print("从知识库构建向量数据库...")

        documents = []

        # 从知识库获取所有文档
        for doc_info in self.knowledge_store.get_all_documents():
            doc = self.knowledge_store.get_document(doc_info["id"])
            if not doc:
                continue

            # 使用标签和摘要作为检索内容
            search_content = ""
            if doc.get("tags"):
                search_content += ", ".join(doc["tags"]) + " "
            if doc.get("summary"):
                search_content += doc["summary"] + " "
            if doc.get("title"):
                search_content += doc["title"]

            # 如果没有足够的搜索内容，使用部分content
            if len(search_content.strip()) < 50:
                content_preview = doc.get("content", "")[:200]
                search_content += " " + content_preview

            if search_content.strip():
                documents.append({
                    "id": doc["id"],
                    "content": search_content.strip(),
                    "full_content": doc.get("content", ""),
                    "metadata": {
                        "title": doc.get("title", ""),
                        "category": doc.get("category", ""),
                        "tags": doc.get("tags", []),
                        "summary": doc.get("summary", ""),
                        "token_count": doc.get("metadata", {}).get("token_count", 0)
                    }
                })

        if not documents:
            raise ValueError("知识库中没有可用于构建向量数据库的文档")

        print(f"处理 {len(documents)} 个文档...")

        # 生成向量
        texts = [doc["content"] for doc in documents]
        try:
            embeddings = self.embedding_model.encode(texts)
            print(f"生成向量完成，维度: {embeddings.shape}")
        except Exception as e:
            print(f"生成向量时出错: {str(e)}")
            raise

        # 将向量添加到文档中
        for i, doc in enumerate(documents):
            doc["vector"] = embeddings[i]

        # 添加到向量数据库
        self.vector_store.add_documents(documents)

        # 保存向量数据库
        self.vector_store.save(str(self.knowledge_store.embeddings_dir))
        print("向量数据库构建完成")

    def _create_document_manager(self) -> DocumentManager:
        """创建文档管理器实例，便于测试中mock"""
        return DocumentManager(store_path=str(self.knowledge_store.store_path))

    def _process_documents_if_needed(self) -> bool:
        """
        检查并处理store/documents下未处理的原始文件
        Returns:
            bool: 是否有新的文档被处理
        """
        documents_dir = self.knowledge_store.store_path / "documents"
        if not documents_dir.exists():
            return False

        doc_manager = self._create_document_manager()

        # 使用缓存快速判断是否有待处理文件
        pending_files = doc_manager.processing_cache.get_files_to_process()

        # 如果知识库为空但没有待处理文件，说明可能是缓存存在但文档被清空，需要强制重新处理
        if not pending_files and not self.knowledge_store.get_all_documents():
            print("知识库中没有文档，重置处理缓存并重新扫描 store/documents ...")
            doc_manager.processing_cache.clear_cache()
            pending_files = doc_manager.processing_cache.get_files_to_process()

        if not pending_files:
            return False

        print(f"检测到 {len(pending_files)} 个未处理的原始文档，自动开始处理...")
        try:
            stats = doc_manager.process_and_migrate_documents()
        except Exception as exc:
            print(f"自动处理文档时出错: {exc}")
            return False

        # 如果处理过程中出现错误且没有成功处理的文件，则不刷新
        if isinstance(stats, dict):
            if stats.get("processed_files", 0) > 0:
                # 处理完成后，重新加载知识库索引以获取最新数据
                self.knowledge_store = KnowledgeStore(self.knowledge_store.store_path)
                print(f"已自动处理 {stats['processed_files']} 个文档，知识库已更新。")
                return True

            if stats.get("error"):
                print(f"自动处理文档失败: {stats['error']}")

        return False

    def retrieve(self, query: str, **kwargs) -> List[Dict[str, Any]]:
        """从知识库检索相关文档"""
        if not self.is_initialized:
            raise RuntimeError("RAG系统未初始化，请先调用initialize()方法")

        top_k = kwargs.get("top_k", 5)
        similarity_threshold = kwargs.get("similarity_threshold", 0.0)
        category = kwargs.get("category", None)
        tags = kwargs.get("tags", None)

        try:
            # 首先进行向量检索
            query_vector = self.embedding_model.encode([query])[0]
            vector_results = self.vector_store.similarity_search(query_vector, k=top_k * 2)

            # 获取完整文档内容
            retrieved_docs = []
            for result in vector_results:
                doc_id = result.get("metadata", {}).get("id")
                if doc_id:
                    full_doc = self.knowledge_store.get_document(doc_id)
                    if full_doc:
                        # 计算相似度分数
                        distance = result.get("distance", 1.0)
                        similarity = max(0.0, 1.0 - distance / 2.0)

                        # 类别和标签过滤
                        if category and full_doc.get("category") != category:
                            continue

                        if tags:
                            doc_tags = set(full_doc.get("tags", []))
                            query_tags = set(tags)
                            if not doc_tags.intersection(query_tags):
                                continue

                        # 相似度阈值过滤
                        if similarity >= similarity_threshold:
                            retrieved_doc = {
                                "index": full_doc.get("id", ""),
                                "content": full_doc.get("content", ""),
                                "metadata": {
                                    "title": full_doc.get("title", ""),
                                    "category": full_doc.get("category", ""),
                                    "tags": full_doc.get("tags", []),
                                    "summary": full_doc.get("summary", ""),
                                    "similarity": similarity,
                                    "token_count": full_doc.get("metadata", {}).get("token_count", 0)
                                }
                            }
                            retrieved_docs.append(retrieved_doc)

            # 按相似度排序
            retrieved_docs.sort(key=lambda x: x["metadata"]["similarity"], reverse=True)

            return retrieved_docs[:top_k]

        except Exception as e:
            print(f"向量检索时出错: {str(e)}")
            # 降级到文本搜索
            return self._text_search_fallback(query, top_k, category, tags)

    def _text_search_fallback(self, query: str, top_k: int, category: str = None, tags: List[str] = None) -> List[Dict[str, Any]]:
        """文本搜索降级方案"""
        print("使用文本搜索降级方案...")

        # 使用知识库的搜索功能
        search_results = self.knowledge_store.search_documents(query, category, tags, top_k * 2)

        retrieved_docs = []
        for doc_info in search_results:
            doc = self.knowledge_store.get_document(doc_info["id"])
            if doc:
                retrieved_doc = {
                    "index": doc.get("id", ""),
                    "content": doc.get("content", ""),
                    "metadata": {
                        "title": doc.get("title", ""),
                        "category": doc.get("category", ""),
                        "tags": doc.get("tags", []),
                        "summary": doc.get("summary", ""),
                        "similarity": 0.5,  # 文本搜索默认相似度
                        "token_count": doc.get("metadata", {}).get("token_count", 0)
                    }
                }
                retrieved_docs.append(retrieved_doc)

        return retrieved_docs[:top_k]

    def generate_answer(self, query: str, retrieved_docs: List[Dict[str, Any]], **kwargs) -> str:
        """基于检索结果生成答案"""
        if not retrieved_docs:
            return "抱歉，在知识库中没有找到相关信息来回答您的问题。"

        # 构建上下文
        context_parts = []
        sources = []

        for i, doc in enumerate(retrieved_docs, 1):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            similarity = metadata.get("similarity", 0.0)
            title = metadata.get("title", "")
            category = metadata.get("category", "")

            context_parts.append(f"资料{i}（{category} - {title}，相似度: {similarity:.2f}）：\n{content}")
            sources.append(f"{category}/{title}")

        context = "\n\n".join(context_parts)

        prompt = f"""基于以下知识库资料，请详细回答用户的问题：

用户问题：{query}

相关知识库资料：
{context}

请根据上述资料提供准确、详细的回答。如果资料内容不足以完全回答问题，请明确说明。

回答要求：
1. 基于提供的资料内容进行回答
2. 引用具体的资料内容支持你的回答
3. 如果多个资料有不同观点，请分别说明
4. 语言简洁清晰，结构化回答"""

        try:
            response = self.llm_client.generate_response(prompt)

            # 添加来源信息
            source_info = f"\n\n📚 知识库来源：{', '.join(sources)}"
            return response + source_info

        except Exception as e:
            return f"生成答案时出错: {str(e)}"

    def add_document_to_knowledge_base(self, document: Dict[str, Any]) -> str:
        """添加文档到知识库并更新向量数据库"""
        # 添加到知识库
        doc_id = self.knowledge_store.add_document(document)

        # 如果系统已初始化，更新向量数据库
        if self.is_initialized:
            print("正在更新向量数据库...")
            self._update_vector_database([doc_id])

        return doc_id

    def _update_vector_database(self, doc_ids: List[str] = None) -> None:
        """更新向量数据库（增量更新）"""
        if not doc_ids:
            # 完全重建
            self._build_vector_database()
            return

        # 增量更新指定文档
        documents = []
        for doc_id in doc_ids:
            doc = self.knowledge_store.get_document(doc_id)
            if doc:
                # 生成搜索内容
                search_content = ""
                if doc.get("tags"):
                    search_content += ", ".join(doc["tags"]) + " "
                if doc.get("summary"):
                    search_content += doc["summary"] + " "
                if doc.get("title"):
                    search_content += doc["title"]

                if len(search_content.strip()) < 50:
                    content_preview = doc.get("content", "")[:200]
                    search_content += " " + content_preview

                if search_content.strip():
                    documents.append({
                        "id": doc_id,
                        "content": search_content.strip(),
                        "full_content": doc.get("content", ""),
                        "metadata": {
                            "title": doc.get("title", ""),
                            "category": doc.get("category", ""),
                            "tags": doc.get("tags", []),
                            "summary": doc.get("summary", "")
                        }
                    })

        if documents:
            # 生成向量
            texts = [doc["content"] for doc in documents]
            embeddings = self.embedding_model.encode(texts)

            # 添加向量
            for i, doc in enumerate(documents):
                doc["vector"] = embeddings[i]

            # 更新向量数据库
            self.vector_store.add_documents(documents)
            print(f"更新了 {len(documents)} 个文档的向量")

    def get_knowledge_base_stats(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        stats = self.knowledge_store.get_statistics()
        if self.is_initialized:
            stats.update({
                "vector_store_type": self.vector_store_type,
                "vector_db_initialized": True,
                "embedding_model": self.embedding_model.model_name if hasattr(self.embedding_model, 'model_name') else "unknown"
            })
        else:
            stats.update({
                "vector_store_type": self.vector_store_type,
                "vector_db_initialized": False
            })

        return stats

    def search_knowledge_base(self, query: str, **kwargs) -> List[Dict[str, Any]]:
        """直接搜索知识库"""
        category = kwargs.get("category")
        tags = kwargs.get("tags")
        limit = kwargs.get("limit", 50)

        return self.knowledge_store.search_documents(query, category, tags, limit)

    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """根据ID获取文档"""
        return self.knowledge_store.get_document(doc_id)

    def export_knowledge_base(self, output_file: str = None) -> str:
        """导出知识库"""
        return self.knowledge_store.export_knowledge_base(output_file)

    def rebuild_knowledge_base_index(self) -> None:
        """重建知识库索引"""
        self.knowledge_store.rebuild_index()
        # 重新构建向量数据库
        if self.is_initialized:
            self._build_vector_database()
