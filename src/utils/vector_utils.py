"""
向量数据库工具
"""

import os
import pickle
from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
import numpy as np
from pathlib import Path

class VectorStore(ABC):
    """向量存储抽象基类"""

    @abstractmethod
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """添加文档"""
        pass

    @abstractmethod
    def similarity_search(self, query_vector: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """相似性搜索"""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """保存向量数据库"""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """加载向量数据库"""
        pass

class ChromaDBStore(VectorStore):
    """ChromaDB向量存储"""

    def __init__(self, collection_name: str = "rag_documents"):
        self.collection_name = collection_name
        self._client = None
        self._collection = None

    def _get_client(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.Client()
        return self._client

    def _get_collection(self):
        if self._collection is None:
            client = self._get_client()
            try:
                # 尝试获取现有集合
                self._collection = client.get_collection(name=self.collection_name)
            except:
                # 如果不存在，创建新集合
                self._collection = client.create_collection(name=self.collection_name)
        return self._collection

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        collection = self._get_collection()

        if not documents:
            return

        ids = []
        texts = []
        metadatas = []

        for i, doc in enumerate(documents):
            doc_id = doc.get("id", f"doc_{i}")
            content = doc.get("content", "")
            
            # 扁平化metadata，只保留简单类型
            metadata = {}
            for k, v in doc.items():
                if k == "content":
                    continue
                
                # 转换为ChromaDB支持的类型
                if isinstance(v, (str, int, float, bool)) or v is None:
                    metadata[k] = v
                elif isinstance(v, list):
                    # 列表转换为逗号分隔的字符串
                    metadata[k] = ",".join(str(item) for item in v)
                elif isinstance(v, dict):
                    # 字典转换为JSON字符串
                    import json
                    metadata[k] = json.dumps(v, ensure_ascii=False)
                else:
                    # 其他类型转换为字符串
                    metadata[k] = str(v)

            ids.append(doc_id)
            texts.append(content)
            metadatas.append(metadata)

        # 分批添加文档
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i:i+batch_size]
            batch_texts = texts[i:i+batch_size]
            batch_metadatas = metadatas[i:i+batch_size]

            collection.add(
                ids=batch_ids,
                documents=batch_texts,
                metadatas=batch_metadatas
            )

    def similarity_search(self, query_vector: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        collection = self._get_collection()

        try:
            results = collection.query(
                query_embeddings=[query_vector.tolist()],
                n_results=k
            )

            documents = []
            if results['documents'] and results['documents'][0]:
                for i in range(len(results['documents'][0])):
                    doc = {
                        "content": results['documents'][0][i],
                        "metadata": results['metadatas'][0][i] if results['metadatas'] and results['metadatas'][0] else {},
                        "distance": results['distances'][0][i] if results['distances'] and results['distances'][0] else 0.0
                    }
                    documents.append(doc)

            return documents

        except Exception as e:
            print(f"ChromaDB搜索出错: {str(e)}")
            return []

    def save(self, path: str) -> None:
        """ChromaDB会自动持久化，这里可以复制整个目录"""
        import shutil
        ensure_dir(path)
        # ChromaDB的数据存储在特定目录，这里简化处理
        pass

    def load(self, path: str) -> None:
        """加载已有的ChromaDB集合"""
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=path)
            self._collection = self._client.get_collection(name=self.collection_name)
        except Exception as e:
            print(f"加载ChromaDB失败: {str(e)}")
            self._client = chromadb.Client()

class FAISSStore(VectorStore):
    """FAISS向量存储"""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.vectors = None
        self.documents = []
        self.index = None
        self._build_index()

    def _build_index(self):
        import faiss
        self.index = faiss.IndexFlatL2(self.dimension)

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        if not documents:
            return

        for doc in documents:
            content = doc.get("content", "")
            vector = doc.get("vector")

            if vector is not None:
                vector = np.array(vector).astype('float32').reshape(1, -1)
                self.index.add(vector)
                self.documents.append(doc)

    def similarity_search(self, query_vector: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        if self.index.ntotal == 0:
            return []

        query_vector = np.array(query_vector).astype('float32').reshape(1, -1)
        k = min(k, self.index.ntotal)

        try:
            distances, indices = self.index.search(query_vector, k)

            results = []
            for i, idx in enumerate(indices[0]):
                if idx < len(self.documents):
                    doc = self.documents[idx].copy()
                    doc["distance"] = float(distances[0][i])
                    results.append(doc)

            return results

        except Exception as e:
            print(f"FAISS搜索出错: {str(e)}")
            return []

    def save(self, path: str) -> None:
        """保存FAISS索引和文档"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # 保存FAISS索引
        import faiss
        faiss.write_index(self.index, str(path / "index.faiss"))

        # 保存文档
        with open(path / "documents.pkl", 'wb') as f:
            pickle.dump(self.documents, f)

    def load(self, path: str) -> None:
        """加载FAISS索引和文档"""
        path = Path(path)

        try:
            # 加载FAISS索引
            import faiss
            self.index = faiss.read_index(str(path / "index.faiss"))

            # 加载文档
            with open(path / "documents.pkl", 'rb') as f:
                self.documents = pickle.load(f)

        except Exception as e:
            print(f"加载FAISS失败: {str(e)}")
            self._build_index()

class SimpleEmbeddingModel:
    """简单的嵌入模型"""

    def __init__(self, model_name: str = None):
        # 默认使用免费的轻量级模型
        if model_name is None:
            try:
                from ..config import load_env_config
                env_config = load_env_config()
                model_name = env_config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
            except:
                model_name = "sentence-transformers/all-MiniLM-L6-v2"

        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"正在加载嵌入模型: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
                print(f"✅ 嵌入模型加载成功")
            except ImportError as e:
                print(f"❌ 错误: 未安装sentence-transformers库")
                print(f"   请运行: pip install sentence-transformers")
                print(f"   使用随机向量作为替代（仅用于测试）")
                self._model = None
            except Exception as e:
                print(f"❌ 加载嵌入模型失败: {str(e)}")
                print(f"   模型名称: {self.model_name}")
                print(f"   使用随机向量作为替代（仅用于测试）")
                self._model = None
        return self._model

    def encode(self, texts: List[str]) -> np.ndarray:
        """将文本编码为向量"""
        model = self._get_model()

        if model is not None:
            return model.encode(texts)
        else:
            # 如果没有安装sentence-transformers，返回随机向量
            return np.random.random((len(texts), 384)).astype('float32')

def get_vector_store(
    store_type: str = "chromadb",
    **kwargs
) -> VectorStore:
    """获取向量存储实例"""

    if store_type.lower() == "chromadb":
        return ChromaDBStore(
            collection_name=kwargs.get("collection_name", "rag_documents")
        )
    elif store_type.lower() == "faiss":
        return FAISSStore(
            dimension=kwargs.get("dimension", 384)
        )
    else:
        raise ValueError(f"不支持的向量存储类型: {store_type}")

def ensure_dir(path: str) -> None:
    """确保目录存在"""
    Path(path).mkdir(parents=True, exist_ok=True)

# 默认嵌入模型
_default_embedding_model = None

def get_default_embedding_model():
    """获取默认的嵌入模型"""
    global _default_embedding_model

    if _default_embedding_model is None:
        from ..config import load_env_config
        env_config = load_env_config()
        model_name = env_config.get("embedding_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        _default_embedding_model = SimpleEmbeddingModel(model_name)

    return _default_embedding_model
