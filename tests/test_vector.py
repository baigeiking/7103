"""
测试向量工具模块
"""
import pytest
import numpy as np
from pathlib import Path
from src.utils.vector_utils import (
    get_vector_store,
    SimpleEmbeddingModel,
    get_default_embedding_model,
    ChromaDBStore,
    FAISSStore
)


class TestSimpleEmbeddingModel:
    """测试简单嵌入模型"""
    
    def test_init_default(self):
        """测试默认初始化"""
        model = SimpleEmbeddingModel()
        assert model.model_name is not None
    
    def test_init_with_model_name(self):
        """测试指定模型名称初始化"""
        model = SimpleEmbeddingModel("test-model")
        assert model.model_name == "test-model"
    
    def test_encode_texts(self):
        """测试编码文本"""
        model = SimpleEmbeddingModel()
        texts = ["Hello world", "Test text"]
        vectors = model.encode(texts)
        
        assert isinstance(vectors, np.ndarray)
        assert vectors.shape[0] == len(texts)
        assert vectors.shape[1] > 0  # 向量维度
    
    def test_encode_empty_list(self):
        """测试编码空列表"""
        model = SimpleEmbeddingModel()
        vectors = model.encode([])
        assert vectors.shape[0] == 0
    
    def test_encode_single_text(self):
        """测试编码单个文本"""
        model = SimpleEmbeddingModel()
        vectors = model.encode(["Single text"])
        assert vectors.shape[0] == 1


class TestChromaDBStore:
    """测试ChromaDB存储"""
    
    def test_init(self):
        """测试初始化"""
        store = ChromaDBStore("test_collection")
        assert store.collection_name == "test_collection"
    
    def test_add_documents(self):
        """测试添加文档"""
        store = ChromaDBStore("test_add_docs")
        docs = [
            {"id": "doc1", "content": "Test content 1", "title": "Test 1"},
            {"id": "doc2", "content": "Test content 2", "title": "Test 2"}
        ]
        
        # 应该不抛出异常
        store.add_documents(docs)
    
    def test_add_empty_documents(self):
        """测试添加空文档列表"""
        store = ChromaDBStore("test_empty")
        store.add_documents([])
        # 应该不抛出异常
    
    def test_similarity_search(self):
        """测试相似性搜索"""
        store = ChromaDBStore("test_search")
        
        # 添加一些文档
        docs = [
            {"id": "doc1", "content": "Machine learning is great"},
            {"id": "doc2", "content": "Deep learning is powerful"}
        ]
        store.add_documents(docs)
        
        # 创建查询向量
        query_vector = np.random.random(384).astype('float32')
        
        # 搜索
        results = store.similarity_search(query_vector, k=2)
        assert isinstance(results, list)
    
    def test_batch_add_documents(self):
        """测试批量添加文档"""
        store = ChromaDBStore("test_batch")
        
        # 创建大量文档
        docs = [
            {"id": f"doc{i}", "content": f"Content {i}"}
            for i in range(150)  # 超过batch_size=100
        ]
        
        store.add_documents(docs)


class TestFAISSStore:
    """测试FAISS存储"""
    
    def test_init(self):
        """测试初始化"""
        store = FAISSStore(dimension=128)
        assert store.dimension == 128
        assert store.index is not None
    
    def test_add_documents(self):
        """测试添加文档"""
        store = FAISSStore(dimension=128)
        
        docs = [
            {
                "id": "doc1",
                "content": "Test content 1",
                "vector": np.random.random(128).tolist()
            },
            {
                "id": "doc2",
                "content": "Test content 2",
                "vector": np.random.random(128).tolist()
            }
        ]
        
        store.add_documents(docs)
        assert len(store.documents) == 2
    
    def test_add_empty_documents(self):
        """测试添加空文档列表"""
        store = FAISSStore()
        store.add_documents([])
        assert len(store.documents) == 0
    
    def test_similarity_search(self):
        """测试相似性搜索"""
        store = FAISSStore(dimension=128)
        
        # 添加文档
        docs = [
            {
                "id": f"doc{i}",
                "content": f"Content {i}",
                "vector": np.random.random(128).tolist()
            }
            for i in range(5)
        ]
        store.add_documents(docs)
        
        # 搜索
        query_vector = np.random.random(128)
        results = store.similarity_search(query_vector, k=3)
        
        assert len(results) <= 3
        assert all("distance" in doc for doc in results)
    
    def test_similarity_search_empty_index(self):
        """测试在空索引上搜索"""
        store = FAISSStore()
        query_vector = np.random.random(384)
        results = store.similarity_search(query_vector, k=5)
        assert results == []
    
    def test_save_and_load(self, temp_dir):
        """测试保存和加载"""
        store = FAISSStore(dimension=128)
        
        # 添加文档
        docs = [
            {
                "id": f"doc{i}",
                "content": f"Content {i}",
                "vector": np.random.random(128).tolist()
            }
            for i in range(3)
        ]
        store.add_documents(docs)
        
        # 保存
        save_path = Path(temp_dir) / "faiss_store"
        store.save(str(save_path))
        
        # 加载
        new_store = FAISSStore(dimension=128)
        new_store.load(str(save_path))
        
        assert len(new_store.documents) == 3
    
    def test_search_with_k_larger_than_total(self):
        """测试k大于总文档数的搜索"""
        store = FAISSStore(dimension=128)
        
        # 只添加2个文档
        docs = [
            {
                "id": f"doc{i}",
                "content": f"Content {i}",
                "vector": np.random.random(128).tolist()
            }
            for i in range(2)
        ]
        store.add_documents(docs)
        
        # 搜索k=10
        query_vector = np.random.random(128)
        results = store.similarity_search(query_vector, k=10)
        
        # 应该只返回2个结果
        assert len(results) == 2


class TestGetVectorStore:
    """测试获取向量存储"""
    
    def test_get_chromadb_store(self):
        """测试获取ChromaDB存储"""
        store = get_vector_store("chromadb", collection_name="test")
        assert isinstance(store, ChromaDBStore)
        assert store.collection_name == "test"
    
    def test_get_faiss_store(self):
        """测试获取FAISS存储"""
        store = get_vector_store("faiss", dimension=256)
        assert isinstance(store, FAISSStore)
        assert store.dimension == 256
    
    def test_get_invalid_store_type(self):
        """测试获取无效类型的存储"""
        with pytest.raises(ValueError):
            get_vector_store("invalid_type")
    
    def test_get_chromadb_default_params(self):
        """测试使用默认参数获取ChromaDB"""
        store = get_vector_store("chromadb")
        assert isinstance(store, ChromaDBStore)
    
    def test_get_faiss_default_params(self):
        """测试使用默认参数获取FAISS"""
        store = get_vector_store("faiss")
        assert isinstance(store, FAISSStore)
        assert store.dimension == 384


class TestDefaultEmbeddingModel:
    """测试默认嵌入模型"""
    
    def test_get_default_embedding_model(self):
        """测试获取默认嵌入模型"""
        model = get_default_embedding_model()
        assert model is not None
        assert isinstance(model, SimpleEmbeddingModel)
    
    def test_default_model_singleton(self):
        """测试默认模型是单例"""
        model1 = get_default_embedding_model()
        model2 = get_default_embedding_model()
        assert model1 is model2


class TestChromaDBStoreAdvanced:
    """测试ChromaDB高级功能"""
    
    def test_chromadb_save(self, temp_dir):
        """测试ChromaDB保存"""
        store = ChromaDBStore("test_collection")
        
        docs = [
            {"id": "doc1", "content": "测试内容1"},
            {"id": "doc2", "content": "测试内容2"}
        ]
        store.add_documents(docs)
        
        # ChromaDB的save方法是简化实现
        store.save(str(temp_dir))
    
    def test_chromadb_load_error(self, temp_dir):
        """测试ChromaDB加载错误处理"""
        store = ChromaDBStore("test_collection")
        
        # 尝试从不存在的路径加载
        nonexistent = Path(temp_dir) / "nonexistent"
        store.load(str(nonexistent))
        
        # 应该回退到内存客户端
        assert store._client is not None
    
    def test_chromadb_search_error_handling(self):
        """测试ChromaDB搜索错误处理"""
        store = ChromaDBStore("test_collection")
        
        # 在空集合上搜索
        query_vector = np.random.random(384)
        results = store.similarity_search(query_vector, k=5)
        
        # 应该返回空列表而不是抛出异常
        assert isinstance(results, list)


class TestFAISSStoreAdvanced:
    """测试FAISS高级功能"""
    
    def test_faiss_save_and_load(self, temp_dir):
        """测试FAISS保存和加载"""
        # 创建并保存
        store1 = FAISSStore(dimension=384)
        docs = [
            {"id": "doc1", "content": "内容1", "vector": np.random.random(384).tolist()},
            {"id": "doc2", "content": "内容2", "vector": np.random.random(384).tolist()}
        ]
        store1.add_documents(docs)
        
        save_path = Path(temp_dir) / "faiss_index"
        store1.save(str(save_path))
        
        # 加载
        store2 = FAISSStore(dimension=384)
        store2.load(str(save_path))
        
        assert store2.index.ntotal == 2
        assert len(store2.documents) == 2
    
    def test_faiss_load_error(self, temp_dir):
        """测试FAISS加载错误处理"""
        store = FAISSStore(dimension=384)
        
        # 尝试从不存在的路径加载
        nonexistent = Path(temp_dir) / "nonexistent"
        store.load(str(nonexistent))
        
        # 应该重建索引
        assert store.index is not None
        assert store.index.ntotal == 0
    
    def test_faiss_search_error_handling(self):
        """测试FAISS搜索错误处理"""
        store = FAISSStore(dimension=384)
        
        # 在空索引上搜索
        query_vector = np.random.random(384)
        results = store.similarity_search(query_vector, k=5)
        
        # 应该返回空列表
        assert results == []
    
    def test_faiss_add_documents_with_vector(self):
        """测试FAISS添加带向量的文档"""
        store = FAISSStore(dimension=384)
        
        docs = [
            {
                "id": "doc1",
                "content": "内容1",
                "vector": np.random.random(384).tolist(),
                "metadata": {"source": "test"}
            }
        ]
        
        store.add_documents(docs)
        assert store.index.ntotal == 1
        assert len(store.documents) == 1
    
    def test_faiss_search_with_distance(self):
        """测试FAISS搜索返回距离"""
        store = FAISSStore(dimension=384)
        
        # 添加文档
        vector1 = np.random.random(384)
        docs = [
            {"id": "doc1", "content": "内容1", "vector": vector1.tolist()}
        ]
        store.add_documents(docs)
        
        # 搜索
        results = store.similarity_search(vector1, k=1)
        
        assert len(results) == 1
        assert "distance" in results[0]
        assert results[0]["distance"] >= 0


class TestSimpleEmbeddingModelAdvanced:
    """测试SimpleEmbeddingModel高级功能"""
    
    def test_embedding_model_with_custom_name(self):
        """测试使用自定义模型名称"""
        model = SimpleEmbeddingModel("custom-model-name")
        assert model.model_name == "custom-model-name"
    
    def test_embedding_model_lazy_loading(self):
        """测试嵌入模型延迟加载"""
        model = SimpleEmbeddingModel()
        assert model._model is None
        
        # 第一次调用时加载
        vectors = model.encode(["test"])
        assert vectors.shape[0] == 1
    
    def test_embedding_model_fallback_to_random(self):
        """测试回退到随机向量"""
        model = SimpleEmbeddingModel()
        
        # 即使没有sentence-transformers，也应该返回向量
        vectors = model.encode(["text1", "text2"])
        assert vectors.shape == (2, 384)
        assert vectors.dtype == np.float32


class TestVectorStoreFactory:
    """测试向量存储工厂函数"""
    
    def test_get_chromadb_with_custom_collection(self):
        """测试获取自定义集合名的ChromaDB"""
        store = get_vector_store("chromadb", collection_name="custom_collection")
        assert isinstance(store, ChromaDBStore)
        assert store.collection_name == "custom_collection"
    
    def test_get_faiss_with_custom_dimension(self):
        """测试获取自定义维度的FAISS"""
        store = get_vector_store("faiss", dimension=512)
        assert isinstance(store, FAISSStore)
        assert store.dimension == 512
    
    def test_get_vector_store_case_insensitive(self):
        """测试向量存储类型不区分大小写"""
        store1 = get_vector_store("CHROMADB")
        store2 = get_vector_store("FAISS")
        
        assert isinstance(store1, ChromaDBStore)
        assert isinstance(store2, FAISSStore)
