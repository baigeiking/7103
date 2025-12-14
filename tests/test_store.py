"""
测试知识库存储模块
"""
import pytest
import json
from pathlib import Path
from src.store import KnowledgeStore, DocumentManager, StoreRAG


class TestKnowledgeStore:
    """测试知识库存储"""
    
    def test_init(self, temp_dir):
        """测试初始化"""
        store = KnowledgeStore(temp_dir)
        assert store.store_path.exists()
        assert (store.store_path / "documents").exists()
    
    def test_init_existing_store(self, temp_dir):
        """测试初始化已存在的知识库"""
        # 第一次初始化
        store1 = KnowledgeStore(temp_dir)
        doc_id = store1.add_document({
            "title": "测试",
            "category": "ppt",
            "content": "内容",
            "tags": [],
            "summary": "",
            "metadata": {}
        }, "ppt")
        
        # 第二次初始化应该加载现有数据
        store2 = KnowledgeStore(temp_dir)
        doc = store2.get_document(doc_id)
        assert doc is not None
        assert doc["title"] == "测试"
    
    def test_add_document(self, temp_dir):
        """测试添加文档"""
        store = KnowledgeStore(temp_dir)
        
        doc = {
            "title": "测试文档",
            "category": "ppt",
            "content": "测试内容",
            "tags": ["测试"],
            "summary": "测试摘要",
            "metadata": {}
        }
        
        doc_id = store.add_document(doc, "ppt")
        assert doc_id is not None
        assert doc_id.startswith("ppt_")
    
    def test_get_document(self, temp_dir, sample_documents):
        """测试获取文档"""
        store = KnowledgeStore(temp_dir)
        
        # 添加文档
        doc_id = store.add_document(sample_documents[0], "ppt")
        
        # 获取文档
        retrieved = store.get_document(doc_id)
        assert retrieved is not None
        assert retrieved["title"] == sample_documents[0]["title"]
    
    def test_get_document_not_found(self, temp_dir):
        """测试获取不存在的文档"""
        store = KnowledgeStore(temp_dir)
        result = store.get_document("nonexistent_id")
        assert result is None
    
    def test_update_document(self, temp_dir, sample_documents):
        """测试更新文档"""
        store = KnowledgeStore(temp_dir)
        
        doc_id = store.add_document(sample_documents[0], "ppt")
        
        updates = {"title": "更新后的标题"}
        success = store.update_document(doc_id, updates)
        
        assert success
        updated = store.get_document(doc_id)
        assert updated["title"] == "更新后的标题"
    
    def test_delete_document(self, temp_dir, sample_documents):
        """测试删除文档"""
        store = KnowledgeStore(temp_dir)
        
        doc_id = store.add_document(sample_documents[0], "ppt")
        success = store.delete_document(doc_id)
        
        assert success
        assert store.get_document(doc_id) is None
    
    def test_search_documents(self, temp_dir, sample_documents):
        """测试搜索文档"""
        store = KnowledgeStore(temp_dir)
        
        # 添加多个文档
        for doc in sample_documents:
            store.add_document(doc, doc["category"])
        
        # 搜索
        results = store.search_documents("机器学习", limit=10)
        assert len(results) > 0
    
    def test_get_documents_by_category(self, temp_dir, sample_documents):
        """测试按类别获取文档"""
        store = KnowledgeStore(temp_dir)
        
        for doc in sample_documents:
            store.add_document(doc, doc["category"])
        
        ppt_docs = store.get_documents_by_category("ppt")
        assert len(ppt_docs) > 0
        assert all(doc["category"] == "ppt" for doc in ppt_docs)
    
    def test_get_statistics(self, temp_dir, sample_documents):
        """测试获取统计信息"""
        store = KnowledgeStore(temp_dir)
        
        for doc in sample_documents:
            store.add_document(doc, doc["category"])
        
        stats = store.get_statistics()
        assert stats["total_documents"] == len(sample_documents)
        assert "categories" in stats
        assert stats["total_tokens"] > 0
    
    def test_export_knowledge_base(self, temp_dir, sample_documents):
        """测试导出知识库"""
        store = KnowledgeStore(temp_dir)
        
        for doc in sample_documents:
            store.add_document(doc, doc["category"])
        
        export_file = Path(temp_dir) / "export.json"
        result = store.export_knowledge_base(str(export_file))
        
        assert export_file.exists()
        with open(export_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data["documents"]) == len(sample_documents)
    
    def test_export_knowledge_base_default_filename(self, temp_dir, sample_documents):
        """测试导出知识库使用默认文件名"""
        store = KnowledgeStore(temp_dir)
        
        for doc in sample_documents:
            store.add_document(doc, doc["category"])
        
        # 不指定文件名，使用默认
        result = store.export_knowledge_base()
        
        assert Path(result).exists()
        assert "knowledge_base_export_" in result
    
    def test_import_knowledge_base(self, temp_dir, sample_documents):
        """测试导入知识库"""
        # 先导出
        store1 = KnowledgeStore(temp_dir)
        for doc in sample_documents:
            store1.add_document(doc, doc["category"])
        
        export_file = Path(temp_dir) / "export.json"
        store1.export_knowledge_base(str(export_file))
        
        # 创建新的知识库并导入
        temp_dir2 = Path(temp_dir) / "store2"
        temp_dir2.mkdir()
        store2 = KnowledgeStore(str(temp_dir2))
        
        count = store2.import_knowledge_base(str(export_file))
        assert count == len(sample_documents)
        assert store2.kb_index["total_documents"] == len(sample_documents)
    
    def test_import_knowledge_base_invalid_format(self, temp_dir):
        """测试导入无效格式的知识库"""
        store = KnowledgeStore(temp_dir)
        
        # 创建无效格式的文件
        invalid_file = Path(temp_dir) / "invalid.json"
        with open(invalid_file, "w") as f:
            json.dump({"invalid": "data"}, f)
        
        count = store.import_knowledge_base(str(invalid_file))
        assert count == 0
    
    def test_import_knowledge_base_file_not_found(self, temp_dir):
        """测试导入不存在的文件"""
        store = KnowledgeStore(temp_dir)
        count = store.import_knowledge_base("nonexistent.json")
        assert count == 0
    
    def test_rebuild_index(self, temp_dir, sample_documents):
        """测试重建索引"""
        store = KnowledgeStore(temp_dir)
        
        # 添加文档
        for doc in sample_documents:
            store.add_document(doc, doc["category"])
        
        original_count = store.kb_index["total_documents"]
        
        # 重建索引
        store.rebuild_index()
        
        assert store.kb_index["total_documents"] == original_count
    
    def test_add_document_invalid_category(self, temp_dir):
        """测试添加无效类别的文档"""
        store = KnowledgeStore(temp_dir)
        
        doc = {
            "title": "测试",
            "content": "内容",
            "tags": [],
            "summary": "",
            "metadata": {}
        }
        
        with pytest.raises(ValueError, match="不支持的类别"):
            store.add_document(doc, "invalid_category")
    
    def test_add_document_missing_id(self, temp_dir):
        """测试添加缺少必需字段的文档"""
        store = KnowledgeStore(temp_dir)
        
        # 缺少content字段
        doc = {
            "id": "test_001",
            "title": "测试",
            "category": "ppt",
            "tags": [],
            "summary": "",
            "metadata": {}
        }
        
        with pytest.raises(ValueError, match="文档必须包含content字段"):
            store.add_document(doc, "ppt")
    
    def test_add_document_update_existing(self, temp_dir, sample_documents):
        """测试更新已存在的文档"""
        store = KnowledgeStore(temp_dir)
        
        # 第一次添加
        doc = sample_documents[0].copy()
        doc_id = store.add_document(doc, "ppt")
        
        original_count = store.kb_index["total_documents"]
        
        # 再次添加相同ID的文档（应该更新而不是新增）
        doc["title"] = "更新后的标题"
        doc["id"] = doc_id
        store.add_document(doc, "ppt")
        
        # 文档总数不应该增加
        assert store.kb_index["total_documents"] == original_count
        
        # 验证文档已更新
        updated_doc = store.get_document(doc_id)
        assert updated_doc["title"] == "更新后的标题"
    
    def test_search_documents_with_tags(self, temp_dir, sample_documents):
        """测试按标签搜索文档"""
        store = KnowledgeStore(temp_dir)
        
        for doc in sample_documents:
            store.add_document(doc, doc["category"])
        
        # 搜索特定标签
        results = store.search_documents(tags=["AI"], limit=10)
        assert len(results) > 0
        assert all("AI" in doc.get("tags", []) for doc in results)
    
    def test_search_documents_with_category_and_query(self, temp_dir, sample_documents):
        """测试组合搜索（类别+查询）"""
        store = KnowledgeStore(temp_dir)
        
        for doc in sample_documents:
            store.add_document(doc, doc["category"])
        
        results = store.search_documents(query="机器学习", category="ppt", limit=10)
        assert all(doc["category"] == "ppt" for doc in results)
    
    def test_update_document_not_found(self, temp_dir):
        """测试更新不存在的文档"""
        store = KnowledgeStore(temp_dir)
        
        success = store.update_document("nonexistent_id", {"title": "新标题"})
        assert success is False
    
    def test_delete_document_not_found(self, temp_dir):
        """测试删除不存在的文档"""
        store = KnowledgeStore(temp_dir)
        
        success = store.delete_document("nonexistent_id")
        assert success is False
    
    def test_get_all_documents(self, temp_dir, sample_documents):
        """测试获取所有文档索引"""
        store = KnowledgeStore(temp_dir)
        
        for doc in sample_documents:
            store.add_document(doc, doc["category"])
        
        all_docs = store.get_all_documents()
        assert len(all_docs) == len(sample_documents)
        assert isinstance(all_docs, list)


class TestDocumentManager:
    """测试文档管理器"""
    
    def test_init(self, sample_data_dir, temp_dir):
        """测试初始化"""
        manager = DocumentManager(sample_data_dir, temp_dir)
        assert manager.processed_data_path.exists()
        assert manager.knowledge_store is not None
    
    def test_migrate_from_processed(self, sample_data_dir, temp_dir):
        """测试从processed数据迁移"""
        manager = DocumentManager(sample_data_dir, temp_dir)
        stats = manager.migrate_from_processed()
        
        assert stats["total_files"] > 0
        assert stats["migrated_files"] > 0
        assert "categories" in stats
    
    def test_add_custom_document(self, temp_dir):
        """测试添加自定义文档"""
        manager = DocumentManager(store_path=temp_dir)
        
        doc_id = manager.add_custom_document(
            title="自定义文档",
            content="自定义内容",
            category="ebook",
            tags=["自定义", "测试"]
        )
        
        assert doc_id is not None
        doc = manager.get_document_by_id(doc_id)
        assert doc["title"] == "自定义文档"
    
    def test_batch_add_documents(self, temp_dir, sample_documents):
        """测试批量添加文档"""
        manager = DocumentManager(store_path=temp_dir)
        
        doc_ids = manager.batch_add_documents(sample_documents)
        assert len(doc_ids) == len(sample_documents)
        assert all(doc_id is not None for doc_id in doc_ids)
    
    def test_search_in_store(self, temp_dir, sample_documents):
        """测试在知识库中搜索"""
        manager = DocumentManager(store_path=temp_dir)
        manager.batch_add_documents(sample_documents)
        
        results = manager.search_in_store("机器学习", limit=5)
        assert len(results) > 0
    
    def test_get_store_statistics(self, temp_dir, sample_documents):
        """测试获取知识库统计"""
        manager = DocumentManager(store_path=temp_dir)
        manager.batch_add_documents(sample_documents)
        
        stats = manager.get_store_statistics()
        assert stats["total_documents"] == len(sample_documents)
    
    def test_get_all_documents(self, temp_dir, sample_documents):
        """测试获取所有文档"""
        manager = DocumentManager(store_path=temp_dir)
        manager.batch_add_documents(sample_documents)
        
        # 通过知识库获取所有文档
        all_docs = manager.knowledge_store.get_all_documents()
        assert len(all_docs) == len(sample_documents)
    
    def test_list_categories(self, temp_dir, sample_documents):
        """测试列出所有类别"""
        manager = DocumentManager(store_path=temp_dir)
        manager.batch_add_documents(sample_documents)
        
        stats = manager.get_store_statistics()
        assert "categories" in stats
        assert len(stats["categories"]) > 0


class TestStoreRAG:
    """测试知识库RAG系统"""
    
    def test_init(self, temp_dir):
        """测试初始化"""
        rag = StoreRAG(temp_dir)
        assert rag.knowledge_store is not None
