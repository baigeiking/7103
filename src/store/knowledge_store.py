"""
知识库管理器
"""

import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

from ..utils import read_json, write_json, ensure_dir
from ..config import get_config

class KnowledgeStore:
    """知识库管理器"""

    def __init__(self, store_path: str = None):
        if store_path is None:
            config = get_config()
            store_path = Path(config["paths"]["root"]) / "store"

        self.store_path = Path(store_path)
        self.ensure_structure()

        self.documents_dir = self.store_path / "documents"
        self.embeddings_dir = self.store_path / "embeddings"
        self.metadata_dir = self.store_path / "metadata"
        self.kb_index = self._create_default_index()
        self.refresh_index()

    def ensure_structure(self):
        """确保知识库目录结构存在"""
        directories = [
            self.store_path,
            self.store_path / "documents",
            self.store_path / "documents" / "ppt",
            self.store_path / "documents" / "exam",
            self.store_path / "documents" / "ebook",
            self.store_path / "embeddings",
            self.store_path / "metadata"
        ]

        for directory in directories:
            ensure_dir(directory)

    def _create_default_index(self, created_at: Optional[str] = None) -> Dict[str, Any]:
        """创建默认索引结构（仅保存在内存中）"""
        timestamp = created_at or datetime.now().isoformat()
        return {
            "version": "1.0",
            "created_at": timestamp,
            "updated_at": timestamp,
            "total_documents": 0,
            "categories": {"ppt": 0, "exam": 0, "ebook": 0},
            "document_index": [],
            "statistics": {
                "total_tokens": 0,
                "avg_tokens_per_doc": 0,
                "last_processed": None
            }
        }

    def refresh_index(self):
        """重新扫描磁盘，刷新内存索引"""
        previous_created = getattr(self, "kb_index", {}).get("created_at") if hasattr(self, "kb_index") else None
        self.kb_index = self._build_index_from_files(previous_created)

    def _build_index_from_files(self, created_at: Optional[str] = None) -> Dict[str, Any]:
        """根据documents目录下的JSON文件重建索引"""
        kb_index = self._create_default_index(created_at)

        for category in ["ppt", "exam", "ebook"]:
            category_dir = self.documents_dir / category
            if not category_dir.exists():
                continue

            for doc_file in category_dir.glob("*.json"):
                try:
                    doc = read_json(doc_file)
                except Exception as exc:
                    print(f"读取文档 {doc_file} 时出错: {exc}")
                    continue

                doc_id = doc.get("id") or doc_file.stem
                metadata = doc.get("metadata", {})
                relative_path = doc_file.relative_to(self.store_path).as_posix()
                created_ts = metadata.get("created_at", datetime.now().isoformat())

                index_entry = {
                    "id": doc_id,
                    "title": doc.get("title", ""),
                    "category": category,
                    "file_path": relative_path,
                    "tags": doc.get("tags", []),
                    "summary": doc.get("summary", ""),
                    "token_count": metadata.get("token_count", 0),
                    "created_at": created_ts
                }

                kb_index["document_index"].append(index_entry)
                kb_index["categories"][category] += 1
                kb_index["total_documents"] += 1

        self._update_statistics(kb_index)
        kb_index["updated_at"] = datetime.now().isoformat()
        return kb_index

    def add_document(self, document: Dict[str, Any], category: str = None) -> str:
        """添加文档到知识库"""
        if category is None:
            category = document.get("category", "ebook")

        if category not in ["ppt", "exam", "ebook"]:
            raise ValueError(f"不支持的类别: {category}")

        # 生成文档ID
        doc_id = document.get("id") or self._generate_doc_id(category)
        document["id"] = doc_id

        # 确保文档有必要的字段
        self._ensure_document_fields(document)

        # 保存文档文件
        doc_file = self.documents_dir / category / f"{doc_id}.json"
        write_json(document, doc_file)

        # 刷新内存索引
        self.refresh_index()

        return doc_id

    def _ensure_document_fields(self, document: Dict[str, Any]):
        """确保文档包含必要字段"""
        # 必需字段
        if "id" not in document:
            raise ValueError("文档必须包含id字段")
        if "content" not in document:
            raise ValueError("文档必须包含content字段")

        # 默认字段
        document.setdefault("title", "")
        document.setdefault("category", "ebook")
        document.setdefault("tags", [])
        document.setdefault("summary", "")
        document.setdefault("metadata", {})

        # 元数据字段
        metadata = document["metadata"]
        metadata.setdefault("created_at", datetime.now().isoformat())
        metadata.setdefault("token_count", len(document["content"]) // 2)  # 简单估算
        metadata.setdefault("difficulty", "medium")

    def _generate_doc_id(self, category: str) -> str:
        """生成文档ID"""
        timestamp = int(time.time() * 1000)
        return f"{category}_{timestamp}"

    def _update_statistics(self, kb_index: Optional[Dict[str, Any]] = None):
        """更新统计信息"""
        target_index = kb_index if kb_index is not None else self.kb_index

        total_tokens = 0
        for doc_info in target_index["document_index"]:
            total_tokens += doc_info.get("token_count", 0)

        target_index["statistics"]["total_tokens"] = total_tokens
        target_index["statistics"]["avg_tokens_per_doc"] = (
            total_tokens / target_index["total_documents"]
            if target_index["total_documents"] > 0 else 0
        )
        target_index["statistics"]["last_processed"] = datetime.now().isoformat()

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """根据ID获取文档"""
        # 从索引中查找文档信息
        doc_info = next((doc for doc in self.kb_index["document_index"] if doc["id"] == doc_id), None)

        if not doc_info:
            return None

        # 读取文档文件
        doc_file = self.store_path / doc_info["file_path"]
        if doc_file.exists():
            return read_json(doc_file)

        return None

    def search_documents(self, query: str = None, category: str = None,
                        tags: List[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """搜索文档"""
        results = []

        for doc_info in self.kb_index["document_index"]:
            # 类别过滤
            if category and doc_info["category"] != category:
                continue

            # 标签过滤
            if tags:
                doc_tags = set(doc_info.get("tags", []))
                if not any(tag in doc_tags for tag in tags):
                    continue

            # 文本搜索（简单匹配）
            if query:
                # 读取文档内容进行搜索
                doc = self.get_document(doc_info["id"])
                if doc:
                    content = doc.get("content", "").lower()
                    title = doc.get("title", "").lower()
                    summary = doc.get("summary", "").lower()

                    if (query.lower() in content or
                        query.lower() in title or
                        query.lower() in summary):
                        results.append(doc_info)
            else:
                results.append(doc_info)

            # 限制结果数量
            if len(results) >= limit:
                break

        return results

    def get_documents_by_category(self, category: str) -> List[Dict[str, Any]]:
        """按类别获取文档"""
        return self.search_documents(category=category)

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """获取所有文档索引"""
        return self.kb_index["document_index"].copy()

    def update_document(self, doc_id: str, updates: Dict[str, Any]) -> bool:
        """更新文档"""
        doc = self.get_document(doc_id)
        if not doc:
            return False

        # 更新文档内容
        doc.update(updates)

        # 确保必要字段
        self._ensure_document_fields(doc)

        # 保存文档
        category = doc["category"]
        doc_file = self.documents_dir / category / f"{doc_id}.json"
        write_json(doc, doc_file)

        # 刷新索引
        self.refresh_index()

        return True

    def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        # 从索引中查找
        doc_info = next((doc for doc in self.kb_index["document_index"] if doc["id"] == doc_id), None)

        if not doc_info:
            return False

        # 删除文档文件
        doc_file = self.store_path / doc_info["file_path"]
        if doc_file.exists():
            doc_file.unlink()

        # 刷新索引
        self.refresh_index()

        return True

    def get_statistics(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        stats = self.kb_index["statistics"].copy()
        stats.update({
            "total_documents": self.kb_index["total_documents"],
            "categories": self.kb_index["categories"].copy(),
            "store_path": str(self.store_path),
            "last_updated": self.kb_index["updated_at"]
        })
        return stats

    def rebuild_index(self):
        """重建知识库索引"""
        print("正在重建知识库索引...")
        self.refresh_index()
        print(f"索引重建完成，共 {self.kb_index['total_documents']} 个文档")

    def export_knowledge_base(self, output_file: str = None) -> str:
        """导出知识库"""
        import os
        from pathlib import Path

        # 创建导出目录
        export_dir = Path("exports")
        export_dir.mkdir(exist_ok=True)

        # 创建knowledge_base子目录
        kb_dir = export_dir / "knowledge_base"
        kb_dir.mkdir(exist_ok=True)

        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"knowledge_base_export_{timestamp}.json"

        # 如果只提供了文件名，则放到exports/knowledge_base目录下
        if not os.path.dirname(output_file):
            output_file = kb_dir / output_file

        self.refresh_index()

        export_data = {
            "export_info": {
                "version": "1.0",
                "exported_at": datetime.now().isoformat(),
                "total_documents": self.kb_index["total_documents"]
            },
            "kb_index": self.kb_index,
            "documents": []
        }

        # 导出所有文档
        for doc_info in self.kb_index["document_index"]:
            doc = self.get_document(doc_info["id"])
            if doc:
                export_data["documents"].append(doc)

        output_path = Path(output_file)
        write_json(export_data, output_path)
        print(f"知识库已导出到: {output_path}")
        return str(output_path)

    def import_knowledge_base(self, import_file: str) -> int:
        """导入知识库"""
        print(f"正在导入知识库: {import_file}")

        try:
            import_data = read_json(import_file)

            if "documents" not in import_data:
                raise ValueError("导入文件格式不正确，缺少documents字段")

            imported_count = 0
            for doc in import_data["documents"]:
                try:
                    self.add_document(doc)
                    imported_count += 1
                except Exception as e:
                    print(f"导入文档 {doc.get('id', 'unknown')} 时出错: {str(e)}")

            print(f"知识库导入完成，成功导入 {imported_count} 个文档")
            return imported_count

        except Exception as e:
            print(f"导入知识库失败: {str(e)}")
            return 0
