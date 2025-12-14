"""
RAG系统基类
"""

import json
import pickle
import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

class BaseRAG(ABC):
    """RAG系统基类"""

    def __init__(self, data_path: str = None):
        self.data_path = Path(data_path) if data_path else None
        self.processed_data = {}
        self._cache_file = None
        self._data_hash = None

    @abstractmethod
    def retrieve(self, query: str, **kwargs) -> List[Dict[str, Any]]:
        """检索相关文档"""
        pass

    @abstractmethod
    def generate_answer(self, query: str, retrieved_docs: List[Dict[str, Any]], **kwargs) -> str:
        """生成答案"""
        pass

    @abstractmethod
    def initialize(self, data_path: str = None) -> None:
        """初始化RAG系统"""
        pass

    def query(self, question: str, **kwargs) -> Dict[str, Any]:
        """统一的查询接口"""
        try:
            # 检索相关文档
            retrieved_docs = self.retrieve(question, **kwargs)

            # 生成答案
            answer = self.generate_answer(question, retrieved_docs, **kwargs)

            return {
                "question": question,
                "answer": answer,
                "retrieved_docs": retrieved_docs,
                "doc_count": len(retrieved_docs),
                "success": True
            }

        except Exception as e:
            return {
                "question": question,
                "answer": f"处理查询时出错: {str(e)}",
                "retrieved_docs": [],
                "doc_count": 0,
                "success": False,
                "error": str(e)
            }

    def _calculate_data_hash(self, data_path: Path) -> str:
        """计算数据目录的哈希值（基于文件修改时间）"""
        hash_md5 = hashlib.md5()
        
        # 收集所有JSON文件的修改时间
        file_info = []
        for subdir in ["ppt", "exam", "ebook"]:
            subdir_path = data_path / subdir
            if subdir_path.exists():
                for json_file in sorted(subdir_path.glob("**/*.json")):
                    if json_file.name != "summary.json":
                        try:
                            mtime = json_file.stat().st_mtime
                            file_info.append(f"{json_file}:{mtime}")
                        except:
                            pass
        
        # 计算哈希
        hash_md5.update("".join(file_info).encode())
        return hash_md5.hexdigest()

    def _get_cache_path(self, data_path: Path) -> Path:
        """获取缓存文件路径"""
        cache_dir = data_path / ".cache"
        cache_dir.mkdir(exist_ok=True)
        return cache_dir / "processed_data.pkl"

    def _load_from_cache(self, data_path: Path) -> Optional[Dict[str, List[Dict]]]:
        """从缓存加载数据"""
        cache_file = self._get_cache_path(data_path)
        
        if not cache_file.exists():
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            
            # 检查哈希值是否匹配
            current_hash = self._calculate_data_hash(data_path)
            if cache_data.get("hash") == current_hash:
                print("✅ 从缓存加载数据（数据未变化）")
                return cache_data.get("data")
            else:
                print("⚠️  数据已更新，缓存失效")
                return None
                
        except Exception as e:
            print(f"⚠️  加载缓存失败: {str(e)}")
            return None

    def _save_to_cache(self, data_path: Path, processed_data: Dict[str, List[Dict]]) -> None:
        """保存数据到缓存"""
        try:
            cache_file = self._get_cache_path(data_path)
            data_hash = self._calculate_data_hash(data_path)
            
            cache_data = {
                "hash": data_hash,
                "data": processed_data
            }
            
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            
            print("💾 数据已缓存")
        except Exception as e:
            print(f"⚠️  保存缓存失败: {str(e)}")

    def load_processed_data(self, data_path: str = None, use_cache: bool = True) -> Dict[str, List[Dict]]:
        """加载预处理的数据（支持缓存）"""
        data_path = Path(data_path or self.data_path)
        if not data_path or not data_path.exists():
            return {}

        # 尝试从缓存加载
        if use_cache:
            cached_data = self._load_from_cache(data_path)
            if cached_data is not None:
                self.processed_data = cached_data
                self._data_hash = self._calculate_data_hash(data_path)
                return cached_data

        print("📂 从文件加载数据...")
        processed_data = {
            "ppt": [],
            "exam": [],
            "ebook": []
        }

        # 遍历所有子目录，加载JSON文件
        for subdir in ["ppt", "exam", "ebook"]:
            subdir_path = data_path / subdir
            if subdir_path.exists():
                for json_file in subdir_path.glob("**/*.json"):
                    if json_file.name != "summary.json":  # 跳过总结文件
                        try:
                            with open(json_file, 'r', encoding='utf-8') as f:
                                data = json.load(f)
                                processed_data[subdir].append(data)
                        except Exception as e:
                            print(f"加载文件 {json_file} 时出错: {str(e)}")

        self.processed_data = processed_data
        self._data_hash = self._calculate_data_hash(data_path)
        
        # 保存到缓存
        if use_cache:
            self._save_to_cache(data_path, processed_data)
        
        return processed_data

    def get_data_summary(self) -> Dict[str, Any]:
        """获取数据摘要"""
        if not self.processed_data:
            return {"error": "数据未加载"}

        summary = {}
        total_docs = 0

        for data_type, docs in self.processed_data.items():
            summary[data_type] = len(docs)
            total_docs += len(docs)

        summary["total"] = total_docs
        return summary

    def get_file_list(self, data_type: str = None) -> List[str]:
        """获取文件列表"""
        if not self.processed_data:
            return []

        if data_type and data_type in self.processed_data:
            return [doc.get("index", "") for doc in self.processed_data[data_type]]

        # 如果没有指定类型，返回所有文件
        all_files = []
        for docs in self.processed_data.values():
            all_files.extend([doc.get("index", "") for doc in docs])

        return all_files

    def search_by_tag(self, tag: str, data_type: str = None) -> List[Dict[str, Any]]:
        """按标签搜索"""
        if not self.processed_data:
            return []

        results = []
        search_data = []

        if data_type and data_type in self.processed_data:
            search_data = self.processed_data[data_type]
        else:
            for docs in self.processed_data.values():
                search_data.extend(docs)

        for doc in search_data:
            doc_tags = doc.get("tag", "").lower()
            if tag.lower() in doc_tags:
                results.append(doc)

        return results

    def get_doc_by_index(self, index: str) -> Optional[Dict[str, Any]]:
        """根据索引获取文档"""
        if not self.processed_data:
            return None

        for docs in self.processed_data.values():
            for doc in docs:
                if doc.get("index") == index:
                    return doc

        return None
