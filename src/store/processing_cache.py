"""
文档处理缓存机制 - 跟踪已处理的文档，避免重复处理
"""

import json
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

class ProcessingCache:
    """文档处理缓存管理器"""

    def __init__(self, cache_file: str = None, documents_root: str = None):
        if cache_file is None:
            cache_file = "store/.processing_cache.json"

        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)

        self.documents_root = Path(documents_root) if documents_root else Path("store/documents")
        self.documents_root.mkdir(parents=True, exist_ok=True)

        self.cache_data = self._load_cache()

    def _load_cache(self) -> Dict[str, Any]:
        """加载缓存数据"""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                print(f"警告: 无法加载处理缓存，将重新创建: {str(e)}")

        return self._create_default_cache_data()

    def _save_cache(self):
        """保存缓存数据"""
        self.cache_data["last_updated"] = datetime.now().isoformat()

        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache_data, f, ensure_ascii=False, indent=2)
        except IOError as e:
            print(f"错误: 无法保存处理缓存: {str(e)}")

    def _get_file_hash(self, file_path: Path) -> str:
        """计算文件哈希值"""
        try:
            # 使用文件大小和修改时间作为快速哈希
            stat = file_path.stat()
            content = f"{file_path.name}_{stat.st_size}_{stat.st_mtime}"
            return hashlib.md5(content.encode()).hexdigest()
        except (OSError, IOError):
            # 如果无法获取文件状态，使用文件名作为哈希
            return hashlib.md5(str(file_path).encode()).hexdigest()

    def is_file_processed(self, file_path: Path, category: str) -> Optional[Dict[str, Any]]:
        """
        检查文件是否已处理

        Args:
            file_path: 文件路径
            category: 文件类别 (ppt, exam, ebook)

        Returns:
            如果已处理返回处理信息，否则返回None
        """
        file_key = self._relative_to_documents(file_path)
        processed_info = self.cache_data["processed_files"].get(file_key)

        if processed_info:
            # 如果之前标记成功但未生成内容，视为未处理
            if processed_info.get("success") and processed_info.get("num_items", 0) == 0:
                return None

            # 检查文件是否已修改
            current_hash = self._get_file_hash(file_path)
            if processed_info.get("file_hash") == current_hash:
                return processed_info
            else:
                # 文件已修改，需要重新处理
                print(f"检测到文件修改: {file_path}")
                return None

        return None

    def mark_file_processed(self, file_path: Path, category: str, success: bool,
                          error_message: str = None, num_items: int = 0):
        """
        标记文件处理状态

        Args:
            file_path: 文件路径
            category: 文件类别
            success: 是否处理成功
            error_message: 错误信息（如果失败）
            num_items: 处理的项目数量（如幻灯片数、题目数等）
        """
        file_key = self._relative_to_documents(file_path)

        processing_info = {
            "file_path": str(file_path),
            "category": category,
            "file_hash": self._get_file_hash(file_path),
            "processed_at": datetime.now().isoformat(),
            "success": success,
            "num_items": num_items,
            "error_message": error_message
        }

        self.cache_data["processed_files"][file_key] = processing_info

        # 更新统计信息
        if success:
            self.cache_data["total_processed"] += 1
        else:
            self.cache_data["total_failed"] += 1

        self._save_cache()

    def get_cache_statistics(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        categories = {"ppt": 0, "exam": 0, "ebook": 0}
        successful = 0
        failed = 0

        for file_info in self.cache_data["processed_files"].values():
            category = file_info.get("category", "unknown")
            if category in categories:
                categories[category] += 1

            if file_info.get("success", False):
                successful += 1
            else:
                failed += 1

        return {
            "total_processed": self.cache_data["total_processed"],
            "total_failed": self.cache_data["total_failed"],
            "categories": categories,
            "successful": successful,
            "failed": failed,
            "cache_created": self.cache_data.get("created_at"),
            "last_updated": self.cache_data.get("last_updated")
        }

    def clear_cache(self):
        """清空缓存"""
        self.cache_data = self._create_default_cache_data()
        self._save_cache()
        print("处理缓存已清空")

    def remove_file_from_cache(self, file_path: Path):
        """从缓存中移除特定文件"""
        file_key = self._relative_to_documents(file_path)
        if file_key in self.cache_data["processed_files"]:
            processing_info = self.cache_data["processed_files"][file_key]
            if processing_info.get("success", False):
                self.cache_data["total_processed"] -= 1
            else:
                self.cache_data["total_failed"] -= 1

            del self.cache_data["processed_files"][file_key]
            self._save_cache()
            print(f"已从缓存中移除: {file_path}")

    def force_reprocess_file(self, file_path: Path) -> bool:
        """
        强制重新处理指定文件

        Args:
            file_path: 文件路径

        Returns:
            如果文件存在于缓存中并已移除返回True，否则返回False
        """
        if self.is_file_processed(file_path, ""):
            self.remove_file_from_cache(file_path)
            return True
        return False

    def get_files_to_process(self, category: str = None) -> List[Path]:
        """
        获取需要处理的文件列表

        Args:
            category: 如果指定，只返回该类别的文件

        Returns:
            需要处理的文件路径列表
        """
        documents_path = self.documents_root
        if not documents_path.exists():
            return []

        files_to_process = []

        # 定义各类别文件扩展名
        category_extensions = {
            "ppt": [".pptx", ".pdf"],
            "exam": [".pdf"],
            "ebook": [".epub", ".pdf", ".txt"]
        }

        categories_to_check = [category] if category else ["ppt", "exam", "ebook"]

        for check_category in categories_to_check:
            category_path = documents_path / check_category
            if not category_path.exists():
                continue

            extensions = category_extensions.get(check_category, [])

            for ext in extensions:
                for file_path in category_path.glob(f"*{ext}"):
                    # 检查是否已处理且文件未修改
                    if not self.is_file_processed(file_path, check_category):
                        files_to_process.append(file_path)

        return files_to_process

    def export_cache_info(self) -> Dict[str, Any]:
        """导出缓存信息用于调试"""
        return {
            "cache_file": str(self.cache_file),
            "cache_exists": self.cache_file.exists(),
            "cache_size": self.cache_file.stat().st_size if self.cache_file.exists() else 0,
            "cache_data": self.cache_data,
            "statistics": self.get_cache_statistics()
        }

    def _relative_to_documents(self, file_path: Path) -> str:
        """计算文件相对于文档根目录的路径"""
        try:
            return str(file_path.relative_to(self.documents_root))
        except ValueError:
            return str(file_path)

    def _create_default_cache_data(self) -> Dict[str, Any]:
        """生成默认的缓存结构"""
        now = datetime.now().isoformat()
        return {
            "version": "1.0",
            "created_at": now,
            "last_updated": now,
            "processed_files": {},
            "total_processed": 0,
            "total_failed": 0
        }
