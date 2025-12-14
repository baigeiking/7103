"""
文档管理器 - 负责从processed数据迁移到store
"""

import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("提示: 安装tqdm可以显示进度条: pip install tqdm")

from .knowledge_store import KnowledgeStore
from .processing_cache import ProcessingCache
from ..processors import PPTProcessor, PDFProcessor, EbookProcessor
from ..utils import read_json


class _ProcessingProgressTracker:
    """在多线程环境下聚合单个文件的进度"""

    def __init__(self, total_files: int, skipped_files: int, progress_callback):
        self.total_files = max(total_files, 1)
        self.skipped_files = skipped_files
        self.progress_callback = progress_callback
        self.lock = threading.Lock()
        self.file_progress: Dict[str, float] = {}
        self.completed_count = 0

    def create_file_callback(self, file_key: str, category: str, file_name: str):
        # 不再返回回调函数，让每个文件处理器自己输出进度
        return None
    
    def mark_completed(self, file_key: str):
        """标记文件处理完成"""
        with self.lock:
            self.file_progress[file_key] = 1.0
            self.completed_count += 1
            overall = min(1.0, (self.skipped_files + self.completed_count) / self.total_files)
            
        # 在锁外调用回调，避免死锁
        if self.progress_callback:
            try:
                self.progress_callback(
                    f"已完成 {self.completed_count} 个文件（共 {self.total_files - self.skipped_files} 个待处理）",
                    overall,
                    None
                )
            except Exception as e:
                # 静默处理 Streamlit 多线程异常
                print(f"进度回调异常（可忽略）: {e}")

class DocumentManager:
    """文档管理器"""

    def __init__(self, processed_data_path: str = None, store_path: str = None):
        self.processed_data_path = Path(processed_data_path) if processed_data_path else None
        self.knowledge_store = KnowledgeStore(store_path)
        self.documents_path = self.knowledge_store.store_path / "documents"
        cache_file = self.knowledge_store.store_path / ".processing_cache.json"
        self.processing_cache = ProcessingCache(
            cache_file=str(cache_file),
            documents_root=self.documents_path
        )  # 文档处理缓存
        self._store_lock = threading.Lock()
        self._cache_lock = threading.Lock()

    def migrate_from_processed(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """从processed数据迁移到知识库"""
        if not self.processed_data_path or not self.processed_data_path.exists():
            return {"error": "processed数据路径不存在"}

        print("开始从processed数据迁移到知识库...")

        migration_stats = {
            "total_files": 0,
            "migrated_files": 0,
            "failed_files": 0,
            "categories": {"ppt": 0, "exam": 0, "ebook": 0},
            "errors": []
        }

        # 处理各类数据
        for category in ["ppt", "exam", "ebook"]:
            category_path = self.processed_data_path / category
            if not category_path.exists():
                continue

            print(f"\n处理 {category} 类别...")
            category_stats = self._migrate_category(category_path, category)

            migration_stats["categories"][category] = category_stats["migrated"]
            migration_stats["total_files"] += category_stats["total"]
            migration_stats["migrated_files"] += category_stats["migrated"]
            migration_stats["failed_files"] += category_stats["failed"]
            migration_stats["errors"].extend(category_stats["errors"])

        # 更新知识库索引（重新扫描）
        self.knowledge_store.refresh_index()

        print(f"\n迁移完成:")
        print(f"  总文件数: {migration_stats['total_files']}")
        print(f"  成功迁移: {migration_stats['migrated_files']}")
        print(f"  迁移失败: {migration_stats['failed_files']}")

        if migration_stats["errors"]:
            print(f"  错误详情:")
            for error in migration_stats["errors"][:10]:  # 只显示前10个错误
                print(f"    - {error}")

        return migration_stats

    def _migrate_category(self, category_path: Path, category: str) -> Dict[str, Any]:
        """迁移特定类别的文件"""
        stats = {
            "total": 0,
            "migrated": 0,
            "failed": 0,
            "errors": []
        }

        # 获取所有JSON文件（排除summary文件）
        json_files = [
            f for f in category_path.glob("**/*.json")
            if f.name != "summary.json"
        ]

        stats["total"] = len(json_files)

        for json_file in json_files:
            try:
                # 读取原始数据
                original_data = read_json(json_file)

                # 转换为知识库格式
                kb_document = self._convert_to_kb_format(original_data, category, json_file)

                # 添加到知识库
                doc_id = self.knowledge_store.add_document(kb_document, category)
                stats["migrated"] += 1

                print(f"  ✅ {json_file.name} -> {doc_id}")

            except Exception as e:
                error_msg = f"{json_file.name}: {str(e)}"
                stats["errors"].append(error_msg)
                stats["failed"] += 1
                print(f"  ❌ {error_msg}")

        return stats

    def _convert_to_kb_format(self, original_data: Dict[str, Any], category: str, file_path: Path) -> Dict[str, Any]:
        """将原始数据转换为知识库格式"""
        # 基础字段
        content = original_data.get("raw", "")
        tag = original_data.get("tag", "")
        infor = original_data.get("infor", "")

        # 生成标题
        title = self._generate_title(original_data, file_path, category)

        # 生成摘要
        summary = self._generate_summary(original_data, infor)

        # 处理标签
        tags = self._process_tags(tag, original_data)

        # 构建元数据
        metadata = {
            "source_file": str(file_path.relative_to(self.processed_data_path)) if self.processed_data_path else str(file_path),
            "original_index": original_data.get("index", ""),
            "token_count": original_data.get("token_count", len(content) // 2),
            "processed_time": original_data.get("processed_time", ""),
            "llm_processed": original_data.get("llm_processed", False),
            "difficulty": self._infer_difficulty(original_data, category)
        }

        # 添加类别特定元数据
        if category == "ppt":
            metadata.update({
                "slide_number": original_data.get("slide_number"),
                "media_count": original_data.get("media_count", 0)
            })
        elif category == "exam":
            metadata.update({
                "question_type": original_data.get("question_type", ""),
                "topic": original_data.get("topic", ""),
                "difficulty_level": original_data.get("difficulty_level", "中等")
            })
        elif category == "ebook":
            metadata.update({
                "segment_number": original_data.get("segment_number", 1),
                "key_concepts": original_data.get("key_concepts", ""),
                "learning_points": original_data.get("learning_points", "")
            })

        return {
            "id": "",  # 将由knowledge_store生成
            "title": title,
            "category": category,
            "content": content,
            "tags": tags,
            "summary": summary,
            "metadata": metadata
        }

    def _generate_title(self, original_data: Dict[str, Any], file_path: Path, category: str) -> str:
        """生成文档标题"""
        # 尝试从原始数据中提取标题
        if "title" in original_data:
            return original_data["title"]

        # 从文件名生成标题
        filename = file_path.stem

        if category == "ppt":
            return f"PPT - {filename}"
        elif category == "exam":
            return f"题目 - {filename}"
        elif category == "ebook":
            return f"文档 - {filename}"
        else:
            return filename

    def _generate_summary(self, original_data: Dict[str, Any], infor: str) -> str:
        """生成文档摘要"""
        # 优先使用infor字段
        if infor and len(infor.strip()) > 10:
            return infor.strip()

        # 尝试从其他字段生成摘要
        if "summary" in original_data:
            return original_data["summary"]

        if "chapter_summary" in original_data:
            return original_data["chapter_summary"]

        # 从content生成简要摘要
        content = original_data.get("raw", "")
        if content:
            return content[:200] + "..." if len(content) > 200 else content

        return "暂无摘要"

    def _process_tags(self, tag: str, original_data: Dict[str, Any]) -> List[str]:
        """处理标签"""
        tags = []

        # 从tag字段提取标签
        if tag:
            tags.extend([t.strip() for t in tag.split(",") if t.strip()])

        # 从其他字段提取额外标签
        for field in ["key_points", "knowledge_tags", "content_tags"]:
            if field in original_data and original_data[field]:
                field_tags = original_data[field]
                if isinstance(field_tags, str):
                    if ";" in field_tags:
                        tags.extend([t.strip() for t in field_tags.split(";") if t.strip()])
                    elif "," in field_tags:
                        tags.extend([t.strip() for t in field_tags.split(",") if t.strip()])
                    else:
                        tags.append(field_tags.strip())

        # 去重并清理
        tags = list(set([tag for tag in tags if len(tag) > 1]))

        # 限制标签数量
        return tags[:10]

    def _infer_difficulty(self, original_data: Dict[str, Any], category: str) -> str:
        """推断难度等级"""
        # 检查明确的难度标记
        for difficulty_field in ["difficulty", "difficulty_level", "level"]:
            if difficulty_field in original_data:
                difficulty = original_data[difficulty_field].lower()
                if "简单" in difficulty or "easy" in difficulty:
                    return "easy"
                elif "困难" in difficulty or "hard" in difficulty or "difficult" in difficulty:
                    return "hard"

        # 根据类别默认推断
        if category == "exam":
            # 考试题目默认中等难度
            return "medium"
        elif category == "ppt":
            # PPT内容通常比较基础
            return "easy"
        elif category == "ebook":
            # 电子书内容可能较深
            return "medium"

        return "medium"

    def add_custom_document(self, title: str, content: str, category: str = "ebook",
                          tags: List[str] = None, summary: str = None,
                          metadata: Dict[str, Any] = None) -> str:
        """添加自定义文档到知识库"""
        document = {
            "title": title,
            "category": category,
            "content": content,
            "tags": tags or [],
            "summary": summary or content[:200] + "..." if len(content) > 200 else content,
            "metadata": metadata or {}
        }

        return self.knowledge_store.add_document(document, category)

    def batch_add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """批量添加文档"""
        doc_ids = []
        for doc in documents:
            try:
                doc_id = self.knowledge_store.add_document(doc)
                doc_ids.append(doc_id)
            except Exception as e:
                print(f"添加文档失败: {str(e)}")
                doc_ids.append(None)

        return doc_ids

    def get_store_statistics(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        return self.knowledge_store.get_statistics()

    def search_in_store(self, query: str, category: str = None, limit: int = 20) -> List[Dict[str, Any]]:
        """在知识库中搜索"""
        return self.knowledge_store.search_documents(query, category, limit=limit)

    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """根据ID获取文档"""
        return self.knowledge_store.get_document(doc_id)

    def update_document_in_store(self, doc_id: str, updates: Dict[str, Any]) -> bool:
        """更新知识库中的文档"""
        return self.knowledge_store.update_document(doc_id, updates)

    def delete_document_from_store(self, doc_id: str) -> bool:
        """从知识库删除文档"""
        return self.knowledge_store.delete_document(doc_id)

    def process_and_migrate_documents(self, progress_callback=None, max_workers: Optional[int] = None) -> Dict[str, Any]:
        """
        自动处理store/documents下的原始文件并迁移到知识库
        这是用户在Web界面初始化时调用的主要方法

        Args:
            progress_callback: 进度回调函数，接收(status, progress)参数
            max_workers: 指定线程数；默认每个待处理文件独占一个线程
        """
        print("🚀 开始处理store/documents下的文档...")

        stats = {
            "total_files": 0,
            "processed_files": 0,
            "failed_files": 0,
            "skipped_files": 0,  # 新增：跳过的文件数
            "categories": {"ppt": 0, "exam": 0, "ebook": 0},
            "errors": [],
            "cache_stats": {}  # 新增：缓存统计信息
        }

        if not self.documents_path.exists():
            return {"error": "store/documents目录不存在"}

        # 获取缓存统计信息
        cache_stats = self.processing_cache.get_cache_statistics()
        stats["cache_stats"] = cache_stats

        # 使用缓存获取需要处理的文件
        print("📋 检查缓存，确定需要处理的文件...")
        processing_tasks: List[Tuple[Path, str]] = []

        category_file_patterns = {
            "ppt": ["*.pptx", "*.pdf"],
            "exam": ["*.pdf"],
            "ebook": ["*.epub", "*.pdf", "*.txt"]
        }

        # 获取需要处理的文件列表（跳过已处理的）
        for category in ["ppt", "exam", "ebook"]:
            category_path = self.documents_path / category
            if not category_path.exists():
                continue

            files = []
            for pattern in category_file_patterns.get(category, []):
                files.extend(category_path.glob(pattern))

            files = sorted(set(files))

            # 过滤已处理的文件
            files_to_process = []
            for file_path in files:
                cached_info = self.processing_cache.is_file_processed(file_path, category)
                if cached_info:
                    stats["skipped_files"] += 1
                    if cached_info.get("success", False):
                        stats["categories"][category] += 1
                        print(f"  ⏭️ 跳过已处理: {file_path.name} (已缓存)")
                    else:
                        print(f"  ⚠️ 跳过失败文件: {file_path.name} (处理失败，已缓存)")
                else:
                    files_to_process.append(file_path)

            processing_tasks.extend((file_path, category) for file_path in files_to_process)

        stats["total_files"] = len(processing_tasks) + stats["skipped_files"]

        # 初始化进度回调
        if not processing_tasks:
            if progress_callback:
                progress_callback("所有文件已缓存，无需处理", 1.0, None)
            self.knowledge_store.refresh_index()
            return stats

        if progress_callback:
            progress_callback(f"开始处理文档 (跳过{stats['skipped_files']}个已处理文件)", 0.0, None)

        print(f"📊 需要处理 {len(processing_tasks)} 个文件，跳过 {stats['skipped_files']} 个已处理文件")

        worker_count = self._determine_parallel_workers(max_workers, len(processing_tasks))

        if worker_count > 1:
            print(f"⚡ 启用并行处理（{worker_count} 个线程）")
            self._process_tasks_parallel(processing_tasks, stats, progress_callback, worker_count)
        else:
            self._process_tasks_sequential(processing_tasks, stats, progress_callback)

        # 完成进度
        if progress_callback:
            if stats["total_files"] > 0:
                progress_callback("文档处理完成", 1.0, None)
            else:
                progress_callback("没有找到文档文件", 1.0, None)

        # 刷新知识库索引
        self.knowledge_store.refresh_index()
        return stats

    def _create_progress_tracker(self, stats: Dict[str, Any], progress_callback):
        if not progress_callback:
            return None
        tracker = _ProcessingProgressTracker(stats["total_files"], stats["skipped_files"], progress_callback)
        # 初始化时触发一次回调，显示 0% 进度
        if progress_callback:
            try:
                progress_callback("准备处理文件...", 0.0, None)
            except Exception:
                pass
        return tracker

    def _determine_parallel_workers(self, requested: Optional[int], pending_tasks: int) -> int:
        """根据配置和任务量确定并行线程数量"""
        if pending_tasks <= 1:
            return 1

        if requested is not None:
            return max(1, min(requested, pending_tasks))

        env_value = os.getenv("AUTORAG_PROCESS_WORKERS")
        if env_value:
            try:
                env_workers = int(env_value)
                if env_workers > 0:
                    return min(env_workers, pending_tasks)
            except ValueError:
                print(f"⚠️ 无法解析 AUTORAG_PROCESS_WORKERS={env_value}，将使用默认值")

        # 默认使用 CPU 核心数，但至少2个，最多不超过文件数量
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        default_workers = max(2, min(cpu_count, pending_tasks))
        return default_workers

    def _process_tasks_sequential(self, tasks: List[Tuple[Path, str]], stats: Dict[str, Any], progress_callback):
        """顺序处理任务（兼容旧行为）"""
        tracker = self._create_progress_tracker(stats, progress_callback)

        if TQDM_AVAILABLE:
            pbar = tqdm(tasks, desc="处理文件", unit="file")
        else:
            pbar = tasks

        for file_path, category in pbar:
            if TQDM_AVAILABLE:
                pbar.set_description(f"处理 [{category}] {file_path.name}")
            
            file_key = f"{category}:{file_path}"
            result = self._process_file_task(file_path, category, None)
            self._update_stats_with_result(stats, result)
            self._log_task_result(result)
            
            if tracker:
                tracker.mark_completed(file_key)

    def _process_tasks_parallel(self, tasks: List[Tuple[Path, str]], stats: Dict[str, Any],
                                progress_callback, worker_count: int):
        """并行处理任务"""
        tracker = self._create_progress_tracker(stats, progress_callback)

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {}
            for file_path, category in tasks:
                file_key = f"{category}:{file_path}"
                # 不传递回调函数，让处理器直接输出到控制台
                futures[executor.submit(self._process_file_task, file_path, category, None)] = (file_path, category, file_key)

            # 使用 tqdm 显示完成进度
            if TQDM_AVAILABLE:
                pbar = tqdm(total=len(tasks), desc="并行处理文件", unit="file")
            
            for future in as_completed(futures):
                file_path, category, file_key = futures[future]
                result = future.result()
                self._update_stats_with_result(stats, result)
                self._log_task_result(result)
                
                if tracker:
                    tracker.mark_completed(file_key)
                
                if TQDM_AVAILABLE:
                    pbar.update(1)
                    pbar.set_postfix({"最新": file_path.name})
            
            if TQDM_AVAILABLE:
                pbar.close()

    def _process_file_task(self, file_path: Path, category: str, file_progress_callback=None) -> Dict[str, Any]:
        """执行单个文件的处理任务"""
        file_name = file_path.name
        try:
            num_items = self._run_processor_for_file(file_path, category, file_progress_callback)
            with self._cache_lock:
                self.processing_cache.mark_file_processed(file_path, category, True, num_items=num_items)

            if file_progress_callback:
                file_progress_callback("处理完成", 1.0)

            return {
                "success": True,
                "category": category,
                "file_name": file_name,
                "num_items": num_items
            }
        except Exception as e:
            error_msg = f"{file_name}: {str(e)}"
            with self._cache_lock:
                self.processing_cache.mark_file_processed(file_path, category, False, error_message=str(e))

            if file_progress_callback:
                file_progress_callback("处理失败", 1.0)

            return {
                "success": False,
                "category": category,
                "file_name": file_name,
                "error": error_msg
            }

    def _run_processor_for_file(self, file_path: Path, category: str, file_progress_callback=None) -> int:
        """运行具体的文件处理逻辑，返回生成的项目数量"""
        # 创建临时输出目录
        temp_output_dir = Path("temp_processed") / category
        temp_output_dir.mkdir(parents=True, exist_ok=True)

        processor = self._create_processor_instance(file_path, category)
        if file_progress_callback and hasattr(processor, "set_progress_callback"):
            processor.set_progress_callback(file_progress_callback)

        result_path = processor.process_file(str(file_path), str(temp_output_dir))
        if not result_path:
            raise Exception("处理器返回空结果")

        result_dir = Path(result_path)
        json_files = []

        process_dir = result_dir / "process"
        if process_dir.exists():
            json_files.extend(process_dir.glob("**/*.json"))

        json_files.extend(result_dir.glob("json/*.json"))

        if not json_files:
            json_files.extend(result_dir.glob("*.json"))

        json_files = [
            f for f in json_files
            if f.name.lower() != "summary.json"
        ]

        if not json_files:
            raise Exception("未找到处理后的内容JSON文件")

        num_items = 0
        for json_file in json_files:
            item = read_json(json_file)
            kb_document = {
                "title": f"{file_path.stem} - {item.get('index', '')}",
                "category": category,
                "content": item.get("raw", ""),
                "tags": [t.strip() for t in item.get("tag", "").split(",") if t.strip()],
                "summary": item.get("infor", "")[:200] if item.get("infor") else "",
                "metadata": {
                    "source_file": file_path.name,
                    "original_index": item.get("index", ""),
                    "token_count": item.get("token_count", 0),
                    "llm_processed": item.get("llm_processed", False)
                }
            }

            with self._store_lock:
                self.knowledge_store.add_document(kb_document, category)
            num_items += 1

        if num_items == 0:
            raise Exception("未生成任何有效内容")

        return num_items

    def _create_processor_instance(self, file_path: Path, category: str):
        """根据文件类型创建合适的处理器实例"""
        suffix = file_path.suffix.lower()

        if category == "ppt":
            if suffix == ".pptx":
                return PPTProcessor()
            if suffix == ".pdf":
                return PDFProcessor()
        elif category == "exam":
            if suffix == ".pdf":
                return PDFProcessor()
        elif category == "ebook":
            if suffix in {".epub", ".pdf", ".txt"}:
                return EbookProcessor()

        raise ValueError(f"不支持的文件类型: {file_path.name}")

    def _update_stats_with_result(self, stats: Dict[str, Any], result: Dict[str, Any]):
        """根据任务结果更新统计信息"""
        if result["success"]:
            stats["processed_files"] += 1
            stats["categories"][result["category"]] += 1
        else:
            stats["failed_files"] += 1
            stats["errors"].append(result["error"])

    def _log_task_result(self, result: Dict[str, Any]):
        """将单个任务结果输出到控制台"""
        if result["success"]:
            print(f"  ✅ 成功处理: {result['file_name']} (生成 {result['num_items']} 个项目)")
        else:
            print(f"  ❌ 处理失败: {result['error']}")

    def _format_progress_message(self, result: Dict[str, Any]) -> str:
        """为进度回调生成简洁的提示语"""
        if result["success"]:
            return f"✅ {result['file_name']} 完成（{result['num_items']} 项）"
        return f"❌ {result['file_name']} 失败"
