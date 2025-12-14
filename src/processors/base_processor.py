"""
数据处理器基类
"""

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

from ..utils import write_json, read_json, get_llm_client, count_tokens

class BaseProcessor(ABC):
    """数据处理器基类"""

    def __init__(self, llm_client=None):
        if llm_client is None:
            # 从环境配置获取LLM客户端
            try:
                from ..config import load_env_config
                env_config = load_env_config()
                client_type = env_config.get("llm_provider", "openai_compatible")
                self.llm_client = get_llm_client(client_type=client_type)
            except Exception as e:
                print(f"警告: 从环境配置初始化LLM客户端失败: {str(e)}")
                print("使用默认LLM客户端")
                self.llm_client = get_llm_client()
        else:
            self.llm_client = llm_client

        self.processed_count = 0
        self.error_count = 0
        self.progress_callback = None  # 页级进度回调函数

    def set_progress_callback(self, callback):
        """设置进度回调函数"""
        self.progress_callback = callback

    def _update_progress(self, message: str, progress: float, extra_info: str = None):
        """更新进度信息"""
        if self.progress_callback:
            if extra_info:
                full_message = f"{message} - {extra_info}"
            else:
                full_message = message
            self.progress_callback(full_message, progress)

    @abstractmethod
    def process_file(self, file_path: str, output_dir: str) -> str:
        """处理单个文件"""
        pass

    @abstractmethod
    def process_content_with_llm(self, content: str, metadata: Dict = None) -> Dict[str, Any]:
        """使用LLM处理内容"""
        pass

    def create_data_structure(
        self,
        index: str,
        raw_content: str,
        tag: str = "",
        infor: str = ""
    ) -> Dict[str, Any]:
        """创建统一的数据结构"""
        return {
            "index": index,
            # 保留原始内容，方便回溯和排查
            "raw": raw_content.strip() if isinstance(raw_content, str) else raw_content,
            "tag": tag,
            "infor": infor,
            "token_count": count_tokens(raw_content),
            "processed_time": datetime.now().isoformat(),
        }

    def save_processed_data(self, data: Dict[str, Any], output_path: str) -> None:
        """保存处理后的数据"""
        write_json(data, output_path)

    def generate_summary_prompt(self, content: str, content_type: str = "内容") -> str:
        """生成内容概括的提示词"""
        # 根据内容类型调整处理策略
        context_specific = self._get_context_specific_instruction(content_type)

        return f"""作为一名专业的知识分析师，请对以下{content_type}进行深度分析：

{content}

{context_specific}

核心要求：
1. **标签生成**：提供4-7个精准的关键词标签（用逗号分隔），覆盖核心概念、主题和应用领域
2. **内容概述**：用100-150字概括核心内容，突出重点和价值
3. **知识要点**：识别3-5个核心知识点，用分号分隔，确保层次清晰
4. **学习指引**：提供1-2句实用的学习建议，指明理解和掌握的关键点

请以严格的JSON格式返回分析结果：
{{
    "tags": "核心概念,相关主题,应用领域,重要特征",
    "summary": "精炼的内容概述，突出关键信息和价值点",
    "key_points": "知识点一;知识点二;知识点三;知识点四",
    "learning_suggestions": "学习建议，指出理解和掌握的关键方法"
}}

注意：
- 标签要具有代表性和检索价值
- 概述要准确反映内容主旨
- 知识点要有逻辑层次，便于理解
- 学习建议要实用且具有指导性"""

    def _get_context_specific_instruction(self, content_type: str) -> str:
        """根据内容类型提供特定的分析指导"""
        instructions = {
            "PPT页面内容": """
针对PPT幻灯片内容，请特别关注：
1. 识别页面的核心主题和论点
2. 分析信息的层次结构和逻辑关系
3. 提取关键数据和重要结论
4. 注意图表、列表等结构化信息""",

            "电子书段落": """
针对电子书段落，请重点分析：
1. 段落的中心思想和主要观点
2. 涉及的概念定义和理论阐述
3. 重要的论证过程和例证
4. 与前后文的逻辑关系""",

            "题目": """
针对题目内容，请着重：
1. 题目考查的知识点和能力要求
2. 解题所需的核心概念和方法
3. 题目的难度水平和复杂程度
4. 相关知识体系的梳理""",

            "文档内容": """
针对一般文档内容，请：
1. 把握文档的主要目的和受众
2. 识别关键信息和重要细节
3. 分析内容的组织和呈现方式
4. 提炼实用的价值和启示""",
        }

        return instructions.get(content_type, """请针对内容特点进行深度分析：
1. 识别核心信息和关键要点
2. 理解内容的结构和逻辑
3. 提炼有价值的信息和启示
4. 考虑内容的实际应用场景""")

    def parse_llm_response(self, response: str) -> Dict[str, str]:
        """解析LLM响应"""
        try:
            import json
            return json.loads(response)
        except json.JSONDecodeError:
            # 如果JSON解析失败，尝试从文本中提取信息
            return {
                "tags": "",
                "summary": response[:200] + "..." if len(response) > 200 else response,
                "key_points": "",
                "learning_suggestions": ""
            }

    def process_batch_files(
        self,
        input_dir: str,
        output_dir: str,
        file_extensions: List[str] = None
    ) -> Dict[str, Any]:
        """批量处理文件"""
        input_path = Path(input_dir)
        output_path = Path(output_dir)

        if not input_path.exists():
            return {"error": f"输入目录不存在: {input_dir}"}

        # 确保输出目录存在
        output_path.mkdir(parents=True, exist_ok=True)

        # 获取需要处理的文件列表
        files_to_process = []
        for ext in (file_extensions or []):
            files_to_process.extend(input_path.glob(f"*{ext}"))

        results = {
            "total_files": len(files_to_process),
            "processed": 0,
            "failed": 0,
            "failed_files": []
        }

        for file_path in files_to_process:
            try:
                print(f"正在处理: {file_path.name}")
                result_dir = self.process_file(str(file_path), output_dir)
                if result_dir:
                    results["processed"] += 1
                else:
                    results["failed"] += 1
                    results["failed_files"].append(str(file_path))
            except Exception as e:
                print(f"处理文件 {file_path} 时出错: {str(e)}")
                results["failed"] += 1
                results["failed_files"].append(str(file_path))

        return results

    def get_processing_stats(self) -> Dict[str, Any]:
        """获取处理统计信息"""
        return {
            "processed_count": self.processed_count,
            "error_count": self.error_count,
            "success_rate": (
                self.processed_count / (self.processed_count + self.error_count) * 100
                if (self.processed_count + self.error_count) > 0 else 0
            )
        }

    def reset_stats(self) -> None:
        """重置统计信息"""
        self.processed_count = 0
        self.error_count = 0
