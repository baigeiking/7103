"""
基于LLM的RAG Agent系统
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

from .base_rag import BaseRAG
from ..utils import get_default_llm_client

class LLMRAGAgent(BaseRAG):
    """基于LLM的RAG Agent"""

    def __init__(self, data_path: str = None, llm_client=None):
        super().__init__(data_path)
        self.llm_client = llm_client or get_default_llm_client()

    def initialize(self, data_path: str = None) -> None:
        """初始化RAG Agent"""
        if data_path:
            self.data_path = Path(data_path)

        if not self.data_path or not self.data_path.exists():
            raise ValueError(f"数据路径不存在: {self.data_path}")

        # 加载所有预处理的数据
        self.load_processed_data(str(self.data_path))
        print(f"LLM RAG Agent初始化完成，加载了 {self.get_data_summary().get('total', 0)} 个文档")

    def retrieve(self, query: str, **kwargs) -> List[Dict[str, Any]]:
        """使用LLM进行智能检索"""
        top_k = kwargs.get("top_k", 10)

        try:
            # 步骤1: 资料途径选择
            selected_source = self._select_data_source(query)
            print(f"LLM选择的数据源: {selected_source}")

            # 步骤2: 文件夹筛选
            relevant_folders = self._filter_folders(query, selected_source)
            print(f"相关文件夹数量: {len(relevant_folders)}")

            # 步骤3: 分组标签召回
            relevant_files = self._retrieve_by_tags(query, relevant_folders)
            print(f"初步召回文件数量: {len(relevant_files)}")

            # 步骤4: 二次精炼召回
            final_files = self._refine_retrieval(query, relevant_files, top_k)
            print(f"最终筛选文件数量: {len(final_files)}")

            # 步骤5: 返回完整文档内容
            return self._get_full_documents(final_files)

        except Exception as e:
            print(f"LLM RAG检索出错: {str(e)}")
            return []

    def _select_data_source(self, query: str) -> str:
        """LLM智能选择数据源 - 使用快速模型"""
        prompt = f"""作为一名专业的学习助手，你需要根据用户的查询任务智能选择最合适的数据源。

可用数据源：
1. ppt - 课程教学幻灯片，包含概念定义、图表解释、课程要点
   适用场景：查找基本概念、理解知识点、查看图表说明、课程复习

2. exam - 历年考试题目，包含题目分析、解答过程、考查重点
   适用场景：练习题目、考试准备、理解考查重点、解题方法

3. ebook - 电子书内容，包含深入理论、详细解释、扩展知识
   适用场景：深度学习、理论理解、扩展阅读、研究资料

用户任务：{query}

请分析任务性质，选择最合适的数据源。返回JSON格式：
{{
    "selected_source": "ppt/exam/ebook",
    "reason": "详细说明选择该数据源的原因",
    "confidence": "high/medium/low"
}}"""

        try:
            # 简单任务使用快速模型
            response = self.llm_client.generate_response_fast(prompt, temperature=0.3)
            parsed_response = self.parse_llm_response(response)

            selected_source = parsed_response.get("selected_source", "ppt")
            if selected_source in ["ppt", "exam", "ebook"]:
                return selected_source
            else:
                return "ppt"  # 默认选择PPT
        except Exception as e:
            print(f"LLM选择数据源时出错: {str(e)}")
            return "ppt"  # 出错时默认选择PPT

    def _filter_folders(self, query: str, data_source: str) -> List[str]:
        """筛选相关文件夹"""
        if not self.data_path:
            return []

        source_path = self.data_path / data_source
        if not source_path.exists():
            return []

        relevant_folders = []
        folders = [f for f in source_path.iterdir() if f.is_dir()]

        for folder in folders:
            folder_relevant = self._check_folder_relevance(query, folder, data_source)
            if folder_relevant["relevant"]:
                relevant_folders.append(str(folder))

        return relevant_folders

    def _check_folder_relevance(self, query: str, folder_path: Path, data_source: str) -> Dict[str, Any]:
        """检查文件夹相关性 - 优化上下文长度"""
        folder_name = folder_path.name
        summary_text = ""

        # 尝试读取summary.txt文件（按照提案要求）
        summary_file = folder_path / "summary.txt"
        if summary_file.exists():
            try:
                with open(summary_file, 'r', encoding='utf-8') as f:
                    full_summary = f.read()
                    # 提取章节概述部分
                    lines = full_summary.split('\n')
                    in_summary_section = False
                    for line in lines:
                        if line.startswith('## 章节概述') or line.startswith('## 概述') or line.startswith('概述'):
                            in_summary_section = True
                            continue
                        elif line.startswith('##') and in_summary_section:
                            break
                        elif in_summary_section and line.strip():
                            summary_text += line.strip() + ' '
                    # 压缩上下文：只保留前500字符
                    summary_text = summary_text[:500]
            except Exception as e:
                print(f"读取summary.txt文件失败: {str(e)}")

        # 如果没有summary.txt，尝试从JSON文件中提取信息
        if not summary_text:
            try:
                # 在process文件夹中查找JSON文件（按照新的目录结构）
                process_dir = folder_path / "process"
                json_files = []

                if process_dir.exists():
                    # 查找process文件夹下的所有JSON文件（包括子文件夹）
                    json_files = list(process_dir.rglob("*.json"))
                    json_files = [f for f in json_files if f.name != "summary.json"]
                else:
                    # 如果process文件夹不存在，尝试在当前文件夹查找
                    json_files = list(folder_path.glob("*.json"))
                    json_files = [f for f in json_files if f.name != "summary.json"]

                if json_files:
                    # 随机选择几个JSON文件获取内容预览
                    import random
                    sample_files = random.sample(json_files, min(3, len(json_files)))
                    for json_file in sample_files:
                        try:
                            with open(json_file, 'r', encoding='utf-8') as f:
                                data = json.load(f)
                                tag = data.get("tag", "")
                                infor = data.get("infor", "")
                                if tag:
                                    summary_text += f"标签: {tag}; "
                                if infor and len(infor) < 200:
                                    summary_text += f"信息: {infor[:80]}; "
                        except:
                            continue
                    # 压缩上下文
                    summary_text = summary_text[:500]
            except:
                pass

        prompt = f"""作为一名专业的学习分析师，请分析以下文件夹是否与用户查询任务相关：

用户查询：{query}
数据源类型：{data_source}
文件夹名称：{folder_name}
文件夹内容概述：{summary_text if summary_text else "无概述信息"}

分析标准：
1. **主题匹配度**：文件夹内容主题是否与查询相关
2. **内容深度**：信息密度和详细程度是否符合查询需求
3. **学习价值**：是否有助于用户回答问题或完成任务

请返回JSON格式的分析结果：
{{
    "relevant": true/false,
    "confidence": "high/medium/low",
    "reason": "详细说明判断理由，包括相关性分析和选择依据"
}}"""

        try:
            # 简单的判断任务使用快速模型
            response = self.llm_client.generate_response_fast(prompt, temperature=0.3)
            parsed_response = self.parse_llm_response(response)

            return {
                "relevant": parsed_response.get("relevant", True),
                "confidence": parsed_response.get("confidence", "medium"),
                "reason": parsed_response.get("reason", "未提供理由"),
                "folder_name": folder_name
            }
        except Exception as e:
            print(f"LLM判断文件夹相关性时出错: {str(e)}")
            return {
                "relevant": True,  # 默认保留
                "confidence": "low",
                "reason": f"判断失败，默认保留: {str(e)}",
                "folder_name": folder_name
            }

    def _retrieve_by_tags(self, query: str, relevant_folders: List[str]) -> List[str]:
        """基于标签召回文件"""
        all_files = []

        # 收集所有相关文件
        for folder_path in relevant_folders:
            folder = Path(folder_path)

            # 优先在process文件夹中查找JSON文件（按照新的目录结构）
            process_dir = folder / "process"
            if process_dir.exists():
                # 查找process文件夹下的所有JSON文件（包括子文件夹）
                # 使用rglob避免重复添加
                for json_file in process_dir.rglob("*.json"):
                    if json_file.name != "summary.json":
                        all_files.append(str(json_file))

            # 如果process文件夹不存在，尝试在当前文件夹查找
            else:
                for json_file in folder.glob("*.json"):
                    if json_file.name != "summary.json":
                        all_files.append(str(json_file))

        if not all_files:
            return []

        # 批量处理文件标签
        batch_size = 10
        relevant_files = []

        for i in range(0, len(all_files), batch_size):
            batch_files = all_files[i:i+batch_size]
            batch_tags = self._extract_file_tags(batch_files)

            # 使用LLM判断相关性
            relevant_batch = self._judge_tag_relevance(query, batch_tags)
            relevant_files.extend(relevant_batch)

        return relevant_files

    def _extract_file_tags(self, file_paths: List[str]) -> List[Dict[str, str]]:
        """提取文件标签"""
        tags_data = []

        for file_path in file_paths:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    tags_data.append({
                        "file_path": file_path,
                        "index": data.get("index", ""),
                        "tag": data.get("tag", ""),
                        "infor": data.get("infor", "")
                    })
            except:
                continue

        return tags_data

    def _judge_tag_relevance(self, query: str, tags_data: List[Dict[str, str]]) -> List[str]:
        """判断标签相关性 - 优化上下文长度"""
        if not tags_data:
            return []

        # 构建标签信息 - 压缩每个文件的信息
        tags_info = []
        for i, item in enumerate(tags_data):
            # 只保留关键信息，减少token消耗
            info = f"""文件 {i+1}:
标签: {item['tag']}
信息: {item['infor'][:100]}"""
            tags_info.append(info)

        prompt = f"""作为一名专业的信息检索专家，请分析以下文件是否与用户查询相关：

用户查询：{query}

候选文件信息：
{chr(10).join(tags_info)}

分析标准：
1. **标签匹配**：文件标签是否与查询主题直接相关
2. **内容相关性**：文件描述信息是否有助于回答查询
3. **信息价值**：文件内容是否包含关键信息

请返回JSON格式结果：
{{
    "relevant_files": ["文件路径1", "文件路径2", ...],
    "analysis": "对每个相关文件的相关性分析"
}}"""

        try:
            # 标签判断使用快速模型
            response = self.llm_client.generate_response_fast(prompt, temperature=0.3)
            parsed_response = self.parse_llm_response(response)

            relevant_file_paths = parsed_response.get("relevant_files", [])

            # 验证并匹配实际的文件路径
            valid_paths = [item["file_path"] for item in tags_data]
            relevant_files = []

            for returned_path in relevant_file_paths:
                for valid_path in valid_paths:
                    # 匹配文件名或完整路径
                    if (Path(returned_path).name == Path(valid_path).name or
                        returned_path in valid_path):
                        relevant_files.append(valid_path)
                        break

            return relevant_files

        except Exception as e:
            print(f"LLM判断标签相关性时出错: {str(e)}")
            return []  # 出错时返回空列表

    def parse_file_paths(self, llm_response: str, available_files: List[str]) -> List[str]:
        """解析LLM返回的文件路径"""
        try:
            # 尝试解析JSON响应
            parsed_response = self.parse_llm_response(llm_response)

            if "relevant_files" in parsed_response:
                file_paths = parsed_response["relevant_files"]
            elif "files" in parsed_response:
                file_paths = parsed_response["files"]
            else:
                # 如果没有结构化响应，尝试从文本中提取路径
                lines = [line.strip() for line in llm_response.split('\n') if line.strip()]
                file_paths = [line for line in lines if '/' in line or '\\' in line or line.endswith('.json')]

            # 验证文件路径是否在可用文件列表中
            valid_files = []
            for path in file_paths:
                for available_path in available_files:
                    if (Path(path).name == Path(available_path).name or
                        path in available_path):
                        valid_files.append(available_path)
                        break

            return valid_files

        except Exception as e:
            print(f"解析文件路径时出错: {str(e)}")
            return []

    def _refine_retrieval(self, query: str, relevant_files: List[str], top_k: int) -> List[str]:
        """二次精炼召回 - 压缩上下文"""
        if len(relevant_files) <= top_k:
            return relevant_files

        # 提取文件信息 - 大幅压缩预览长度
        files_info = []
        for file_path in relevant_files[:15]:  # 减少到15个文件以降低token消耗
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 只保留前100字符的预览
                    preview = data.get("raw", "")[:100]
                    # 简化信息格式
                    files_info.append(f"{data.get('index', '')} | {data.get('tag', '')} | {preview}...")
            except:
                continue

        prompt = f"""请从以下文件中选择最相关的{top_k}个文件：

查询：{query}

候选文件：
{chr(10).join(files_info)}

请返回最相关文件的完整路径，每行一个，按相关性排序。"""

        try:
            response = self.llm_client.generate_response(prompt)
            lines = [line.strip() for line in response.split('\n') if line.strip()][:top_k]

            # 验证并返回最终文件列表
            final_files = []
            valid_paths = set(relevant_files)

            for line in lines:
                for valid_path in valid_paths:
                    if Path(line).name == Path(valid_path).name:
                        final_files.append(valid_path)
                        break

            return final_files[:top_k]

        except:
            return relevant_files[:top_k]  # 出错时返回前top_k个文件

    def _get_full_documents(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """获取完整的文档内容"""
        documents = []

        for file_path in file_paths:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    documents.append({
                        "index": data.get("index", ""),
                        "content": data.get("raw", ""),
                        "metadata": {
                            "tag": data.get("tag", ""),
                            "infor": data.get("infor", ""),
                            "file_path": file_path
                        }
                    })
            except Exception as e:
                print(f"读取文件 {file_path} 时出错: {str(e)}")
                continue

        return documents

    def generate_answer(self, query: str, retrieved_docs: List[Dict[str, Any]], **kwargs) -> str:
        """生成答案"""
        if not retrieved_docs:
            return "抱歉，没有找到相关的学习资料来回答您的问题。"

        # 构建上下文
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            content = doc.get("content", "")
            source = doc.get("metadata", {}).get("file_path", "")
            context_parts.append(f"资料{i}（来源：{Path(source).name}）：\n{content}")

        context = "\n\n".join(context_parts)

        prompt = f"""基于以下学习资料，请详细回答用户的问题：

用户问题：{query}

相关学习资料：
{context}

请根据上述资料提供详细、准确的回答。如果资料不足以完全回答问题，请明确说明并提供基于资料的合理推断。

回答要求：
1. 准确基于提供的资料内容
2. 结构清晰，逻辑性强
3. 如果资料内容不足，请诚实说明
4. 语言简洁易懂"""

        try:
            response = self.llm_client.generate_response(prompt)
            return response
        except Exception as e:
            return f"生成答案时出错: {str(e)}"