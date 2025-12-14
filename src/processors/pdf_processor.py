"""
PDF处理器 - 处理所有PDF文件（包括试卷、学习资料、文档等）
"""

import os
import re
import json
import warnings
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from difflib import SequenceMatcher

# 抑制PDF解析警告
warnings.filterwarnings('ignore', category=UserWarning, module='pdfminer')
warnings.filterwarnings('ignore', message='.*invalid float value.*')

try:
    import PyPDF2
    import pdfplumber
    # 抑制PyPDF2的警告
    import logging
    logging.getLogger('PyPDF2').setLevel(logging.ERROR)
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("警告: 未安装PyPDF2或pdfplumber，无法处理PDF文件")

from .base_processor import BaseProcessor
from ..utils import write_json, ensure_dir, safe_filename

class PDFProcessor(BaseProcessor):
    """PDF文件处理器（智能识别内容类型：题目或学习材料）"""

    SIMILAR_TOPIC_THRESHOLD = 0.6

    def __init__(self, llm_client=None):
        if not PDF_AVAILABLE:
            raise ImportError("需要安装PyPDF2和pdfplumber: pip install PyPDF2 pdfplumber")

        # 初始化LLM客户端（基类已经处理了环境配置的读取）
        super().__init__(llm_client)

    def process_file(self, file_path: str, output_dir: str) -> str:
        """处理PDF文件"""
        try:
            # 创建输出目录
            pdf_name = Path(file_path).stem
            pdf_dir = Path(output_dir) / f"pdf_{safe_filename(pdf_name)}"
            pdf_dir.mkdir(parents=True, exist_ok=True)

            self._update_progress("开始提取PDF文本", 0.1, pdf_name)

            # 提取PDF文本
            pdf_text = self._extract_pdf_text(file_path)
            if not pdf_text:
                print(f"PDF文件 {file_path} 提取文本失败")
                return None

            self._update_progress("文本提取完成，开始拆分内容", 0.3, f"提取了{len(pdf_text)}个字符")

            # 拆分内容
            contents = self._split_contents(pdf_text)
            if not contents:
                print(f"PDF文件 {file_path} 未找到有效内容")
                return None

            self._update_progress(f"找到{len(contents)}个内容片段，获取现有知识点", 0.35, f"文件: {pdf_name}")

            # 获取现有知识点列表
            existing_topics = self._get_existing_topics(output_dir)

            self._update_progress(f"找到{len(existing_topics)}个现有知识点，开始分类处理", 0.4, f"文件: {pdf_name}")

            # 按知识点分类内容
            classified_contents = self._classify_contents_by_topic(contents, existing_topics)

            # 创建process文件夹用于存储JSON文件（按照新要求）
            process_dir = pdf_dir / "process"
            process_dir.mkdir(exist_ok=True)

            # 处理每个主题的内容
            processed_contents = []
            for topic, topic_contents in classified_contents.items():
                # 创建主题文件夹（在process文件夹下）
                topic_folder_name = self._get_topic_folder_name(topic)
                topic_dir = process_dir / topic_folder_name
                topic_dir.mkdir(parents=True, exist_ok=True)

                for i, content_text in enumerate(topic_contents):
                    # 计算内容处理的进度 (0.4-0.9之间)
                    content_progress = 0.4 + (len(processed_contents) + 1) / len(contents) * 0.5
                    self._update_progress(
                        f"处理{topic}知识点第{i+1}个内容",
                        content_progress,
                        f"文件: {pdf_name} - {topic} - 内容{i+1}"
                    )

                    content_data = self._process_single_content(content_text, len(processed_contents), topic)
                    processed_contents.append(content_data)

                    # 按照提案要求命名文件："{topic}有关的第N个内容.json"
                    content_filename = f"{topic}有关的第{i+1}个内容.json"
                    content_file = topic_dir / content_filename
                    self.save_processed_data(content_data, str(content_file))

                    self.processed_count += 1

            # 生成文档总结
            self._update_progress("生成文档总结", 0.95, f"文件: {pdf_name}")
            self._generate_document_summary(processed_contents, pdf_dir, pdf_name)

            print(f"PDF处理完成: {pdf_name}, 共处理 {len(contents)} 个内容片段，分为 {len(classified_contents)} 个知识点")
            return str(pdf_dir)

        except Exception as e:
            import traceback
            print(f"处理PDF文件 {file_path} 时出错: {str(e)}")
            print(f"详细错误信息:")
            traceback.print_exc()
            self.error_count += 1
            return None

    def _extract_pdf_text(self, file_path: str) -> str:
        """提取PDF文本内容"""
        import warnings
        import logging

        # 抑制PDF解析相关的警告
        warnings.filterwarnings('ignore', category=UserWarning, module='pdfplumber')
        warnings.filterwarnings('ignore', message='.*invalid float value.*')
        warnings.filterwarnings('ignore', message='.*Cannot set.*color.*')

        # 设置pdfplumber的日志级别
        logging.getLogger('pdfplumber').setLevel(logging.ERROR)

        text = ""
        try:
            # 首先尝试使用pdfplumber（更好的表格和布局支持）
            with pdfplumber.open(file_path) as pdf:
                total_pages = len(pdf.pages)
                for page_num, page in enumerate(pdf.pages):
                    # 计算页级进度 (0.0-0.8之间，为文本提取阶段)
                    page_progress = 0.0 + (page_num + 1) / total_pages * 0.8
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"

                        # 更新页级进度
                        self._update_progress(
                            f"提取第{page_num + 1}/{total_pages}页",
                            page_progress,
                            f"页面 {page_num + 1}/{total_pages}"
                        )
                    except Exception as page_error:
                        # 如果单页处理失败，记录警告但继续处理其他页面
                        print(f"警告: PDF第{page_num + 1}页处理失败: {str(page_error)}")
                        continue

            # 如果pdfplumber失败，使用PyPDF2作为后备
            if not text.strip():
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page_num, page in enumerate(pdf_reader.pages):
                        try:
                            page_text = page.extract_text()
                            if page_text:
                                text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
                        except Exception as page_error:
                            print(f"警告: PyPDF2第{page_num + 1}页处理失败: {str(page_error)}")
                            continue

            return text.strip()

        except Exception as e:
            print(f"提取PDF文本时出错: {str(e)}")
            return ""

    def _split_contents(self, text: str) -> List[str]:
        """按页面拆分PDF内容，保持每页内容的完整性"""
        contents = []

        # 使用页面分隔符来拆分内容
        # PDF文本提取时我们添加了"--- Page X ---"分隔符
        page_separator = r'\n--- Page \d+ ---\n'
        pages = re.split(page_separator, text)

        # 过滤和清理每个页面的内容
        for page in pages:
            page_content = page.strip()

            # 移除可能的页面编号残留
            page_content = re.sub(r'^--- Page \d+ ---$', '', page_content, flags=re.MULTILINE).strip()

            # 如果页面内容有实际内容，则保留
            if page_content and len(page_content) > 10:
                # 进一步清理：移除过多的空白行
                page_content = re.sub(r'\n\s*\n\s*\n', '\n\n', page_content)

                # 确保页面内容不会太短（除非是特殊页面如图表页）
                if len(page_content) >= 20:
                    contents.append(page_content)
                elif len(page_content) >= 5:
                    # 对于很短的页面，添加提示信息
                    page_content += f"\n\n注意：此页面内容较短，可能包含图表、表格或图片等视觉元素。"
                    contents.append(page_content)

        # 如果没有找到页面分隔符，将整个文本作为一个内容片段
        if not contents and text.strip():
            # 尝试按段落分割，但保持内容的完整性
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            if len(paragraphs) <= 5:
                # 如果段落较少，作为整体处理
                contents = ['\n\n'.join(paragraphs)]
            else:
                # 如果段落较多，按几个段落一组进行分割
                contents = []
                for i in range(0, len(paragraphs), 3):
                    group = paragraphs[i:i+3]
                    grouped_content = '\n\n'.join(group)
                    if len(grouped_content) > 30:
                        contents.append(grouped_content)

        print(f"按页面分割完成，共 {len(contents)} 个内容片段")
        for i, content in enumerate(contents[:3]):  # 只打印前3个片段的预览
            print(f"页面 {i+1}: {len(content)} 字符 - {content[:50]}...")

        return contents

    def _classify_contents_by_topic(self, contents: List[str], existing_topics: List[str] = None) -> Dict[str, List[str]]:
        """按知识点分类内容"""
        if existing_topics is None:
            existing_topics = []

        classified = {}

        for content in contents:
            topic = self._classify_content_topic(content, existing_topics)
            if topic not in classified:
                classified[topic] = []
            classified[topic].append(content)

        return classified

    def _classify_content_topic(self, content_text: str, existing_topics: List[str] = None) -> str:
        """使用LLM对内容进行智能知识点分类，优先使用现有知识点"""
        if existing_topics is None:
            existing_topics = []

        # 如果内容文本太短，使用通用分类
        if len(content_text.strip()) < 30:
            return "未分类"

        # 构建现有知识点列表
        topics_list = ""
        if existing_topics:
            topics_list = "\n现有知识点列表：\n" + "\n".join([f"- {topic}" for topic in existing_topics])

        # 使用LLM进行智能知识点分类
        prompt = f"""作为一名专业的教育内容分析师，请分析以下内容涉及的核心知识点，并为其选择或生成最合适的知识点名称：

内容：
{content_text}

{topics_list}

知识点分类要求：
1. **优先匹配现有知识点**：如果内容与现有知识点相似度大于等于60%，请直接使用现有知识点名称
2. **创建新知识点**：当没有足够接近的现有知识点时，再创建新的知识点名称
3. 知识点名称要简洁、准确，体现具体的知识概念（2-10个字）
4. 知识点名称要便于文件夹命名（不要包含特殊字符）
5. 如果是英文内容，可以使用英文知识点；中文内容使用中文知识点

分类原则：
- 按照内容的**核心知识点**进行分类，而不是按主题或章节
- 例如："利率期货"、"期权定价"、"风险管理"、"债券估值"等具体知识概念
- 优先选用最接近的现有知识点（即使只有60%-70%匹配度，也请尽量复用）
- 只有当现有知识点都与内容明显不符时才创建新知识点
- 新知识点应该准确反映内容的核心知识概念

请直接返回知识点名称，不要其他解释。"""

        try:
            if self.llm_client is None:
                return "未分类"

            response = self.llm_client.generate_response(prompt)
            topic = response.strip()

            # 清理主题名称，确保适合作为文件夹名
            topic = self._clean_topic_name(topic)

            # 如果LLM给出了新主题，尝试匹配现有主题
            if existing_topics:
                matched_topic, similarity = self._match_existing_topic(topic, existing_topics)
                if matched_topic:
                    if similarity < self.SIMILAR_TOPIC_THRESHOLD:
                        print(f"提示: '{topic}' 与现有知识点 '{matched_topic}' 相似度 {similarity:.2f}，仍选择已有分类以保持一致。")
                    return matched_topic

            # 验证返回的主题是否有效
            if topic and len(topic) >= 2 and len(topic) <= 15:
                return topic
            else:
                print(f"LLM返回无效知识点: '{topic}'，使用默认分类")
                return "未分类"

        except Exception as e:
            print(f"LLM知识点分类失败: {str(e)}")
            return "未分类"

    def _match_existing_topic(self, topic: str, existing_topics: List[str]) -> Tuple[Optional[str], float]:
        """根据相似度匹配最接近的现有知识点"""
        best_topic = None
        best_similarity = 0.0
        topic_lower = topic.lower()

        for existing in existing_topics:
            ratio = SequenceMatcher(None, topic_lower, existing.lower()).ratio()
            if ratio > best_similarity:
                best_similarity = ratio
                best_topic = existing

        if best_topic and best_similarity >= self.SIMILAR_TOPIC_THRESHOLD:
            return best_topic, best_similarity

        # 若未达到默认阈值，但也不想随意创建新主题，可根据最高相似度决定
        if best_topic and best_similarity >= 0.45:
            return best_topic, best_similarity

        return None, best_similarity

    def _clean_topic_name(self, topic: str) -> str:
        """清理知识点名称，确保适合作为文件夹名"""
        import re

        # 移除常见的解释性前缀和后缀
        topic = re.sub(r'^(主题：|主题是：|知识点：|知识点是：|分类为：|归类为：|属于：)', '', topic.strip())
        topic = re.sub(r'(主题|知识点|分类|归类)$', '', topic)

        # 移除引号和特殊字符
        topic = re.sub(r'["\'""'']', '', topic)
        topic = re.sub(r'[<>:"/\\|?*]', '', topic)

        # 清理空白字符
        topic = re.sub(r'\s+', '_', topic.strip())

        # 如果太长，截取前15个字符
        if len(topic) > 15:
            topic = topic[:15]

        # 如果为空，返回默认值
        return topic if topic else "未分类"

    def _get_existing_topics(self, output_dir: str) -> List[str]:
        """扫描输出目录获取现有知识点列表"""
        existing_topics = []

        try:
            output_path = Path(output_dir)
            if not output_path.exists():
                return existing_topics

            # 扫描所有PDF文件夹
            for pdf_folder in output_path.glob("pdf_*"):
                if pdf_folder.is_dir():
                    # 检查process文件夹
                    process_dir = pdf_folder / "process"
                    if process_dir.exists():
                        # 获取所有主题文件夹名称
                        for topic_folder in process_dir.iterdir():
                            if topic_folder.is_dir() and topic_folder.name != "uncategorized":
                                existing_topics.append(topic_folder.name)

                    # 兼容旧版本，也检查PDF文件夹下的直接主题文件夹
                    else:
                        for subfolder in pdf_folder.iterdir():
                            if subfolder.is_dir() and subfolder.name not in ["process", "uncategorized"]:
                                existing_topics.append(subfolder.name)

            # 去重并排序
            existing_topics = list(set(existing_topics))
            existing_topics.sort()

            print(f"发现现有知识点: {existing_topics}")

        except Exception as e:
            print(f"扫描现有知识点时出错: {str(e)}")

        return existing_topics

    def _get_topic_folder_name(self, topic: str) -> str:
        """获取知识点文件夹名称"""
        # 直接使用清理后的主题名称作为文件夹名
        return topic if topic and topic != "未分类" else "uncategorized"

    
    def _determine_question_type(self, question_text: str) -> str:
        """判断题目类型"""
        if "选择" in question_text or "A." in question_text or "B." in question_text:
            return "选择题"
        elif "填空" in question_text or "____" in question_text or "（）" in question_text:
            return "填空题"
        elif "判断" in question_text or "对错" in question_text or "√" in question_text or "×" in question_text:
            return "判断题"
        elif "简答" in question_text or "简述" in question_text or "说明" in question_text:
            return "简答题"
        elif "计算" in question_text or "求" in question_text:
            return "计算题"
        elif "分析" in question_text or "讨论" in question_text:
            return "分析题"
        else:
            return "其他题"

    def _process_single_content(self, content_text: str, content_idx: int, topic: str = None) -> Dict[str, Any]:
        """处理单个PDF内容片段"""
        # 清理内容文本
        content_text = re.sub(r'\s+', ' ', content_text).strip()

        # 预处理信息
        if topic is None:
            topic = self._classify_content_topic(content_text)

        # 创建基础数据结构
        content_data = self.create_data_structure(
            index=f"pdf_content_{content_idx:04d}",
            raw_content=content_text,
            tag=f"{topic},待处理",
            infor=f"知识点: {topic}, 待LLM分析"
        )

        # 使用LLM处理内容，让LLM判断内容类型
        processed_data = self._process_content_with_llm(content_text, topic)
        content_data.update(processed_data)

        return content_data

    def process_content_with_llm(self, content: str) -> Dict[str, Any]:
        """实现基类的抽象方法 - 使用LLM处理内容"""
        # PDF处理器使用_process_content_with_llm来处理单个内容
        return self._process_content_with_llm(content, "其他")

    def _process_content_with_llm(self, content: str, topic: str) -> Dict[str, Any]:
        """使用LLM处理内容"""
        prompt = f"""作为一名专业的教育内容分析师，请分析以下内容，判断其类型并进行深度分析：

内容：
{content}

主题：{topic}

分析要求：
1. **内容类型判断**：判断这是"question"（题目）还是"material"（学习材料）
   - 题目特征：包含问题、要求解答、有明确任务、包含选择/填空/计算等
   - 材料特征：概念介绍、背景说明、理论解释、案例描述等学习内容

2. **内容分析**：根据内容类型进行相应分析
   - 如果是题目：提供解题思路、答案、考查知识点
   - 如果是材料：提炼核心概念、学习要点、应用场景
   - 如果内容简短：根据已有信息推测其背景和含义

请以JSON格式返回分析结果：
{{
    "content_type": "question或material",
    "content_subtype": "具体类型（如：选择题、材料内容、概念介绍等）",
    "knowledge_tags": "3-6个相关知识点标签，用逗号分隔",
    "content_summary": "200-400字的内容概述和分析（如果内容简短，请推测其背景）",
    "difficulty_level": "简单|中等|困难",
    "key_concepts": "核心概念或技能要点",
    "answer": "如果是题目，提供答案；如果是材料，提供学习要点"
}}

注意：即使内容很短，也要基于已有信息进行分析和推测，不要返回空值。"""

        try:
            # 检查LLM客户端是否可用
            if self.llm_client is None:
                raise Exception("LLM客户端未初始化")

            # 调试：记录LLM输入数据
            self._debug_llm_interaction(prompt, content[:100] + "..." if len(content) > 100 else content, topic)

            response = self.llm_client.generate_response(prompt)

            # 调试：记录LLM输出数据
            self._debug_llm_response(response, topic)

            parsed_response = self.parse_llm_response(response)

            # 获取LLM返回的内容
            content_summary = parsed_response.get("content_summary", "")
            knowledge_tags = parsed_response.get("knowledge_tags", "")

            # 如果content_summary为空，根据已有信息生成基础分析
            if not content_summary and content.strip():
                content_type = parsed_response.get("content_type", "material")
                if content_type == "material":
                    # 对于学习材料的简短内容，生成基于上下文的分析
                    content_summary = f"这是一个关于{topic}的学习材料片段。内容包含了{content[:50]}等关键信息，属于金融风险管理的相关知识。虽然是片段信息，但可以通过与其他相关材料的结合来构建完整的知识体系。"
                else:
                    # 对于题目的简短内容
                    content_summary = f"这是一个关于{topic}的题目片段。内容为{content[:50]}，可能需要结合其他材料来理解完整的问题背景和解题要求。建议查阅相关的背景资料以获得完整的题目信息。"

            # 如果knowledge_tags为空，基于知识点生成基础标签
            if not knowledge_tags:
                knowledge_tags = f"{topic},风险管理,金融分析,月度报告"

            return {
                "tag": knowledge_tags,
                "infor": content_summary[:200] + "..." if len(content_summary) > 200 else content_summary,
                "content_type": parsed_response.get("content_type", "material"),
                "content_subtype": parsed_response.get("content_subtype", "未分类"),
                "answer": parsed_response.get("answer", ""),
                "content_summary": content_summary,
                "difficulty_level": parsed_response.get("difficulty_level", "中等"),
                "key_concepts": parsed_response.get("key_concepts", ""),
                "topic": topic,
                "llm_processed": True,
                "llm_client_type": "mock" if hasattr(self.llm_client, '__class__') and "Mock" in self.llm_client.__class__.__name__ else "real"
            }

        except Exception as e:
            error_msg = f"LLM处理内容时出错: {str(e)}"
            print(error_msg)

            # 记录详细错误信息
            error_details = {
                "error_type": type(e).__name__,
                "error_message": str(e),
                "content_topic": topic,
                "content_preview": content[:100] + "..." if len(content) > 100 else content
            }

            # 将错误信息写入日志文件
            self._log_error(error_details)

            return {
                "tag": f"{topic},处理失败",
                "infor": f"LLM处理失败: {str(e)}",
                "content_type": "material",  # 错误时默认为材料
                "content_subtype": "处理失败",
                "answer": "",
                "content_summary": "",
                "difficulty_level": "中等",
                "key_concepts": "",
                "topic": topic,
                "llm_processed": False,
                "error_info": error_details
            }

    def _get_type_specific_instruction(self, question_type: str) -> str:
        """根据题目类型提供特定的处理指导"""
        instructions = {
            "选择题": """
针对选择题，请：
1. 分析每个选项的正确性
2. 给出正确答案及详细解释
3. 说明其他选项错误的原因
4. 总结相关知识点""",

            "填空题": """
针对填空题，请：
1. 提供准确的填空答案
2. 解释答案的推理过程
3. 列出相关的背景知识
4. 说明填空处要考查的概念""",

            "判断题": """
针对判断题，请：
1. 明确判断对错
2. 提供详细的判断依据
3. 解释相关原理和概念
4. 举例说明类似情况""",

            "简答题": """
针对简答题，请：
1. 提供简洁准确的答案
2. 分要点列出关键内容
3. 补充相关的背景信息
4. 说明实际应用场景""",

            "计算题": """
针对计算题，请：
1. 详细列出计算步骤
2. 说明使用的公式和原理
3. 给出最终计算结果
4. 分析结果的意义""",

            "分析题": """
针对分析题，请：
1. 深入分析问题背景
2. 从多个角度进行论证
3. 提供有见地的观点
4. 支持分析的理论依据""",

            "其他题": """
请根据题目具体要求：
1. 准确理解题目意图
2. 提供有针对性的解答
3. 说明解题思路和方法
4. 列出涉及的知识点"""
        }

        return instructions.get(question_type, instructions["其他题"])

    def _debug_llm_interaction(self, prompt: str, content_preview: str, topic: str) -> None:
        """调试：记录LLM交互数据"""
        import json
        import os

        try:
            # 创建调试日志目录
            debug_dir = "debug_logs"
            ensure_dir(debug_dir)

            # 创建LLM交互日志文件
            debug_file = os.path.join(debug_dir, "llm_interactions.jsonl")

            # 写入LLM输入数据（JSONL格式，每行一个JSON对象）
            with open(debug_file, 'a', encoding='utf-8') as f:
                log_entry = {
                    "timestamp": datetime.now().isoformat(),
                    "type": "llm_input",
                    "topic": topic,
                    "content_preview": content_preview,
                    "prompt": prompt,
                    "prompt_length": len(prompt)
                }
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')

            # 同时输出到控制台供用户查看
            print(f"\n=== LLM输入数据调试 ===")
            print(f"知识点: {topic}")
            print(f"内容预览: {content_preview}")
            print(f"提示词长度: {len(prompt)} 字符")
            print(f"提示词预览: {prompt[:300]}...")
            print("========================\n")

        except Exception as e:
            print(f"写入LLM调试日志失败: {str(e)}")

    def _debug_llm_response(self, response: str, topic: str) -> None:
        """调试：记录LLM响应数据"""
        import json
        import os

        try:
            # 创建调试日志目录
            debug_dir = "debug_logs"
            ensure_dir(debug_dir)

            # 创建LLM交互日志文件
            debug_file = os.path.join(debug_dir, "llm_interactions.jsonl")

            # 写入LLM输出数据（JSONL格式，每行一个JSON对象）
            with open(debug_file, 'a', encoding='utf-8') as f:
                log_entry = {
                    "timestamp": datetime.now().isoformat(),
                    "type": "llm_output",
                    "topic": topic,
                    "response": response,
                    "response_length": len(response)
                }
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')

            # 同时输出到控制台供用户查看
            print(f"\n=== LLM输出数据调试 ===")
            print(f"知识点: {topic}")
            print(f"响应长度: {len(response)} 字符")
            print(f"响应内容: {response}")
            print("========================\n")

        except Exception as e:
            print(f"写入LLM响应调试日志失败: {str(e)}")

    def _log_error(self, error_details: Dict[str, Any]) -> None:
        """记录错误信息到日志文件"""
        import json
        import os

        try:
            # 创建日志目录
            log_dir = "logs"
            ensure_dir(log_dir)

            # 创建错误日志文件
            log_file = os.path.join(log_dir, "pdf_processing_errors.jsonl")

            # 写入错误信息（JSONL格式，每行一个JSON对象）
            with open(log_file, 'a', encoding='utf-8') as f:
                log_entry = {
                    "timestamp": datetime.now().isoformat(),
                    **error_details
                }
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')

        except Exception as e:
            print(f"写入错误日志失败: {str(e)}")

    def _generate_document_summary(self, contents: List[Dict[str, Any]], pdf_dir: Path, pdf_name: str) -> None:
        """生成PDF文档总结"""
        if not contents:
            return

        # 统计信息
        topic_stats = {}
        content_type_stats = {"question": 0, "material": 0}
        subtype_stats = {}
        difficulty_stats = {"简单": 0, "中等": 0, "困难": 0}

        for content in contents:
            topic = content.get("topic", "其他")
            content_type = content.get("content_type", "material")
            subtype = content.get("content_subtype", "未分类")
            difficulty = content.get("difficulty_level", "中等")

            topic_stats[topic] = topic_stats.get(topic, 0) + 1
            content_type_stats[content_type] = content_type_stats.get(content_type, 0) + 1
            subtype_stats[subtype] = subtype_stats.get(subtype, 0) + 1
            difficulty_stats[difficulty] = difficulty_stats.get(difficulty, 0) + 1

        # 生成总结内容
        summary_content = {
            "pdf_name": pdf_name,
            "total_contents": len(contents),
            "topic_distribution": topic_stats,
            "content_type_distribution": content_type_stats,
            "subtype_distribution": subtype_stats,
            "difficulty_distribution": difficulty_stats,
            "generated_time": datetime.now().isoformat(),
        }

        # 保存总结JSON文件
        summary_file = pdf_dir / "summary.json"
        write_json(summary_content, str(summary_file))

        # 保存易读的文本总结
        summary_text_file = pdf_dir / "summary.txt"
        summary_text = f"""# {pdf_name} PDF文档分析

## 基本统计
- 内容片段总数: {len(contents)}
- 分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 内容类型分布
- 题目: {content_type_stats['question']} 个
- 学习材料: {content_type_stats['material']} 个

## 主题分布
{chr(10).join([f"- {topic}: {count} 个" for topic, count in topic_stats.items()])}

## 子类型分布
{chr(10).join([f"- {subtype}: {count} 个" for subtype, count in subtype_stats.items()])}

## 难度分布
- 简单: {difficulty_stats['简单']} 个
- 中等: {difficulty_stats['中等']} 个
- 困难: {difficulty_stats['困难']} 个
"""

        with open(summary_text_file, 'w', encoding='utf-8') as f:
            f.write(summary_text)
