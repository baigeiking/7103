"""
PDF处理器 - 处理PDF文件（主要用于试卷）
"""

import os
import re
import json
import warnings
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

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
    """PDF文件处理器（主要用于试卷处理）"""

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
            exam_dir = Path(output_dir) / f"exam_{safe_filename(pdf_name)}"
            exam_dir.mkdir(parents=True, exist_ok=True)

            self._update_progress("开始提取PDF文本", 0.1, pdf_name)

            # 提取PDF文本
            pdf_text = self._extract_pdf_text(file_path)
            if not pdf_text:
                print(f"PDF文件 {file_path} 提取文本失败")
                return None

            self._update_progress("文本提取完成，开始拆分题目", 0.3, f"提取了{len(pdf_text)}个字符")

            # 拆分题目
            questions = self._split_questions(pdf_text)
            if not questions:
                print(f"PDF文件 {file_path} 未找到题目")
                return None

            self._update_progress(f"找到{len(questions)}个题目，开始分类处理", 0.4, f"文件: {pdf_name}")

            # 按主题分类题目
            classified_questions = self._classify_questions_by_topic(questions)

            # 创建process文件夹用于存储JSON文件（按照新要求）
            process_dir = exam_dir / "process"
            process_dir.mkdir(parents=True, exist_ok=True)

            # 处理每个主题的题目
            processed_questions = []
            for topic, topic_questions in classified_questions.items():
                # 创建主题文件夹（在process文件夹下）
                topic_folder_name = self._get_topic_folder_name(topic)
                topic_dir = process_dir / topic_folder_name
                topic_dir.mkdir(parents=True, exist_ok=True)

                for i, question_text in enumerate(topic_questions):
                    # 计算题目处理的进度 (0.4-0.9之间)
                    question_progress = 0.4 + (len(processed_questions) + 1) / len(questions) * 0.5
                    self._update_progress(
                        f"处理{topic}主题第{i+1}题",
                        question_progress,
                        f"文件: {pdf_name} - {topic} - 题目{i+1}"
                    )

                    question_data = self._process_single_question(question_text, len(processed_questions), topic)
                    processed_questions.append(question_data)

                    # 按照提案要求命名文件："{topic}有关的第N题.json"
                    question_filename = f"{topic}有关的第{i+1}题.json"
                    question_file = topic_dir / question_filename
                    self.save_processed_data(question_data, str(question_file))

                    self.processed_count += 1

            # 生成试卷总结
            self._update_progress("生成试卷总结", 0.95, f"文件: {pdf_name}")
            self._generate_exam_summary(processed_questions, exam_dir, pdf_name)

            print(f"PDF处理完成: {pdf_name}, 共处理 {len(questions)} 道题目，分为 {len(classified_questions)} 个主题")
            return str(exam_dir)

        except Exception as e:
            print(f"处理PDF文件 {file_path} 时出错: {str(e)}")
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

    def _split_questions(self, text: str) -> List[str]:
        """拆分题目"""
        questions = []

        # 常见的题目分隔模式
        question_patterns = [
            r'\n?\s*(?:\d+\.|第\d+题|Question\s*\d+)',  # 数字题号
            r'\n?\s*[A-Z]\.\s*',  # 大字母题号 (A., B., C.)
            r'\n?\s*\(\d+\)\s*',  # 括号题号 (1), (2), (3)
            r'\n?\s*【.*?】.*?\n',  # 中文括号题目
        ]

        # 尝试按不同的模式分割
        for pattern in question_patterns:
            split_questions = re.split(pattern, text)
            if len(split_questions) > 1:  # 如果成功分割
                # 清理和过滤问题
                for i, q in enumerate(split_questions):
                    q = q.strip()
                    if q and len(q) > 10:  # 过滤太短的片段
                        questions.append(q)
                break

        # 如果没有找到明确的题目分隔符，尝试按段落分割
        if not questions:
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            # 假设每个段落可能是一个题目或题目的一部分
            for paragraph in paragraphs:
                if len(paragraph) > 20:  # 只保留较长的段落
                    questions.append(paragraph)

        return questions

    def _classify_questions_by_topic(self, questions: List[str]) -> Dict[str, List[str]]:
        """按主题分类题目"""
        classified = {}

        for question in questions:
            topic = self._classify_question_topic(question)
            if topic not in classified:
                classified[topic] = []
            classified[topic].append(question)

        return classified

    def _classify_question_topic(self, question_text: str) -> str:
        """使用LLM对题目进行智能主题分类"""
        # 如果题目文本太短，使用基础关键词分类
        if len(question_text.strip()) < 50:
            return self._basic_keyword_classification(question_text)

        # 使用LLM进行智能主题分类
        prompt = f"""作为一名专业的教育内容分析师，请分析以下题目的主题：

题目内容：
{question_text}

请为这个题目选择一个最合适的主题分类，可选主题包括：
- transformer (transformer相关内容)
- embedding (词嵌入、向量相关内容)
- 机器学习 (machine learning)
- 深度学习 (deep learning)
- 自然语言处理 (NLP)
- 计算机视觉 (computer vision)
- 数据结构 (data structures)
- 数据库 (database)
- 操作系统 (operating systems)
- 计算机网络 (computer networks)
- 基础概念 (basic concepts)
- 其他 (others)

请直接返回最匹配的主题名称，不要其他解释。例如：transformer"""

        try:
            if self.llm_client is None:
                return self._basic_keyword_classification(question_text)

            response = self.llm_client.generate_response(prompt)
            topic = response.strip().lower()

            # 验证返回的主题是否在允许的列表中
            valid_topics = ["transformer", "embedding", "机器学习", "深度学习", "自然语言处理",
                           "计算机视觉", "数据结构", "数���库", "操作系统", "计算机网络", "基础概念",
                           "风险管理", "其他"]

            for valid_topic in valid_topics:
                if valid_topic in topic:
                    return valid_topic

            # 如果LLM返回的主题不在列表中，使用基础分类
            return self._basic_keyword_classification(question_text)

        except Exception as e:
            print(f"LLM主题分类失败，使用基础分类: {str(e)}")
            return self._basic_keyword_classification(question_text)

    
    def _get_topic_folder_name(self, topic: str) -> str:
        """获取主题文件夹名称"""
        folder_mapping = {
            "transformer": "transformer",
            "embedding": "embedding",
            "机器学习": "machine_learning",
            "深度学习": "deep_learning",
            "自然语言处理": "nlp",
            "计算机视觉": "computer_vision",
            "数据结构": "data_structures",
            "数据库": "database",
            "操作系统": "operating_systems",
            "计算机网络": "computer_networks",
            "基础概念": "basic_concepts",
            "风险管理": "risk_management",
            "其他": "others"
        }
        return folder_mapping.get(topic, "others")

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

    def _process_single_question(self, question_text: str, question_idx: int, topic: str = None) -> Dict[str, Any]:
        """处理单个题目"""
        # 清理问题文本
        question_text = re.sub(r'\s+', ' ', question_text).strip()

        # 预处理信息
        if topic is None:
            topic = self._classify_question_topic(question_text)
        question_type = self._determine_question_type(question_text)

        # 创建基础数据结构
        question_data = self.create_data_structure(
            index=f"exam_question_{question_idx:04d}",
            raw_content=question_text,
            tag=f"{topic},{question_type}",
            infor=f"主题: {topic}, 类型: {question_type}"
        )

        # 使用LLM处理题目
        processed_data = self._process_question_with_llm(question_text, topic, question_type)
        question_data.update(processed_data)

        return question_data

    def process_content_with_llm(self, content: str) -> Dict[str, Any]:
        """实现基类的抽象方法 - 使用LLM处理内容"""
        # PDF处理器使用_process_question_with_llm来处理单个题目
        # 这里提供一个通用实现
        return self._process_question_with_llm(content, "其他", "其他题")
    
    def _process_question_with_llm(self, question: str, topic: str, question_type: str) -> Dict[str, Any]:
        """使用LLM处理题目"""
        # 根据题型调整处理策略
        type_specific_instruction = self._get_type_specific_instruction(question_type)

        prompt = f"""作为一名专业的教育助手，请分析并解答以下{question_type}：

题目内容：
{question}

题目主题：{topic}

{type_specific_instruction}

请以JSON格式返回分析结果，格式如下：
{{
    "answer": "根据题目类型提供准确答案或解题过程",
    "knowledge_tags": "3-6个相关知识点标签，用逗号分隔",
    "solution_approach": "详细的解题思路、方法或分析过程",
    "difficulty_level": "简单|中等|困难",
    "tested_concepts": "本题考查的核心概念和技能",
    "related_examples": "1-2个相关的知识点应用举例（可选）"
}}"""

        try:
            # 检查LLM客户端是否可用
            if self.llm_client is None:
                raise Exception("LLM客户端未初始化")

            response = self.llm_client.generate_response(prompt)
            parsed_response = self.parse_llm_response(response)

            return {
                "tag": parsed_response.get("knowledge_tags", f"{topic},{question_type}"),
                "infor": f"答案: {parsed_response.get('answer', '')[:100] if parsed_response.get('answer') else '暂无答案'}",
                "answer": parsed_response.get("answer", ""),
                "solution_approach": parsed_response.get("solution_approach", ""),
                "difficulty_level": parsed_response.get("difficulty_level", "中等"),
                "tested_concepts": parsed_response.get("tested_concepts", ""),
                "question_type": question_type,
                "topic": topic,
                "llm_processed": True,
                "llm_client_type": "mock" if hasattr(self.llm_client, '__class__') and "Mock" in self.llm_client.__class__.__name__ else "real"
            }

        except Exception as e:
            error_msg = f"LLM处理题目时出错: {str(e)}"
            print(error_msg)

            # 记录详细错误信息
            error_details = {
                "error_type": type(e).__name__,
                "error_message": str(e),
                "question_topic": topic,
                "question_type": question_type,
                "question_preview": question[:100] + "..." if len(question) > 100 else question
            }

            # 将错误信息写入日志文件
            self._log_error(error_details)

            return {
                "tag": f"{topic},{question_type}",
                "infor": f"LLM处理失败: {str(e)}",
                "answer": "",
                "solution_approach": "",
                "difficulty_level": "中等",
                "tested_concepts": "",
                "question_type": question_type,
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

    def _generate_exam_summary(self, questions: List[Dict[str, Any]], exam_dir: Path, exam_name: str) -> None:
        """生成试卷总结"""
        if not questions:
            return

        # 统计信息
        topic_stats = {}
        type_stats = {}
        difficulty_stats = {"简单": 0, "中等": 0, "困难": 0}

        for question in questions:
            topic = question.get("topic", "其他")
            q_type = question.get("question_type", "其他题")
            difficulty = question.get("difficulty_level", "中等")

            topic_stats[topic] = topic_stats.get(topic, 0) + 1
            type_stats[q_type] = type_stats.get(q_type, 0) + 1
            difficulty_stats[difficulty] = difficulty_stats.get(difficulty, 0) + 1

        # 生成总结内容
        summary_content = {
            "exam_name": exam_name,
            "total_questions": len(questions),
            "topic_distribution": topic_stats,
            "question_type_distribution": type_stats,
            "difficulty_distribution": difficulty_stats,
            "generated_time": datetime.now().isoformat(),
        }

        # 保存总结JSON文件
        summary_file = exam_dir / "summary.json"
        write_json(summary_content, str(summary_file))

        # 保存易读的文本总结
        summary_text_file = exam_dir / "summary.txt"
        summary_text = f"""# {exam_name} 试卷分析

## 基本统计
- 题目总数: {len(questions)}
- 分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 主题分布
{chr(10).join([f"- {topic}: {count} 题" for topic, count in topic_stats.items()])}

## 题型分布
{chr(10).join([f"- {q_type}: {count} 题" for q_type, count in type_stats.items()])}

## 难度分布
- 简单: {difficulty_stats['简单']} 题
- 中等: {difficulty_stats['中等']} 题
- 困难: {difficulty_stats['困难']} 题
"""

        with open(summary_text_file, 'w', encoding='utf-8') as f:
            f.write(summary_text)
