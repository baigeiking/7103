"""
电子书处理器 - 处理EPUB、TXT和部分PDF格式的电子书
"""

import os
import re
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

try:
    import PyPDF2
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    import ebooklib
    from ebooklib import epub
    from bs4 import BeautifulSoup
    EBOOK_AVAILABLE = True
except ImportError:
    EBOOK_AVAILABLE = False

if not PDF_AVAILABLE:
    print("警告: 未安装PyPDF2或pdfplumber，无法处理PDF电子书")
if not EBOOK_AVAILABLE:
    print("警告: 未安装ebooklib和beautifulsoup4，无法处理EPUB电子书")

from .base_processor import BaseProcessor
from ..utils import write_json, ensure_dir, safe_filename, split_text_into_chunks

class EbookProcessor(BaseProcessor):
    """电子书处理器"""

    def __init__(self, llm_client=None, max_tokens: int = 800):
        super().__init__(llm_client)
        self.max_tokens = max_tokens

        if not PDF_AVAILABLE and not EBOOK_AVAILABLE:
            raise ImportError("需要安装电子书处理库: pip install PyPDF2 pdfplumber ebooklib beautifulsoup4")

    def process_file(self, file_path: str, output_dir: str) -> str:
        """处理电子书文件"""
        try:
            file_path = Path(file_path)
            file_ext = file_path.suffix.lower()
            ebook_name = file_path.stem

            # 创建输出目录
            ebook_dir = Path(output_dir) / f"ebook_{safe_filename(ebook_name)}"
            ebook_dir.mkdir(parents=True, exist_ok=True)

            # 创建process文件夹用于存储JSON文件（按照新要求）
            process_dir = ebook_dir / "process"
            process_dir.mkdir(exist_ok=True)

            # 根据文件类型选择处理方法
            if file_ext == '.pdf':
                content = self._process_pdf_ebook(str(file_path))
            elif file_ext == '.epub':
                content = self._process_epub_ebook(str(file_path))
            elif file_ext == '.txt':
                content = self._process_txt_ebook(str(file_path))
            else:
                raise ValueError(f"不支持的电子书格式: {file_ext}")

            if not content:
                print(f"电子书文件 {file_path} 处理失败")
                return None

            # 分段处理
            segments = self._split_ebook_content(content)
            processed_segments = []

            for i, segment in enumerate(segments):
                # 计算段落处理进度 (0.3-0.9之间)
                segment_progress = 0.3 + (i + 1) / len(segments) * 0.6
                self._update_progress(
                    f"处理第{i+1}/{len(segments)}段",
                    segment_progress,
                    f"段落 {i+1}/{len(segments)}"
                )

                segment_data = self._process_segment(segment, i)
                processed_segments.append(segment_data)

                # 保存分段数据到process文件夹
                segment_file = process_dir / f"segment_{i:04d}.json"
                self.save_processed_data(segment_data, str(segment_file))

                self.processed_count += 1

            # 生成书籍总结
            self._update_progress("生成书籍总结", 0.95, f"共{len(segments)}段")

            # 生成书籍总结
            self._generate_book_summary(processed_segments, ebook_dir, ebook_name)

            print(f"电子书处理完成: {ebook_name}, 共处理 {len(segments)} 个段落")
            return str(ebook_dir)

        except Exception as e:
            print(f"处理电子书文件 {file_path} 时出错: {str(e)}")
            self.error_count += 1
            return None

    def _process_pdf_ebook(self, file_path: str) -> str:
        """处理PDF格式的电子书"""
        text = ""
        try:
            # 优先使用pdfplumber
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n\n"

            # 如果pdfplumber失败，使用PyPDF2
            if not text.strip():
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n\n"

            return text.strip()

        except Exception as e:
            print(f"处理PDF电子书时出错: {str(e)}")
            return ""

    def _process_epub_ebook(self, file_path: str) -> str:
        """处理EPUB格式的电子书"""
        try:
            book = epub.read_epub(file_path)
            content_parts = []

            for item in book.get_items():
                if item.get_type() == ebooklib.ITEM_DOCUMENT:
                    # 解析HTML内容
                    soup = BeautifulSoup(item.get_content(), 'html.parser')
                    text = soup.get_text()
                    if text.strip():
                        content_parts.append(text.strip())

            return "\n\n".join(content_parts)

        except Exception as e:
            print(f"处理EPUB电子书时出错: {str(e)}")
            return ""

    def _process_txt_ebook(self, file_path: str) -> str:
        """处理TXT格式的电子书"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            return content.strip()

        except UnicodeDecodeError:
            # 尝试其他编码
            for encoding in ['gbk', 'gb2312', 'latin-1']:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        content = file.read()
                    return content.strip()
                except UnicodeDecodeError:
                    continue
            print(f"无法解码文件 {file_path}")
            return ""

        except Exception as e:
            print(f"处理TXT电子书时出错: {str(e)}")
            return ""

    def _split_ebook_content(self, content: str) -> List[str]:
        """将电子书内容分割成段落"""
        # 清理文本
        content = re.sub(r'\s+', ' ', content)
        content = re.sub(r'\n\s*\n', '\n\n', content)

        # 尝试按章节分割
        chapter_patterns = [
            r'第[一二三四五六七八九十\d]+章',
            r'Chapter\s+\d+',
            r'第[一二三四五六七八九十\d]+节',
            r'\d+\.\s*[^\n]',  # 数字开头的标题
        ]

        for pattern in chapter_patterns:
            chapters = re.split(pattern, content)
            if len(chapters) > 1:  # 如果成功分割
                return [chapter.strip() for chapter in chapters if chapter.strip()]

        # 如果没有明确的章节分隔，按段落和长度分割
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]

        # 合并短段落，分割长段落
        segments = []
        current_segment = ""

        for paragraph in paragraphs:
            if len(current_segment + paragraph) < 2000:  # 避免段落过长
                current_segment += paragraph + "\n\n"
            else:
                if current_segment:
                    segments.append(current_segment.strip())
                current_segment = paragraph + "\n\n"

        if current_segment:
            segments.append(current_segment.strip())

        # 使用token分割来确保每个段落不超过限制
        final_segments = []
        for segment in segments:
            if self._count_tokens(segment) <= self.max_tokens:
                final_segments.append(segment)
            else:
                # 分割长段落
                chunks = split_text_into_chunks(segment, self.max_tokens)
                final_segments.extend(chunks)

        return final_segments

    def _count_tokens(self, text: str) -> int:
        """计算文本的token数量"""
        # 简单的token估算，实际应用中可以使用tiktoken
        return len(text) // 2  # 粗略估算

    def _process_segment(self, segment: str, segment_idx: int) -> Dict[str, Any]:
        """处理单个段落"""
        # 创建基础数据结构
        segment_data = self.create_data_structure(
            index=f"ebook_segment_{segment_idx:04d}",
            raw_content=segment,
            tag="",  # 稍后由LLM填充
            infor=f"段落 {segment_idx + 1}"
        )

        # 使用LLM处理段落
        processed_data = self.process_content_with_llm(segment, {"segment_number": segment_idx + 1})
        segment_data.update(processed_data)

        return segment_data

    def process_content_with_llm(self, content: str, metadata: Dict = None) -> Dict[str, Any]:
        """使用LLM处理电子书内容"""
        segment_num = metadata.get("segment_number", 1) if metadata else 1

        prompt = f"""作为一名专业的文本分析师，请深度解析以下电子书段落（第{segment_num}段）：

段落内容：
{content}

分析重点：
1. **核心主旨**：识别段落的中心思想和主要论点
2. **概念体系**：提取关键术语、定义和理论框架
3. **逻辑结构**：分析论证过程和例证关系
4. **知识价值**：提炼学习要点和实践指导

请以JSON格式返回深度分析结果：
{{
    "content_type": "material",  # Ebook内容都是材料类型
    "content_subtype": "具体类型（如：理论阐述、案例分析、方法说明等）",
    "content_tags": "4-7个精准关键词，覆盖主题、概念、领域",
    "segment_summary": "100-150字精炼概述，突出核心观点和重要信息",
    "key_concepts": "3-5个关键概念，用分号分隔，体现知识层次",
    "learning_points": "2-4个学习要点，用分号分隔，强调理解和应用",
    "context_relevance": "段落与整体内容的关联性和重要性",
    "difficulty_level": "简单|中等|困难"
}}

质量要求：
- 标签要具有检索价值和代表性
- 概述要准确把握段落主旨
- 概念要体现知识的体系性
- 要点要具有指导性和实用性"""

        try:
            response = self.llm_client.generate_response(prompt)
            parsed_response = self.parse_llm_response(response)

            return {
                "tag": parsed_response.get("content_tags", ""),
                "infor": f"概述: {parsed_response.get('segment_summary', '')[:150]}",
                "content_type": parsed_response.get("content_type", "material"),
                "content_subtype": parsed_response.get("content_subtype", "电子书段落"),
                "key_concepts": parsed_response.get("key_concepts", ""),
                "learning_points": parsed_response.get("learning_points", ""),
                "context_relevance": parsed_response.get("context_relevance", ""),
                "difficulty_level": parsed_response.get("difficulty_level", "中等"),
                "segment_number": segment_num,
                "llm_processed": True
            }

        except Exception as e:
            print(f"LLM处理电子书段落时出错: {str(e)}")
            return {
                "tag": "处理失败",
                "infor": f"LLM处理失败: {str(e)}",
                "content_type": "material",  # 错误时默认为材料
                "content_subtype": "处理失败",
                "key_concepts": "",
                "learning_points": "",
                "context_relevance": "",
                "difficulty_level": "中等",
                "segment_number": segment_num,
                "llm_processed": False
            }

    def _generate_book_summary(self, segments: List[Dict[str, Any]], book_dir: Path, book_name: str) -> None:
        """生成书籍总结"""
        if not segments:
            return

        # 统计信息
        total_segments = len(segments)
        processed_count = sum(1 for s in segments if s.get("llm_processed", False))
        all_tags = []
        all_concepts = []

        for segment in segments:
            tags = segment.get("tag", "")
            concepts = segment.get("key_concepts", "")
            if tags:
                all_tags.extend([tag.strip() for tag in tags.split(",") if tag.strip()])
            if concepts:
                all_concepts.extend([concept.strip() for concept in concepts.split(";") if concept.strip()])

        # 统计高频标签和概念
        from collections import Counter
        top_tags = [tag for tag, count in Counter(all_tags).most_common(10)]
        top_concepts = [concept for concept, count in Counter(all_concepts).most_common(10)]

        # 生成书籍概述
        summary_content = {
            "book_name": book_name,
            "total_segments": total_segments,
            "processed_segments": processed_count,
            "top_tags": top_tags,
            "top_concepts": top_concepts,
            "generated_time": datetime.now().isoformat(),
        }

        # 保存总结JSON文件
        summary_file = book_dir / "summary.json"
        write_json(summary_content, str(summary_file))

        # 保存易读的文本总结
        summary_text_file = book_dir / "summary.txt"
        summary_text = f"""# {book_name} 书籍分析

## 基本统计
- 总段落数: {total_segments}
- 已处理段落: {processed_count}
- 处理成功率: {processed_count/total_segments*100:.1f}%
- 分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 主要标签
{chr(10).join([f"- {tag}" for tag in top_tags])}

## 核心概念
{chr(10).join([f"- {concept}" for concept in top_concepts])}

## 使用说明
每个段落已单独保存为JSON文件，包含：
- 原始内容 (raw)
- 内容标签 (tag)
- 概述信息 (infor)
- 关键概念 (key_concepts)
- 学习要点 (learning_points)
"""

        with open(summary_text_file, 'w', encoding='utf-8') as f:
            f.write(summary_text)