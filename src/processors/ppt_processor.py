"""
PPT处理器 - 处理PowerPoint文件
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

try:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False
    print("警告: 未安装python-pptx，无法处理PPT文件")

from .base_processor import BaseProcessor
from ..utils import write_json, ensure_dir, safe_filename

class PPTProcessor(BaseProcessor):
    """PPT文件处理器"""

    def __init__(self, llm_client=None):
        super().__init__(llm_client)
        if not PPTX_AVAILABLE:
            raise ImportError("需要安装python-pptx: pip install python-pptx")

    def process_file(self, file_path: str, output_dir: str) -> str:
        """处理PPT文件"""
        try:
            # 创建输出目录
            ppt_name = Path(file_path).stem
            chapter_dir = Path(output_dir) / f"ppt_{safe_filename(ppt_name)}"
            chapter_dir.mkdir(parents=True, exist_ok=True)

            # 创建process文件夹用于存储JSON文件（按照新要求）
            process_dir = chapter_dir / "process"
            process_dir.mkdir(exist_ok=True)

            # 读取PPT文件
            prs = Presentation(file_path)

            # 存储所有页面数据用于章节级总结
            all_page_data = []

            # 处理每一页幻灯片
            for slide_idx, slide in enumerate(prs.slides):
                # 计算幻灯片处理进度 (0.1-0.9之间)
                slide_progress = 0.1 + (slide_idx + 1) / len(prs.slides) * 0.8
                self._update_progress(
                    f"处理第{slide_idx + 1}/{len(prs.slides)}页",
                    slide_progress,
                    f"幻灯片 {slide_idx + 1}/{len(prs.slides)}"
                )

                page_data = self._process_slide(slide, slide_idx)
                all_page_data.append(page_data)

                # 保存页面数据到process文件夹
                page_file = process_dir / f"slide_{slide_idx:04d}.json"
                self.save_processed_data(page_data, str(page_file))

                self.processed_count += 1

            # 生成章节级总结
            self._update_progress("生成章节总结", 0.95, f"共{len(prs.slides)}页")

            # 生成章节级总结
            self._generate_chapter_summary(all_page_data, chapter_dir)

            print(f"PPT处理完成: {ppt_name}, 共处理 {len(prs.slides)} 页")
            return str(chapter_dir)

        except Exception as e:
            print(f"处理PPT文件 {file_path} 时出错: {str(e)}")
            self.error_count += 1
            return None

    def _process_slide(self, slide, slide_idx: int) -> Dict[str, Any]:
        """处理单页幻灯片"""
        # 提取多模态内容
        extracted_content = self.extract_multimodal_content(slide, slide_idx)

        # 构建完整的原始内容
        raw_content_parts = []
        if extracted_content["text_content"]:
            raw_content_parts.append(f"文本内容：\n{chr(10).join(extracted_content['text_content'])}")
        if extracted_content["images_info"]:
            raw_content_parts.append(f"图片信息：\n{chr(10).join(extracted_content['images_info'])}")
        if extracted_content["charts_info"]:
            raw_content_parts.append(f"图表信息：\n{chr(10).join(extracted_content['charts_info'])}")
        if extracted_content["shapes_info"]:
            raw_content_parts.append(f"形状信息：\n{chr(10).join(extracted_content['shapes_info'])}")

        raw_text = "\n\n".join(raw_content_parts) if raw_content_parts else "此页面无内容"

        # 检查内容长度，如果太短则提供更多上下文
        if len(raw_text.strip()) < 30:
            print(f"警告: 第{slide_idx+1}页内容过短 (长度: {len(raw_text)}), 可能是提取不完整")
            # 如果内容太短，至少添加幻灯片编号信息
            raw_text = f"第{slide_idx+1}页幻灯片内容：\n{raw_text}\n\n注意：此页面内容较少，可能包含图表、表格或图片等视觉元素。"

        # 创建基础数据结构
        page_data = self.create_data_structure(
            index=f"ppt_slide_{slide_idx:04d}",
            raw_content=raw_text,
            tag="",  # 稍后由LLM填充
            infor=f"图片数量: {len(extracted_content['images_info'])}, 图表数量: {len(extracted_content['charts_info'])}, 其他形状: {len(extracted_content['shapes_info'])}"
        )

        # 使��LLM处理页面内容，让LLM返回content_type
        processed_data = self.process_content_with_llm(
            raw_text,
            {
                "slide_number": slide_idx + 1,
                "media_count": len(extracted_content["images_info"]) + len(extracted_content["charts_info"]),
                "text_count": len(extracted_content["text_content"]),
                "shapes_count": len(extracted_content["shapes_info"])
            }
        )
        page_data.update(processed_data)

        return page_data

    def extract_multimodal_content(self, slide, slide_idx: int) -> Dict[str, List[str]]:
        """提取幻灯片的多模态内容"""
        text_content = []
        images_info = []
        charts_info = []
        shapes_info = []

        for shape in slide.shapes:
            # 提取文本内容
            if hasattr(shape, "text") and shape.text.strip():
                text_content.append(shape.text.strip())

            # 提取图片信息
            elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    # 尝试获取图片尺寸信息
                    if hasattr(shape, 'width') and hasattr(shape, 'height'):
                        images_info.append(f"图片_{len(images_info)+1}: 宽度={shape.width}, 高度={shape.height}")
                    else:
                        images_info.append(f"图片_{len(images_info)+1}: 位置信息可用")
                except:
                    images_info.append(f"图片_{len(images_info)+1}: 基本图片")

            # 提取图表信息
            elif hasattr(shape, 'chart'):
                try:
                    chart_type = "图表"
                    if hasattr(shape.chart, 'chart_type'):
                        chart_type = f"{shape.chart.chart_type}图表"
                    charts_info.append(f"图表_{len(charts_info)+1}: {chart_type}")
                except:
                    charts_info.append(f"图表_{len(charts_info)+1}: 标准图表")

            # 提取其他形状信息
            else:
                shape_info = f"形状_{len(shapes_info)+1}"
                try:
                    if hasattr(shape, 'shape_type'):
                        shape_type_name = str(shape.shape_type).split('.')[-1] if '.' in str(shape.shape_type) else str(shape.shape_type)
                        shape_info += f": {shape_type_name}"
                    if hasattr(shape, 'width') and hasattr(shape, 'height'):
                        shape_info += f" (宽:{shape.width}, 高:{shape.height})"
                    shapes_info.append(shape_info)
                except:
                    shapes_info.append(shape_info)

        return {
            "text_content": text_content,
            "images_info": images_info,
            "charts_info": charts_info,
            "shapes_info": shapes_info
        }

    def _generate_chapter_summary(self, all_page_data: List[Dict[str, Any]], chapter_dir: Path) -> None:
        """生成章节级总结"""
        if not all_page_data:
            return

        # 汇总所有页面内容进行总结
        all_content = []
        all_tags = []

        for i, page_data in enumerate(all_page_data):
            # 获取页面内容预览
            content_preview = page_data.get('raw', '')[:300] + "..." if len(page_data.get('raw', '')) > 300 else page_data.get('raw', '')
            all_content.append(f"第{i+1}页:\n{content_preview}")

            # 收集页面标签
            page_tags = page_data.get('tag', '')
            if page_tags:
                all_tags.extend([tag.strip() for tag in page_tags.split(',') if tag.strip()])

        combined_content = "\n\n".join(all_content)

        # 统计高频标签
        from collections import Counter
        top_tags = [tag for tag, count in Counter(all_tags).most_common(8)]

        # 生成章节总结提示
        summary_prompt = f"""作为一名专业的教学分析师，请为以下PPT章节生成简洁的学习总结：

章节内容（共{len(all_page_data)}页）：
{combined_content}

收集到的主要标签：{', '.join(top_tags)}

请生成章节总结，要求：
1. 简明扼要地概括章节主要内容
2. 突出核心知识点和学习要点
3. 提供实用的学习建议
4. 总结在200-400字之间

请直接返回总结内容，不要JSON格式，要自然流畅的文本。"""

        try:
            # 调用LLM生成总结
            response = self.llm_client.generate_response(summary_prompt)
            summary_content = response.strip()

            # 保存为简单的txt文件（按照提案要求）
            summary_text_file = chapter_dir / "summary.txt"
            current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            summary_text = f"""# {chapter_dir.name} 章节学习总结

## 章节概述
{summary_content}

## 主要标签
{chr(10).join([f"- {tag}" for tag in top_tags])}

## 统计信息
- 总页面数: {len(all_page_data)}
- 总结生成时间: {current_time}
"""

            with open(summary_text_file, 'w', encoding='utf-8') as f:
                f.write(summary_text)

        except Exception as e:
            print(f"生成章节总结时出错: {str(e)}")
            # 生成基础版本的总结文件
            summary_text_file = chapter_dir / "summary.txt"
            basic_summary = f"""# {chapter_dir.name} 章节总结

本章包含{len(all_page_data)}页幻灯片。

主要标签：{', '.join(top_tags) if top_tags else '无标签信息'}

生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
            with open(summary_text_file, 'w', encoding='utf-8') as f:
                f.write(basic_summary)

    def process_content_with_llm(self, content: str, metadata: Dict = None) -> Dict[str, Any]:
        """使用LLM处理PPT内容"""
        if not content or content.strip() == "此页面无内容":
            return {
                "tag": "空白页面",
                "infor": "此页面无文本内容",
                "llm_processed": False
            }

        slide_number = metadata.get("slide_number", 1) if metadata else 1
        media_count = metadata.get("media_count", 0) if metadata else 0
        text_count = metadata.get("text_count", 0) if metadata else 0

        prompt = f"""作为一名专业的教学分析师，请深度分析以下PPT页面（第{slide_number}页）：

页面内容：
{content}

页面信息：
- 媒体元素数量：{media_count}
- 文本段落数量：{text_count}

分析要求：
1. **内容主题**：识别页面的核心主题和��学要点
2. **视觉元素**：分析图片、图表等媒体的教学价值
3. **知识层次**：判断内容的难度和重要性
4. **学习价值**：提炼对学生理解的帮助程度

请以JSON格式返回分析结果：
{{
    "content_type": "material",  # PPT内容都是材料类型
    "content_subtype": "具体类型（如：概念讲解、图表说明、案例分析等）",
    "content_tags": "4-7个精准关键词，用逗号分隔，覆盖主题、概念、领域",
    "page_summary": "300-600字的详细解释，说明页面内容、教学要点和学习价值",
    "difficulty_level": "简单|中等|困难",
    "key_concepts": "核心概念或知识点"
}}

生成标准：
- 标签要具有代表性和检索价值
- 详细解释要全面且有条理
- 体现教学内容的层次和关联"""

        try:
            response = self.llm_client.generate_response(prompt)
            parsed_response = self.parse_llm_response(response)

            return {
                "tag": parsed_response.get("content_tags", "未分类"),
                "infor": parsed_response.get("page_summary", ""),
                "content_type": parsed_response.get("content_type", "material"),
                "content_subtype": parsed_response.get("content_subtype", "PPT页面"),
                "difficulty_level": parsed_response.get("difficulty_level", "中等"),
                "key_concepts": parsed_response.get("key_concepts", ""),
                "llm_processed": True
            }

        except Exception as e:
            print(f"LLM处理PPT内容时出错: {str(e)}")
            return {
                "tag": "处理失败",
                "infor": f"LLM处理失败: {str(e)}",
                "content_type": "material",  # 错误时默认为材料
                "content_subtype": "处理失败",
                "difficulty_level": "中等",
                "key_concepts": "",
                "llm_processed": False
            }

    def extract_slide_images(self, slide, output_dir: str, slide_idx: int) -> List[str]:
        """提取幻灯片中的图片"""
        image_paths = []
        try:
            for i, shape in enumerate(slide.shapes):
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    # 保存图片
                    image_bytes = shape.image.blob
                    image_ext = shape.image.ext
                    image_filename = f"slide_{slide_idx}_image_{i}.{image_ext}"
                    image_path = Path(output_dir) / "images" / image_filename

                    ensure_dir(image_path.parent)
                    with open(image_path, 'wb') as img_file:
                        img_file.write(image_bytes)

                    image_paths.append(str(image_path))

        except Exception as e:
            print(f"提取图片时出错: {str(e)}")

        return image_paths
