#!/usr/bin/env python3
"""
测试PPT分割后输入给LLM前的原始内容
专门提取PPT分割后的原始内容，不经过LLM处理
"""

import os
import sys
import json
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.processors.ppt_processor import PPTProcessor

def extract_ppt_content_before_llm():
    """提取PPT分割后输入给LLM前的原始内容"""
    
    # 创建测试输出目录
    test_output_dir = Path("test_output")
    test_output_dir.mkdir(exist_ok=True)

    # 查找测试PPT文件
    test_ppts = []
    
    # 检查当前目录下的PPT文件
    for ppt_file in Path(".").glob("*.ppt*"):
        test_ppts.append(ppt_file)
    
    # 检查文档目录下的PPT文件
    documents_dir = Path("store/documents")
    if documents_dir.exists():
        for ppt_file in documents_dir.glob("*.ppt*"):
            test_ppts.append(ppt_file)
        
        # 检查ppt子目录
        ppt_dir = documents_dir / "ppt"
        if ppt_dir.exists():
            for ppt_file in ppt_dir.glob("*.ppt*"):
                test_ppts.append(ppt_file)

    if not test_ppts:
        print("未找到PPT测试文件")
        return

    print(f"找到 {len(test_ppts)} 个PPT文件进行测试")

    # 测试第一个PPT文件
    ppt_file = test_ppts[0]
    print(f"\n=== 测试文件: {ppt_file.name} ===")

    try:
        # 创建PPT处理器（不需要LLM客户端）
        ppt_processor = PPTProcessor(llm_client=None)

        # 1. 读取PPT文件
        print("1. 读取PPT文件...")
        try:
            from pptx import Presentation
            prs = Presentation(str(ppt_file))
            print(f"   读取的幻灯片数量: {len(prs.slides)} 页")
        except Exception as e:
            print(f"   PPT文件读取失败: {str(e)}")
            return

        # 2. 提取多模态内容
        print("\n2. 提取幻灯片内容...")
        raw_contents = []

        for slide_idx, slide in enumerate(prs.slides):
            print(f"   处理第{slide_idx+1}页...")

            # 提取多模态内容
            extracted_content = ppt_processor.extract_multimodal_content(slide, slide_idx)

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
                raw_text = f"第{slide_idx+1}页幻灯片内容：\n{raw_text}\n\n注意：此页面内容较少，可能包含图表、表格或图片等视觉元素。"

            content_data = {
                "slide_number": slide_idx + 1,
                "content_length": len(raw_text),
                "raw_content": raw_text,  # 这是分割后的原始内容
                "text_count": len(extracted_content["text_content"]),
                "image_count": len(extracted_content["images_info"]),
                "chart_count": len(extracted_content["charts_info"]),
                "shape_count": len(extracted_content["shapes_info"]),
                "content_preview": raw_text[:200] + "..." if len(raw_text) > 200 else raw_text,
                "word_count": len(raw_text.split()),
                "character_count": len(raw_text),
                "line_count": len(raw_text.split('\n'))
            }

            raw_contents.append(content_data)

        # 3. 保存原始内容到JSON文件
        output_file = test_output_dir / f"{ppt_file.stem}_slide_contents.json"

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(raw_contents, f, ensure_ascii=False, indent=2)

        print(f"\n分割后的原始内容已保存到: {output_file}")
        print(f"总共保存了 {len(raw_contents)} 个幻灯片的原始内容")

        # 4. 显示前3个幻灯片的内容预览
        print("\n3. 原始内容预览 (前3页):")
        print("=" * 60)

        for i, content_data in enumerate(raw_contents[:3]):
            print(f"\n--- 第 {content_data['slide_number']} 页 ---")
            print(f"文本段落: {content_data['text_count']}")
            print(f"图片数量: {content_data['image_count']}")
            print(f"图表数量: {content_data['chart_count']}")
            print(f"形状数量: {content_data['shape_count']}")
            print(f"内容长度: {content_data['content_length']} 字符")
            print(f"字数: {content_data['word_count']}")
            print(f"行数: {content_data['line_count']}")
            print(f"内容预览:\n{content_data['content_preview']}")
            print("-" * 40)

        # 5. 保存详细统计信息
        stats_file = test_output_dir / f"{ppt_file.stem}_slide_stats.json"
        stats = {
            "ppt_name": ppt_file.name,
            "total_slides": len(raw_contents),
            "total_characters": sum([c['character_count'] for c in raw_contents]),
            "total_words": sum([c['word_count'] for c in raw_contents]),
            "total_lines": sum([c['line_count'] for c in raw_contents]),
            "total_text_paragraphs": sum([c['text_count'] for c in raw_contents]),
            "total_images": sum([c['image_count'] for c in raw_contents]),
            "total_charts": sum([c['chart_count'] for c in raw_contents]),
            "total_shapes": sum([c['shape_count'] for c in raw_contents]),
            "average_characters_per_slide": sum([c['character_count'] for c in raw_contents]) / len(raw_contents),
            "average_words_per_slide": sum([c['word_count'] for c in raw_contents]) / len(raw_contents),
            "slide_details": raw_contents
        }

        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print(f"\n详细统计信息已保存到: {stats_file}")

    except Exception as e:
        print(f"处理 {ppt_file} 时出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    extract_ppt_content_before_llm()
