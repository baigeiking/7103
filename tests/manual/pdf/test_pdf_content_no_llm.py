#!/usr/bin/env python3
"""
测试PDF分割后输入给LLM前的原始内容 - 完全不使用LLM
专门提取PDF分割后的原始内容，使用简单的规则分类
"""

import os
import sys
import json
import re
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.processors.pdf_processor import PDFProcessor

def extract_pdf_content_no_llm():
    """提取PDF分割后输入给LLM前的原始内容，完全不使用LLM"""
    
    # 创建测试输出目录
    test_output_dir = Path("test_output")
    test_output_dir.mkdir(exist_ok=True)

    # 查找测试PDF文件
    documents_dir = Path("store/documents")
    test_pdfs = []

    # 查找exam目录下的PDF文件
    exam_dir = documents_dir / "exam"
    if exam_dir.exists():
        for pdf_file in exam_dir.glob("*.pdf"):
            test_pdfs.append(pdf_file)

    if not test_pdfs:
        print("未找到PDF测试文件")
        return

    print(f"找到 {len(test_pdfs)} 个PDF文件进行测试")

    # 测试第一个PDF文件
    pdf_file = test_pdfs[0]
    print(f"\n=== 测试文件: {pdf_file.name} ===")

    try:
        # 创建PDF处理器（不需要LLM客户端）
        pdf_processor = PDFProcessor(llm_client=None)

        # 1. 提取PDF文本
        print("1. 提取PDF文本...")
        pdf_text = pdf_processor._extract_pdf_text(str(pdf_file))

        if not pdf_text:
            print("PDF文本提取失败")
            return

        print(f"   提取的文本长度: {len(pdf_text)} 字符")

        # 2. 分割内容（按页面拆分）
        print("\n2. 按页面分割内容...")
        contents = pdf_processor._split_contents(pdf_text)

        print(f"   分割得到 {len(contents)} 个页面内容")

        # 3. 创建包含分割后原始内容的JSON数据结构（完全不调用LLM）
        print("\n3. 创建分割内容数据结构...")
        raw_contents = []

        for i, content in enumerate(contents):
            print(f"   处理第{i+1}页 ({len(content)} 字符)...")

            # 简单主题分类（基于内容特征，完全不调用LLM）
            content_lower = content.lower()
            
            if re.search(r'question|select.*one|mark.*out', content_lower):
                topic = "题目内容"
            elif re.search(r'financial|rate|interest|yield', content_lower):
                topic = "金融内容"
            elif re.search(r'risk|management|credit', content_lower):
                topic = "风险管理"
            elif re.search(r'started|completed|grade|time taken', content_lower):
                topic = "测验信息"
            elif re.search(r'correct answer|the correct answer is', content_lower):
                topic = "答案信息"
            else:
                topic = "其他内容"

            content_data = {
                "page_number": i + 1,
                "content_length": len(content),
                "raw_content": content,  # 这是分割后的原始内容
                "topic": topic,
                "content_preview": content[:200] + "..." if len(content) > 200 else content,
                "word_count": len(content.split()),
                "character_count": len(content),
                "line_count": len(content.split('\n'))
            }

            raw_contents.append(content_data)

        # 4. 保存原始内容到JSON文件
        output_file = test_output_dir / f"{pdf_file.stem}_no_llm_split_contents.json"

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(raw_contents, f, ensure_ascii=False, indent=2)

        print(f"\n分割后的原始内容已保存到: {output_file}")
        print(f"总共保存了 {len(raw_contents)} 个页面的原始内容")

        # 5. 显示前3个页面的内容预览
        print("\n4. 原始内容预览 (前3页):")
        print("=" * 60)

        for i, content_data in enumerate(raw_contents[:3]):
            print(f"\n--- 第 {content_data['page_number']} 页 ---")
            print(f"主题: {content_data['topic']}")
            print(f"内容长度: {content_data['content_length']} 字符")
            print(f"字数: {content_data['word_count']}")
            print(f"行数: {content_data['line_count']}")
            print(f"内容预览:\n{content_data['content_preview']}")
            print("-" * 40)

        # 6. 保存详细统计信息
        stats_file = test_output_dir / f"{pdf_file.stem}_no_llm_content_stats.json"
        stats = {
            "pdf_name": pdf_file.name,
            "total_pages": len(raw_contents),
            "total_characters": sum([c['character_count'] for c in raw_contents]),
            "total_words": sum([c['word_count'] for c in raw_contents]),
            "total_lines": sum([c['line_count'] for c in raw_contents]),
            "average_characters_per_page": sum([c['character_count'] for c in raw_contents]) / len(raw_contents),
            "average_words_per_page": sum([c['word_count'] for c in raw_contents]) / len(raw_contents),
            "page_details": raw_contents
        }

        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print(f"\n详细统计信息已保存到: {stats_file}")

        print("\n✅ 测试完成！整个过程完全没有调用LLM")

    except Exception as e:
        print(f"处理 {pdf_file} 时出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    extract_pdf_content_no_llm()
