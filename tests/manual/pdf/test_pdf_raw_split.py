#!/usr/bin/env python3
"""
测试PDF分割后的原始内容
只提取PDF分割后的原始内容，不进行任何处理
"""

import os
import sys
import json
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.processors.pdf_processor import PDFProcessor

def test_pdf_raw_split():
    """测试PDF分割后的原始内容"""
    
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
        # 创建PDF处理器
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

        # 3. 保存原始分割内容到JSON文件
        output_file = test_output_dir / f"{pdf_file.stem}_raw_split.json"

        # 只保存最基础的原始内容
        raw_contents = []
        for i, content in enumerate(contents):
            content_data = {
                "page_number": i + 1,
                "raw_content": content  # 这是分割后的原始内容
            }
            raw_contents.append(content_data)

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(raw_contents, f, ensure_ascii=False, indent=2)

        print(f"\n分割后的原始内容已保存到: {output_file}")
        print(f"总共保存了 {len(contents)} 个页面的原始内容")

        # 4. 显示前3个页面的内容预览
        print("\n3. 原始内容预览 (前3页):")
        print("=" * 60)

        for i, content_data in enumerate(raw_contents[:3]):
            print(f"\n--- 第 {content_data['page_number']} 页 ---")
            content_preview = content_data['raw_content'][:200] + "..." if len(content_data['raw_content']) > 200 else content_data['raw_content']
            print(f"内容预览:\n{content_preview}")
            print("-" * 40)

    except Exception as e:
        print(f"处理 {pdf_file} 时出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pdf_raw_split()
