#!/usr/bin/env python3
"""
测试PDF内容分割和LLM输入数据
"""

import os
import sys
import json
from pathlib import Path

# 添加项目根路径，确保可以导入src模块
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.processors.pdf_processor import PDFProcessor
from src.utils.llm_utils import MockLLMClient

def test_pdf_processing():
    """测试PDF处理，输出分割后的内容和LLM输入数据"""

    # 创建测试输出目录
    test_output_dir = Path("test_output")
    test_output_dir.mkdir(exist_ok=True)

    # 创建Mock LLM客户端
    llm_client = MockLLMClient()

    # 创建PDF处理器
    pdf_processor = PDFProcessor(llm_client)

    # 查找测试PDF文件
    test_pdfs = []
    documents_dir = Path("store/documents")

    # 查找exam目录下的PDF文件
    exam_dir = documents_dir / "exam"
    if exam_dir.exists():
        for pdf_file in exam_dir.glob("*.pdf"):
            test_pdfs.append(pdf_file)

    # 查找ppt目录下的PDF文件（如果有的话）
    ppt_dir = documents_dir / "ppt"
    if ppt_dir.exists():
        for pdf_file in ppt_dir.glob("*.pdf"):
            test_pdfs.append(pdf_file)

    if not test_pdfs:
        print("未找到PDF测试文件")
        return

    print(f"找到 {len(test_pdfs)} 个PDF文件进行测试")

    # 测试每个PDF文件
    for pdf_file in test_pdfs[:1]:  # 只测试第一个文件
        print(f"\n=== 测试文件: {pdf_file.name} ===")

        try:
            # 1. 提取PDF文本
            print("1. 提取PDF文本...")
            pdf_text = pdf_processor._extract_pdf_text(str(pdf_file))

            if not pdf_text:
                print("PDF文本提取失败")
                continue

            print(f"   提取的文本长度: {len(pdf_text)} 字符")

            # 2. 分割内容
            print("\n2. 按页面分割内容...")
            contents = pdf_processor._split_contents(pdf_text)

            print(f"   分割得到 {len(contents)} 个页面内容")

            # 3. 保存分割后的内容
            split_output = {
                "pdf_file": str(pdf_file),
                "total_pages": len(contents),
                "split_contents": []
            }

            for i, content in enumerate(contents):
                content_info = {
                    "page_number": i + 1,
                    "content_length": len(content),
                    "content_preview": content[:200] + "..." if len(content) > 200 else content,
                    "full_content": content
                }
                split_output["split_contents"].append(content_info)

                print(f"   第{i+1}页: {len(content)} 字符")

            # 保存分割结果
            split_file = test_output_dir / f"{pdf_file.stem}_split_contents.json"
            with open(split_file, 'w', encoding='utf-8') as f:
                json.dump(split_output, f, ensure_ascii=False, indent=2)

            print(f"\n分割结果已保存到: {split_file}")

            # 4. 测试LLM输入数据
            print("\n3. 测试LLM输入数据...")

            # 模拟获取现有主题
            existing_topics = pdf_processor._get_existing_topics(str(test_output_dir / "exam"))

            llm_inputs = []

            # 只测试前3个页面的LLM输入
            for i, content in enumerate(contents[:3]):
                print(f"\n   第{i+1}页 LLM输入测试:")

                # 获取主题分类的LLM输入
                topic_prompt = pdf_processor._classify_content_topic.__func__(pdf_processor, content, existing_topics)

                # 获取内容分析的LLM输入
                processed_data = pdf_processor._process_content_with_llm(content, f"第{i+1}页")

                llm_input_info = {
                    "page_number": i + 1,
                    "content_length": len(content),
                    "content_preview": content[:100] + "..." if len(content) > 100 else content,
                    "existing_topics": existing_topics,
                    "processed_data": processed_data
                }

                llm_inputs.append(llm_input_info)

                print(f"   主题: {processed_data.get('topic', '未分类')}")
                print(f"   标签: {processed_data.get('tag', '')}")
                print(f"   infor: {processed_data.get('infor', '')[:100]}...")
                print(f"   内容类型: {processed_data.get('content_type', '')}")

            # 保存LLM输入数据
            llm_input_file = test_output_dir / f"{pdf_file.stem}_llm_inputs.json"
            with open(llm_input_file, 'w', encoding='utf-8') as f:
                json.dump(llm_inputs, f, ensure_ascii=False, indent=2)

            print(f"\nLLM输入数据已保存到: {llm_input_file}")

            # 5. 输出第一个页面的完整内容用于检查
            if contents:
                print(f"\n4. 第一页完整内容 ({len(contents[0])} 字符):")
                print("-" * 50)
                print(contents[0])
                print("-" * 50)

                # 保存第一页内容到单独文件
                first_page_file = test_output_dir / f"{pdf_file.stem}_page_1_content.txt"
                with open(first_page_file, 'w', encoding='utf-8') as f:
                    f.write(f"PDF文件: {pdf_file}\n")
                    f.write(f"总页数: {len(contents)}\n")
                    f.write(f"第一页字符数: {len(contents[0])}\n")
                    f.write("=" * 50 + "\n")
                    f.write(contents[0])

                print(f"第一页内容已保存到: {first_page_file}")

        except Exception as e:
            print(f"处理 {pdf_file} 时出错: {str(e)}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_pdf_processing()
