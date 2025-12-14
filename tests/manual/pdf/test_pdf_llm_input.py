#!/usr/bin/env python3
"""
测试PDF分割后，输入给LLM之前的内容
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

def test_pdf_llm_input():
    """测试PDF分割后，输入给LLM之前的内容"""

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
        # 创建PDF处理器（不需要LLM客户端用于提取分割内容）
        pdf_processor = PDFProcessor(llm_client=None)

        # 1. 提取PDF文本
        print("1. 提取PDF文本...")
        pdf_text = pdf_processor._extract_pdf_text(str(pdf_file))

        if not pdf_text:
            print("PDF文本提取失败")
            return

        print(f"   提取的文本长度: {len(pdf_text)} 字符")

        # 2. 分割内容
        print("\n2. 按页面分割内容...")
        contents = pdf_processor._split_contents(pdf_text)

        print(f"   分割得到 {len(contents)} 个页面内容")

        # 3. 模拟获取现有主题（用于LLM输入）
        print("\n3. 获取现有主题...")
        existing_topics = pdf_processor._get_existing_topics(str(test_output_dir / "exam"))
        print(f"   现有主题: {existing_topics}")

        # 4. 生成每个页面输入给LLM的完整内容
        print("\n4. 生成LLM输入内容...")
        llm_inputs = []

        for i, content in enumerate(contents):
            print(f"   处理第{i+1}页 ({len(content)} 字符)...")

            # 直接构造主题分类的LLM输入prompt（不调用函数）
            topic_prompt = f"""作为一名专业的内容分析师，请分析以下内容并为其分配合适的主题。

现有主题列表：{', '.join(existing_topics) if existing_topics else '暂无现有主题'}

待分析内容：
{content}

请执行以下任务：
1. **主题匹配分析**：检查内容是否与现有主题匹配
2. **新主题创建**：如果没有匹配的主题，创建一个简洁、准确的新主题
3. **主题命名规范**：使用中文，2-6个字，准确概括内容核心

返回JSON格式：
{{
    "topic": "分配的主题名称",
    "is_new_topic": true/false,
    "reason": "选择该主题的具体原因"
}}"""

            # 直接构造内容分析的LLM输入prompt（不调用函数）
            content_prompt = f"""作为一名专业的内容分析师，请分析以下内容并提取关键信息。

内容来源：第{i+1}页
内容正文：
{content}

分析重点：
1. **内容主题**：识别内容的核心主题和讨论要点
2. **关键信息**：提取重要的概念、数据和知识点
3. **内容类型**：判断是学习材料还是题目问题
4. **价值评估**：分析内容的学习价值和实用性

请以JSON格式返回深度分析结果：
{{
    "content_type": "material/question",
    "tag": "4-7个精准关键词，覆盖主题、概念、领域",
    "infor": "100-200字精炼概述，突出核心观点和重要信息",
    "key_points": "2-4个关键要点，用分号分隔",
    "difficulty": "简单|中等|困难",
    "summary": "内容简要总结"
}}

分析标准：
- tag要具有检索价值和代表性
- infor要准确把握内容主旨，避免"暂无分析"
- 准确区分material（学习材料）和question（题目问题）"""

            llm_input_data = {
                "page_number": i + 1,
                "content_length": len(content),
                "raw_content": content,  # 这是分割后的原始内容
                "existing_topics": existing_topics,
                "llm_inputs": {
                    "topic_classification_prompt": topic_prompt,
                    "content_analysis_prompt": content_prompt
                }
            }

            llm_inputs.append(llm_input_data)

        # 5. 保存LLM输入内容到JSON文件
        output_file = test_output_dir / f"{pdf_file.stem}_llm_input_content.json"

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(llm_inputs, f, ensure_ascii=False, indent=2)

        print(f"\nLLM输入内容已保存到: {output_file}")
        print(f"总共保存了 {len(llm_inputs)} 个页面的LLM输入数据")

        # 6. 显示前3个页面的LLM输入预览
        print("\n5. LLM输入内容预览 (前3页):")
        print("=" * 60)

        for i, llm_input in enumerate(llm_inputs[:3]):
            print(f"\n--- 第 {llm_input['page_number']} 页 ---")
            print(f"内容长度: {llm_input['content_length']} 字符")
            print(f"原始内容预览: {llm_input['raw_content'][:150]}...")
            print(f"现有主题: {llm_input['existing_topics']}")

            print("\n[主题分类LLM输入]:")
            print(llm_input['llm_inputs']['topic_classification_prompt'])

            print("\n[内容分析LLM输入]:")
            print(llm_input['llm_inputs']['content_analysis_prompt'])

            print("-" * 40)

    except Exception as e:
        print(f"处理 {pdf_file} 时出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pdf_llm_input()
