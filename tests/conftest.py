"""
Pytest配置文件和共享fixtures
"""
import pytest
import os
import sys
import tempfile
import shutil
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

@pytest.fixture
def temp_dir():
    """创建临时目录"""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)

@pytest.fixture
def sample_data_dir(temp_dir):
    """创建示例数据目录结构"""
    data_dir = Path(temp_dir) / "data"
    
    # 创建目录结构
    (data_dir / "ppt").mkdir(parents=True)
    (data_dir / "exam").mkdir(parents=True)
    (data_dir / "ebook").mkdir(parents=True)
    
    # 创建示例JSON文件
    import json
    
    # PPT示例数据
    ppt_data = {
        "index": "slide_1",
        "raw": "这是一个关于机器学习的PPT内容",
        "tag": "机器学习,深度学习",
        "infor": "介绍机器学习的基本概念",
        "token_count": 100,
        "llm_processed": True
    }
    with open(data_dir / "ppt" / "test_ppt.json", "w", encoding="utf-8") as f:
        json.dump(ppt_data, f, ensure_ascii=False)
    
    # Exam示例数据
    exam_data = {
        "index": "q_1",
        "raw": "什么是神经网络？",
        "tag": "神经网络,深度学习",
        "infor": "关于神经网络的基础问题",
        "token_count": 50,
        "question_type": "简答",
        "difficulty_level": "中等"
    }
    with open(data_dir / "exam" / "test_exam.json", "w", encoding="utf-8") as f:
        json.dump(exam_data, f, ensure_ascii=False)
    
    # Ebook示例数据
    ebook_data = {
        "index": "chapter_1",
        "raw": "深度学习是机器学习的一个分支",
        "tag": "深度学习,机器学习",
        "infor": "深度学习基础知识",
        "token_count": 80,
        "segment_number": 1
    }
    with open(data_dir / "ebook" / "test_ebook.json", "w", encoding="utf-8") as f:
        json.dump(ebook_data, f, ensure_ascii=False)
    
    return str(data_dir)

@pytest.fixture
def mock_env_config(monkeypatch):
    """模拟环境配置"""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test_key")
    monkeypatch.setenv("OPENROUTER_MODEL", "test_model")
    monkeypatch.setenv("EMBEDDING_MODEL", "test_embedding")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_API_KEY_MODE", "openrouter")

@pytest.fixture
def sample_documents():
    """示例文档数据"""
    return [
        {
            "id": "doc_1",
            "title": "机器学习基础",
            "category": "ppt",
            "content": "机器学习是人工智能的一个分支",
            "tags": ["机器学习", "AI"],
            "summary": "介绍机器学习基础概念",
            "metadata": {
                "token_count": 100,
                "difficulty": "easy"
            }
        },
        {
            "id": "doc_2",
            "title": "深度学习进阶",
            "category": "ebook",
            "content": "深度学习使用多层神经网络",
            "tags": ["深度学习", "神经网络"],
            "summary": "深度学习高级内容",
            "metadata": {
                "token_count": 150,
                "difficulty": "hard"
            }
        }
    ]

@pytest.fixture
def mock_llm_response():
    """模拟LLM响应"""
    return {
        "answer": "这是一个测试答案",
        "success": True,
        "retrieved_count": 2
    }
