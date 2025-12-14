"""
测试工具函数模块
"""
import pytest
import json
from pathlib import Path


class TestFileUtils:
    """测试文件工具函数"""
    
    def test_read_json(self, temp_dir):
        """测试读取JSON文件"""
        from src.utils.file_utils import read_json
        
        test_file = Path(temp_dir) / "test.json"
        test_data = {"key": "value", "number": 123}
        
        with open(test_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        result = read_json(test_file)
        assert result == test_data
    
    def test_write_json(self, temp_dir):
        """测试写入JSON文件"""
        from src.utils.file_utils import write_json
        
        test_file = Path(temp_dir) / "output.json"
        test_data = {"test": "data", "list": [1, 2, 3]}
        
        write_json(test_data, test_file)
        
        with open(test_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        assert result == test_data
    
    def test_write_json_nested_dir(self, temp_dir):
        """测试写入JSON到嵌套目录"""
        from src.utils.file_utils import write_json
        
        test_file = Path(temp_dir) / "nested" / "dir" / "output.json"
        test_data = {"nested": "data"}
        
        write_json(test_data, test_file)
        assert test_file.exists()
    
    def test_list_files(self, temp_dir):
        """测试列出文件"""
        from src.utils.file_utils import list_files
        
        # 创建测试文件
        (Path(temp_dir) / "file1.txt").touch()
        (Path(temp_dir) / "file2.json").touch()
        subdir = Path(temp_dir) / "subdir"
        subdir.mkdir()
        (subdir / "file3.txt").touch()
        
        # 测试非递归
        files = list_files(temp_dir, recursive=False)
        assert len(files) >= 2
        
        # 测试递归
        files = list_files(temp_dir, recursive=True)
        assert len(files) >= 3
    
    def test_list_files_with_extensions(self, temp_dir):
        """测试按扩展名列出文件"""
        from src.utils.file_utils import list_files
        
        (Path(temp_dir) / "file1.txt").touch()
        (Path(temp_dir) / "file2.json").touch()
        (Path(temp_dir) / "file3.pdf").touch()
        
        txt_files = list_files(temp_dir, extensions=[".txt"], recursive=False)
        assert len(txt_files) == 1
        assert txt_files[0].suffix == ".txt"
    
    def test_ensure_dir(self, temp_dir):
        """测试确保目录存在"""
        from src.utils.file_utils import ensure_dir
        
        new_dir = Path(temp_dir) / "new" / "nested" / "dir"
        result = ensure_dir(new_dir)
        assert result.exists()
        assert result.is_dir()
    
    def test_get_file_size(self, temp_dir):
        """测试获取文件大小"""
        from src.utils.file_utils import get_file_size
        
        test_file = Path(temp_dir) / "test.txt"
        test_content = "Hello World" * 100
        test_file.write_text(test_content)
        
        size = get_file_size(test_file)
        assert size > 0
        assert size == len(test_content.encode('utf-8'))
    
    def test_safe_filename(self):
        """测试安全文件名生成"""
        from src.utils.file_utils import safe_filename
        
        assert safe_filename("test<file>.txt") == "test_file_.txt"
        assert safe_filename("file:with*special?chars") == "file_with_special_chars"
        # 多个空格会被合并为一个
        result = safe_filename("  spaces  .txt  ")
        assert "spaces" in result and ".txt" in result
        
        # 测试长文件名
        long_name = "a" * 300
        safe_name = safe_filename(long_name)
        assert len(safe_name) <= 255


class TestTextUtils:
    """测试文本工具函数"""
    
    def test_count_tokens(self):
        """测试token计数"""
        from src.utils.text_utils import count_tokens
        
        text = "这是一个测试文本"
        count = count_tokens(text)
        assert count > 0
        assert isinstance(count, int)
    
    def test_count_tokens_empty(self):
        """测试空文本token计数"""
        from src.utils.text_utils import count_tokens
        
        assert count_tokens("") == 0
    
    def test_count_tokens_with_model(self):
        """测试指定模型的token计数"""
        from src.utils.text_utils import count_tokens
        
        text = "Hello world"
        count1 = count_tokens(text, "gpt-3.5-turbo")
        count2 = count_tokens(text, "gpt-4")
        assert count1 > 0
        assert count2 > 0
    
    def test_count_tokens_unknown_model(self):
        """测试未知模型的token计数"""
        from src.utils.text_utils import count_tokens
        
        text = "Test text"
        count = count_tokens(text, "unknown-model")
        assert count > 0
    
    def test_truncate_text(self):
        """测试文本截断"""
        from src.utils.text_utils import truncate_text
        
        text = "这是一个很长的文本" * 100
        truncated = truncate_text(text, max_tokens=50)
        assert len(truncated) < len(text)
    
    def test_truncate_text_short(self):
        """测试短文本截断"""
        from src.utils.text_utils import truncate_text
        
        text = "短文本"
        truncated = truncate_text(text, max_tokens=100)
        assert truncated == text
    
    def test_clean_text(self):
        """测试文本清理"""
        from src.utils.text_utils import clean_text
        
        text = "  这是   一个  \n  测试   文本  "
        cleaned = clean_text(text)
        assert cleaned == "这是 一个 测试 文本"
    
    def test_split_text_into_chunks(self):
        """测试文本分块"""
        from src.utils.text_utils import split_text_into_chunks
        
        text = "这是一个测试文本。" * 100
        chunks = split_text_into_chunks(text, max_tokens=100, min_tokens=20, overlap=10)
        assert len(chunks) > 1
        assert all(isinstance(chunk, str) for chunk in chunks)
    
    def test_split_text_into_chunks_short(self):
        """测试短文本分块"""
        from src.utils.text_utils import split_text_into_chunks
        
        text = "短文本"
        chunks = split_text_into_chunks(text, max_tokens=100, min_tokens=5)
        assert len(chunks) >= 1
    
    def test_extract_keywords(self):
        """测试关键词提取"""
        from src.utils.text_utils import extract_keywords
        
        text = "机器学习是人工智能的重要分支。机器学习包括深度学习和传统机器学习。"
        keywords = extract_keywords(text, max_keywords=5)
        assert len(keywords) <= 5
        # 关键词提取返回的是单词列表
        assert isinstance(keywords, list)
        assert len(keywords) > 0
    
    def test_extract_keywords_empty(self):
        """测试空文本关键词提取"""
        from src.utils.text_utils import extract_keywords
        
        keywords = extract_keywords("")
        assert keywords == []
    
    def test_format_text_for_display(self):
        """测试文本格式化显示"""
        from src.utils.text_utils import format_text_for_display
        
        text = "这是一个很长的文本" * 50
        formatted = format_text_for_display(text, max_length=100)
        assert len(formatted) <= 100
        assert formatted.endswith("...")
    
    def test_format_text_for_display_short(self):
        """测试短文本格式化显示"""
        from src.utils.text_utils import format_text_for_display
        
        text = "短文本"
        formatted = format_text_for_display(text, max_length=100)
        assert formatted == text
    
    def test_detect_language_chinese(self):
        """测试中文语言检测"""
        from src.utils.text_utils import detect_language
        
        text = "这是一段中文文本"
        lang = detect_language(text)
        assert lang == "chinese"
    
    def test_detect_language_english(self):
        """测试英文语言检测"""
        from src.utils.text_utils import detect_language
        
        text = "This is an English text"
        lang = detect_language(text)
        assert lang == "english"
    
    def test_detect_language_empty(self):
        """测试空文本语言检测"""
        from src.utils.text_utils import detect_language
        
        lang = detect_language("")
        assert lang == "unknown"
