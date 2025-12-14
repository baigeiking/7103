"""
文本处理工具
"""

import re
import tiktoken
from typing import List, Tuple

def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """计算文本的token数量"""
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except KeyError:
        # 如果找不到对应的编码，使用默认的cl100k_base
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

def truncate_text(text: str, max_tokens: int, model: str = "gpt-3.5-turbo") -> str:
    """截断文本以适应token限制"""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text

    truncated_tokens = tokens[:max_tokens]
    return encoding.decode(truncated_tokens)

def clean_text(text: str) -> str:
    """清理文本，移除多余的空白字符"""
    # 移除多余的空白字符
    text = re.sub(r'\s+', ' ', text)
    # 移除首尾空白
    text = text.strip()
    return text

def split_text_into_chunks(
    text: str,
    max_tokens: int = 800,
    min_tokens: int = 50,
    overlap: int = 50,
    model: str = "gpt-3.5-turbo"
) -> List[str]:
    """将长文本分割成指定token大小的块"""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(text)
    chunks = []

    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = encoding.decode(chunk_tokens)

        # 只有当块长度超过最小token限制时才添加
        if count_tokens(chunk_text, model) >= min_tokens:
            chunks.append(chunk_text)

        # 下一个块的开始位置（考虑重叠）
        start = end - overlap if end < len(tokens) else end

    return chunks

def extract_keywords(text: str, max_keywords: int = 10) -> List[str]:
    """从文本中提取关键词"""
    # 简单的关键词提取方法
    # 这里可以使用更复杂的NLP方法如TF-IDF、TextRank等
    words = re.findall(r'\b\w+\b', text.lower())

    # 过滤停用词（简化版）
    stop_words = {'的', '是', '在', '有', '和', '与', '或', '但', '如果', '就', '都', '而', '及', '以及', '等'}
    words = [word for word in words if word not in stop_words and len(word) > 1]

    # 统计词频
    word_freq = {}
    for word in words:
        word_freq[word] = word_freq.get(word, 0) + 1

    # 返回频率最高的关键词
    return [word for word, _ in sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:max_keywords]]

def format_text_for_display(text: str, max_length: int = 200) -> str:
    """格式化文本用于显示"""
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + "..."

def detect_language(text: str) -> str:
    """检测文本的主要语言"""
    # 简单的语言检测
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    total_chars = len(re.sub(r'\s', '', text))

    if total_chars == 0:
        return 'unknown'

    chinese_ratio = chinese_chars / total_chars
    if chinese_ratio > 0.3:
        return 'chinese'
    else:
        return 'english'