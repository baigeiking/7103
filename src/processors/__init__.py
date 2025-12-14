"""
数据预处理模块
"""

from .ppt_processor import PPTProcessor
from .pdf_processor import PDFProcessor
from .ebook_processor import EbookProcessor
from .base_processor import BaseProcessor

__all__ = [
    "BaseProcessor",
    "PPTProcessor",
    "PDFProcessor",
    "EbookProcessor",
]