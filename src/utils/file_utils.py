"""
文件处理工具
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Union

def ensure_dir(path: Union[str, Path]) -> Path:
    """确保目录存在"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def list_files(
    directory: Union[str, Path],
    extensions: List[str] = None,
    recursive: bool = True
) -> List[Path]:
    """列出目录中的文件"""
    directory = Path(directory)
    files = []

    if recursive:
        pattern = "**/*"
    else:
        pattern = "*"

    for file_path in directory.glob(pattern):
        if file_path.is_file():
            if extensions is None or file_path.suffix.lower() in extensions:
                files.append(file_path)

    return sorted(files)

def read_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """读取JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def write_json(data: Dict[str, Any], file_path: Union[str, Path], indent: int = 2) -> None:
    """写入JSON文件"""
    ensure_dir(Path(file_path).parent)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)

def get_file_size(file_path: Union[str, Path]) -> int:
    """获取文件大小（字节）"""
    return Path(file_path).stat().st_size

def safe_filename(filename: str) -> str:
    """生成安全的文件名"""
    import re
    # 移除或替换不安全的字符
    safe_chars = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # 移除多余的空格和点
    safe_chars = re.sub(r'\s+', ' ', safe_chars).strip(' .')
    return safe_chars[:255]  # 限制长度