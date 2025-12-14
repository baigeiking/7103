"""
系统配置文件
"""

import os
from pathlib import Path
from typing import Dict, Any

# 项目根目录
ROOT_DIR = Path(__file__).parent.parent

# 数据目录配置
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
STORE_DIR = ROOT_DIR / "store"  # 新增知识库目录
PPT_DATA_DIR = PROCESSED_DATA_DIR / "ppt"
EXAM_DATA_DIR = PROCESSED_DATA_DIR / "exam"
EBOOK_DATA_DIR = PROCESSED_DATA_DIR / "ebook"

# 模型配置
DEFAULT_LLM_MODEL = "gpt-3.5-turbo"
DEFAULT_FAST_MODEL = "gpt-3.5-turbo"  # 快速模型（用于简单任务，如数据源选择、标签判断）
DEFAULT_LLM_PROVIDER = "openai_compatible"  # openai_compatible, openrouter, mock
SUPPORTED_LLM_PROVIDERS = ["openai_compatible", "openrouter", "openai", "anthropic", "mock"]
DEFAULT_LLM_API_KEY_MODE = "openai_compatible"  # openai_compatible, openrouter, openai
SUPPORTED_LLM_API_KEY_MODES = ["openai_compatible", "openrouter", "openai"]
DEFAULT_OPENROUTER_MODEL = "microsoft/Phi-3-mini-128k-instruct"
DEFAULT_OPENROUTER_FAST_MODEL = "microsoft/Phi-3-mini-128k-instruct"  # OpenRouter快速模型

# LLM缓存配置
LLM_CACHE_CONFIG = {
    "enabled": True,  # 是否启用缓存
    "ttl_hours": 24,  # 缓存过期时间（小时）
    "cache_dir": "cache/llm"  # 缓存目录
}

# 嵌入模型配置（免费开源模型）
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# 其他可选的免费嵌入模型
FREE_EMBEDDING_MODELS = {
    "mini-l6": "sentence-transformers/all-MiniLM-L6-v2",
    "multilingual": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "bge-small-en": "BAAI/bge-small-en-v1.5",
    "bge-base-zh": "BAAI/bge-base-zh-v1.5"  # 中文优化
}

# OpenRouter 免费模型配置
OPENROUTER_FREE_MODELS = {
    "phi-3": "microsoft/Phi-3-mini-128k-instruct",
    "llama-3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.1",
    "gemma-7b": "google/gemma-7b-it",
    "qwen-7b": "Qwen/Qwen2-7B-Instruct"
}

# RAG Agent 配置
RAG_AGENT_CONFIG = {
    "max_batch_size": 10,
    "top_k_initial": 20,
    "top_k_final": 10,
    "max_context_length": 4000,
    "use_fast_model_for_simple_tasks": True,  # 简单任务使用快速模型
    "context_compression": True,  # 启用上下文压缩
    "max_prompt_length": 3000,  # 最大提示词长度（字符数）
}

# 传统RAG配置
TRADITIONAL_RAG_CONFIG = {
    "vector_db_type": "chromadb",  # chromadb, faiss
    "embedding_dim": 384,
    "top_k": 5,
    "similarity_threshold": 0.7,
}

# 数据处理配置
PROCESSING_CONFIG = {
    "max_tokens_per_segment": 800,
    "min_tokens_per_segment": 50,
    "supported_ppt_formats": [".pptx"],
    "supported_pdf_formats": [".pdf"],
    "supported_ebook_formats": [".pdf", ".epub", ".txt"],
}

# API配置
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "debug": False,
}

# Streamlit配置
STREAMLIT_CONFIG = {
    "title": "智能学习系统",
    "layout": "wide",
    "page_icon": "🎓",
}

# 确保目录存在
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, STORE_DIR, PPT_DATA_DIR, EXAM_DATA_DIR, EBOOK_DATA_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

def get_config() -> Dict[str, Any]:
    """获取完整配置"""
    return {
        "paths": {
            "root": str(ROOT_DIR),
            "data": str(DATA_DIR),
            "raw_data": str(RAW_DATA_DIR),
            "processed_data": str(PROCESSED_DATA_DIR),
            "store": str(STORE_DIR),
            "ppt_data": str(PPT_DATA_DIR),
            "exam_data": str(EXAM_DATA_DIR),
            "ebook_data": str(EBOOK_DATA_DIR),
        },
        "models": {
            "llm": DEFAULT_LLM_MODEL,
            "fast_llm": DEFAULT_FAST_MODEL,
            "llm_provider": DEFAULT_LLM_PROVIDER,
            "llm_api_key_mode": DEFAULT_LLM_API_KEY_MODE,
            "openrouter_model": DEFAULT_OPENROUTER_MODEL,
            "openrouter_fast_model": DEFAULT_OPENROUTER_FAST_MODEL,
            "embedding": DEFAULT_EMBEDDING_MODEL,
            "free_embedding_models": FREE_EMBEDDING_MODELS,
            "openrouter_free_models": OPENROUTER_FREE_MODELS,
        },
        "llm_cache": LLM_CACHE_CONFIG,
        "rag_agent": RAG_AGENT_CONFIG,
        "traditional_rag": TRADITIONAL_RAG_CONFIG,
        "processing": PROCESSING_CONFIG,
        "api": API_CONFIG,
        "streamlit": STREAMLIT_CONFIG,
    }

# 环境变量配置
def load_env_config():
    """加载环境变量配置"""
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")

    llm_provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)
    if llm_provider:
        llm_provider = llm_provider.strip().lower()

    llm_api_key_mode = os.getenv("LLM_API_KEY_MODE", DEFAULT_LLM_API_KEY_MODE)
    if llm_api_key_mode:
        llm_api_key_mode = llm_api_key_mode.strip().lower()

    return {
        # OpenAI API配置
        "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
        
        # Anthropic API配置
        "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY", ""),
        
        # OpenRouter API配置
        "openrouter_api_key": os.getenv("OPENROUTER_API_KEY", ""),
        "openrouter_model": os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
        "openrouter_fast_model": os.getenv("OPENROUTER_FAST_MODEL", DEFAULT_OPENROUTER_FAST_MODEL),
        
        # OpenAI Compatible API配置
        "openai_compatible_api_key": os.getenv("OPENAI_COMPATIBLE_API_KEY", ""),
        "openai_compatible_base_url": os.getenv("OPENAI_COMPATIBLE_BASE_URL", ""),
        "openai_compatible_model": os.getenv("OPENAI_COMPATIBLE_MODEL", "gpt-3.5-turbo"),
        "openai_compatible_fast_model": os.getenv("OPENAI_COMPATIBLE_FAST_MODEL", "gpt-3.5-turbo"),
        
        # 通用LLM配置
        "llm_model": os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        "fast_llm_model": os.getenv("FAST_LLM_MODEL", DEFAULT_FAST_MODEL),
        "llm_provider": llm_provider or DEFAULT_LLM_PROVIDER,
        "llm_api_key_mode": llm_api_key_mode or DEFAULT_LLM_API_KEY_MODE,
        
        # 缓存配置
        "llm_cache_enabled": os.getenv("LLM_CACHE_ENABLED", "true").lower() == "true",
        "llm_cache_ttl_hours": int(os.getenv("LLM_CACHE_TTL_HOURS", "24")),
        
        # 嵌入模型配置
        "embedding_model": os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        
        # 向量数据库配置
        "vector_db_type": os.getenv("VECTOR_DB_TYPE", "chromadb"),
    }

def validate_config(config: Dict[str, Any], env_config: Dict[str, Any]) -> tuple[bool, list[str]]:
    """
    验证配置是否有效
    
    Args:
        config: 系统配置
        env_config: 环境变量配置
        
    Returns:
        (is_valid, errors): 是否有效和错误列表
    """
    errors = []
    
    # 检查至少有一个API密钥配置
    has_api_key = any([
        env_config.get("openai_api_key"),
        env_config.get("openai_compatible_api_key"),
        env_config.get("anthropic_api_key"),
        env_config.get("openrouter_api_key")
    ])
    
    if not has_api_key:
        errors.append("至少需要配置一个API密钥（OPENAI_COMPATIBLE_API_KEY、OPENAI_API_KEY、ANTHROPIC_API_KEY或OPENROUTER_API_KEY）")
    
    # 检查LLM提供商
    provider = env_config.get("llm_provider", DEFAULT_LLM_PROVIDER)
    if provider and provider not in SUPPORTED_LLM_PROVIDERS:
        errors.append(f"不支持的LLM_PROVIDER: {provider}，可选值: {', '.join(SUPPORTED_LLM_PROVIDERS)}")
    
    # 检查API Key模式
    api_key_mode = env_config.get("llm_api_key_mode", DEFAULT_LLM_API_KEY_MODE)
    if api_key_mode and api_key_mode not in SUPPORTED_LLM_API_KEY_MODES:
        errors.append(f"不支持的LLM_API_KEY_MODE: {api_key_mode}，可选值: {', '.join(SUPPORTED_LLM_API_KEY_MODES)}")
    
    # 检查必需的路径
    required_paths = ["root", "data", "processed_data", "store"]
    for path_key in required_paths:
        if path_key not in config.get("paths", {}):
            errors.append(f"缺少必需的路径配置: {path_key}")
    
    # 检查模型配置
    if "models" not in config:
        errors.append("缺少模型配置")
    
    return len(errors) == 0, errors
