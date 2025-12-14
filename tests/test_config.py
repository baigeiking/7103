"""
测试配置模块
"""
import pytest
import os
from src.config import get_config, load_env_config, validate_config


class TestConfig:
    """测试配置功能"""
    
    def test_get_config(self):
        """测试获取配置"""
        config = get_config()
        
        assert "paths" in config
        assert "models" in config
        assert "rag_agent" in config
        assert "traditional_rag" in config
    
    def test_config_paths(self):
        """测试路径配置"""
        config = get_config()
        paths = config["paths"]
        
        assert "data" in paths
        assert "processed_data" in paths
        assert "store" in paths
    
    def test_config_models(self):
        """测试模型配置"""
        config = get_config()
        models = config["models"]
        
        assert "embedding" in models
        assert "llm" in models
    
    def test_load_env_config(self, mock_env_config):
        """测试加载环境变量配置"""
        env_config = load_env_config()
        
        assert "openrouter_api_key" in env_config
        assert env_config["openrouter_api_key"] == "test_key"
        assert env_config["llm_provider"] == "openrouter"
        assert env_config["llm_api_key_mode"] == "openrouter"
    
    def test_load_env_config_missing(self, monkeypatch):
        """测试缺少环境变量"""
        # 清除所有相关环境变量
        for key in ["OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"]:
            monkeypatch.delenv(key, raising=False)
        
        env_config = load_env_config()
        # 如果环境中有配置，则不为空；否则为空
        assert isinstance(env_config["openrouter_api_key"], str)
    
    def test_validate_config_valid(self, mock_env_config):
        """测试验证有效配置"""
        config = get_config()
        env_config = load_env_config()
        
        is_valid, errors = validate_config(config, env_config)
        assert is_valid
        assert len(errors) == 0
    
    def test_validate_config_invalid(self, monkeypatch):
        """测试验证无效配置"""
        # 清除必需的环境变量
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        
        config = get_config()
        env_config = {
            "openai_api_key": "",
            "anthropic_api_key": "",
            "openrouter_api_key": ""
        }
        
        is_valid, errors = validate_config(config, env_config)
        assert not is_valid
        assert len(errors) > 0
    
    def test_config_immutability(self):
        """测试配置不可变性"""
        config1 = get_config()
        config2 = get_config()
        
        # 修改config1不应影响config2
        config1["test_key"] = "test_value"
        assert "test_key" not in config2


class TestEnvironmentVariables:
    """测试环境变量处理"""
    
    def test_openrouter_config(self, monkeypatch):
        """测试OpenRouter配置"""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test_openrouter_key")
        monkeypatch.setenv("OPENROUTER_MODEL", "test_model")
        monkeypatch.setenv("LLM_PROVIDER", "openrouter")
        monkeypatch.setenv("LLM_API_KEY_MODE", "openrouter")
        
        env_config = load_env_config()
        assert env_config["openrouter_api_key"] == "test_openrouter_key"
        assert env_config["openrouter_model"] == "test_model"
        assert env_config["llm_provider"] == "openrouter"
        assert env_config["llm_api_key_mode"] == "openrouter"
    
    def test_openai_config(self, monkeypatch):
        """测试OpenAI配置"""
        monkeypatch.setenv("OPENAI_API_KEY", "test_openai_key")
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("LLM_API_KEY_MODE", "openai")
        
        env_config = load_env_config()
        assert env_config["openai_api_key"] == "test_openai_key"
        assert env_config["llm_provider"] == "openai"
        assert env_config["llm_api_key_mode"] == "openai"
    
    def test_anthropic_config(self, monkeypatch):
        """测试Anthropic配置"""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test_anthropic_key")
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("LLM_API_KEY_MODE", "openai_compatible")
        
        env_config = load_env_config()
        assert env_config["anthropic_api_key"] == "test_anthropic_key"
        assert env_config["llm_provider"] == "anthropic"
        assert env_config["llm_api_key_mode"] == "openai_compatible"
    
    def test_embedding_config(self, monkeypatch):
        """测试Embedding配置"""
        monkeypatch.setenv("EMBEDDING_MODEL", "test_embedding_model")
        
        env_config = load_env_config()
        assert env_config["embedding_model"] == "test_embedding_model"
    
    def test_vector_db_config(self, monkeypatch):
        """测试向量数据库配置"""
        monkeypatch.setenv("VECTOR_DB_TYPE", "chroma")
        
        env_config = load_env_config()
        assert env_config["vector_db_type"] == "chroma"
    
    def test_default_values(self, monkeypatch):
        """测试默认值"""
        # 清除所有环境变量
        for key in os.environ.copy():
            if key.startswith(("OPENROUTER_", "OPENAI_", "ANTHROPIC_", "EMBEDDING_", "LLM_", "VECTOR_")):
                monkeypatch.delenv(key, raising=False)
        
        env_config = load_env_config()
        
        # 检查默认值
        assert env_config["llm_provider"] in ["openrouter", "openai", "anthropic", "openai_compatible", "mock", ""]
        assert env_config["llm_api_key_mode"] in ["openrouter", "openai", "openai_compatible", ""]
        assert env_config["vector_db_type"] in ["chroma", "chromadb", "faiss", ""]

    def test_llm_api_key_mode_config(self, monkeypatch):
        """测试API Key模式配置"""
        monkeypatch.setenv("LLM_API_KEY_MODE", "openrouter")
        env_config = load_env_config()
        assert env_config["llm_api_key_mode"] == "openrouter"
