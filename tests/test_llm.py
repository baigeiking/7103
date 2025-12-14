"""
测试LLM工具模块
"""
import pytest
import os
from src.config import load_env_config
from src.utils.llm_utils import (
    get_llm_client,
    get_default_llm_client,
    MockLLMClient,
    OpenRouterClient
)

# 加载环境配置
env_config = load_env_config()


class TestMockLLMClient:
    """测试Mock LLM客户端"""
    
    def test_generate_response(self):
        """测试生成回复"""
        client = MockLLMClient()
        response = client.generate_response("测试提示")
        assert isinstance(response, str)
        assert len(response) > 0
    
    def test_generate_response_summary(self):
        """测试生成概括回复"""
        client = MockLLMClient()
        response = client.generate_response("请概括这段内容")
        assert "标签" in response or "概述" in response
    
    def test_generate_response_question(self):
        """测试生成题目解答"""
        client = MockLLMClient()
        response = client.generate_response("请解答这道题目")
        assert "解答" in response or "答案" in response
    
    def test_generate_structured_response(self):
        """测试生成结构化回复"""
        client = MockLLMClient()
        schema = {"status": "string", "message": "string"}
        response = client.generate_structured_response("测试", schema)
        assert isinstance(response, dict)
        assert "status" in response


class TestGetLLMClient:
    """测试获取LLM客户端"""
    
    def test_get_mock_client(self):
        """测试获取Mock客户端"""
        client = get_llm_client("mock")
        assert isinstance(client, MockLLMClient)
    
    def test_get_openrouter_client(self):
        """测试获取OpenRouter客户端"""
        client = get_llm_client("openrouter", api_key="test_key")
        assert isinstance(client, OpenRouterClient)
        assert client.api_key == "test_key"
    
    def test_get_client_with_model(self):
        """测试指定模型获取客户端"""
        client = get_llm_client("openrouter", api_key="test_key", model="custom-model")
        assert client.model == "custom-model"
    
    def test_get_client_invalid_type(self):
        """测试获取无效类型客户端"""
        with pytest.raises(ValueError):
            get_llm_client("invalid_type")
    
    def test_get_openrouter_client_from_env(self):
        """测试从环境变量获取OpenRouter客户端"""
        client = get_llm_client("openrouter")
        assert isinstance(client, OpenRouterClient)


class TestDefaultLLMClient:
    """测试默认LLM客户端"""
    
    def test_get_default_client(self):
        """测试获取默认客户端"""
        client = get_default_llm_client()
        assert client is not None
    
    def test_default_client_singleton(self):
        """测试默认客户端是单例"""
        client1 = get_default_llm_client()
        client2 = get_default_llm_client()
        assert client1 is client2


class TestOpenRouterClientMethods:
    """测试OpenRouter客户端方法"""
    
    def test_openrouter_client_lazy_init(self):
        """测试OpenRouter客户端延迟初始化"""
        client = OpenRouterClient(api_key="test_key")
        assert client._client is None
    
    def test_openrouter_default_model(self):
        """测试OpenRouter默认模型"""
        client = OpenRouterClient(api_key="test_key")
        assert client.model == "microsoft/Phi-3-mini-128k-instruct"
    
    def test_openrouter_custom_model(self):
        """测试OpenRouter自定义模型"""
        client = OpenRouterClient(api_key="test_key", model="custom-model")
        assert client.model == "custom-model"
    
    def test_openrouter_api_key_from_env(self):
        """测试从环境变量获取API密钥"""
        # 临时设置环境变量
        original_key = os.environ.get("OPENROUTER_API_KEY")
        os.environ["OPENROUTER_API_KEY"] = "env_test_key"
        
        client = OpenRouterClient()
        assert client.api_key == "env_test_key"
        
        # 恢复原始环境变量
        if original_key:
            os.environ["OPENROUTER_API_KEY"] = original_key
        else:
            del os.environ["OPENROUTER_API_KEY"]


@pytest.mark.skipif(not env_config.get("openrouter_api_key"), reason="需要OPENROUTER_API_KEY")
class TestOpenRouterClientIntegration:
    """测试OpenRouter客户端集成"""
    
    def test_generate_response_real(self):
        """测试真实API调用"""
        client = get_llm_client("openrouter")
        try:
            response = client.generate_response("Say 'Hello, World!' in one sentence.")
            assert isinstance(response, str)
            assert len(response) > 0
        except Exception as e:
            # 如果遇到速率限制或其他API错误，跳过测试
            if "429" in str(e) or "rate" in str(e).lower():
                pytest.skip(f"API rate limited: {str(e)}")
            else:
                raise
    
    def test_generate_response_with_params(self):
        """测试带参数的API调用"""
        client = get_llm_client("openrouter")
        try:
            response = client.generate_response(
                "Count from 1 to 3.",
                temperature=0.5,
                max_tokens=100
            )
            assert isinstance(response, str)
            assert response is not None
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                pytest.skip(f"API rate limited: {str(e)}")
            else:
                raise
    
    def test_generate_structured_response_real(self):
        """测试真实结构化API调用"""
        client = get_llm_client("openrouter")
        try:
            schema = {
                "name": "string",
                "age": "number"
            }
            response = client.generate_structured_response(
                "Generate a person with name 'John' and age 30",
                schema,
                temperature=0.3
            )
            assert isinstance(response, dict)
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                pytest.skip(f"API rate limited: {str(e)}")
            else:
                raise
    
    def test_generate_response_all_params(self):
        """测试使用所有参数的API调用"""
        client = get_llm_client("openrouter")
        try:
            response = client.generate_response(
                "Say hello",
                temperature=0.8,
                max_tokens=50,
                top_p=0.9,
                frequency_penalty=0.1,
                presence_penalty=0.1
            )
            assert isinstance(response, str)
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                pytest.skip(f"API rate limited: {str(e)}")
            else:
                raise
    
    def test_structured_response_json_decode_error(self):
        """测试结构化响应JSON解析错误处理"""
        client = get_llm_client("openrouter")
        try:
            schema = {"test": "string"}
            # 使用一个可能返回非JSON格式的提示
            response = client.generate_structured_response(
                "Just say hello without any JSON format",
                schema,
                temperature=0.1
            )
            # 应该返回字典，即使解析失败也会有raw_response
            assert isinstance(response, dict)
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                pytest.skip(f"API rate limited: {str(e)}")
            else:
                raise


class TestLLMClientEdgeCases:
    """测试LLM客户端边界情况"""
    
    def test_mock_client_empty_prompt(self):
        """测试Mock客户端空提示"""
        client = MockLLMClient()
        response = client.generate_response("")
        assert isinstance(response, str)
    
    def test_mock_client_with_kwargs(self):
        """测试Mock客户端带参数"""
        client = MockLLMClient()
        response = client.generate_response("test", temperature=0.5, max_tokens=100)
        assert isinstance(response, str)
    
    def test_get_client_case_insensitive(self):
        """测试获取客户端类型不区分大小写"""
        client1 = get_llm_client("OPENROUTER", api_key="test")
        client2 = get_llm_client("Mock")
        assert isinstance(client1, OpenRouterClient)
        assert isinstance(client2, MockLLMClient)
    
    def test_default_client_with_api_key(self):
        """测试有API密钥时的默认客户端"""
        # 重置默认客户端
        import src.utils.llm_utils as llm_utils
        from src.utils.llm_utils import OpenAICompatibleClient
        llm_utils._default_client = None
        
        # 如果有API密钥，应该返回相应的客户端（优先OpenAI Compatible）
        client = get_default_llm_client()
        assert client is not None
        assert isinstance(client, (MockLLMClient, OpenRouterClient, OpenAICompatibleClient))
        
        # 重置默认客户端
        llm_utils._default_client = None
    
    def test_openrouter_get_client_method(self):
        """测试OpenRouter客户端的_get_client方法"""
        client = OpenRouterClient(api_key="test_key")
        assert client._client is None
        
        # 调用_get_client应该初始化客户端
        openai_client = client._get_client()
        assert openai_client is not None
        assert client._client is not None
        
        # 再次调用应该返回同一个客户端
        same_client = client._get_client()
        assert same_client is openai_client
    
    def test_mock_client_structured_response_with_schema(self):
        """测试Mock客户端结构化响应带schema"""
        client = MockLLMClient()
        schema = {
            "name": "string",
            "age": "number",
            "email": "string"
        }
        response = client.generate_structured_response("Generate user data", schema)
        assert isinstance(response, dict)
        assert "status" in response
        assert response["status"] == "success"
