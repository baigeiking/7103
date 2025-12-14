"""
OpenAI Compatible客户端测试
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from src.utils.llm_utils import OpenAICompatibleClient, get_llm_client


class TestOpenAICompatibleClient:
    """OpenAI Compatible客户端测试"""

    def test_init_with_env_vars(self):
        """测试使用环境变量初始化"""
        # 测试从环境变量读取配置
        with patch.dict('os.environ', {
            'OPENAI_COMPATIBLE_API_KEY': 'test-key',
            'OPENAI_COMPATIBLE_BASE_URL': 'http://localhost:8000/v1',
        }, clear=True):
            client = OpenAICompatibleClient()
            assert client.api_key == 'test-key'
            assert client.base_url == 'http://localhost:8000/v1'
            # model会使用默认值，这是正常的

    def test_init_with_parameters(self):
        """测试使用参数初始化"""
        client = OpenAICompatibleClient(
            api_key='custom-key',
            base_url='http://custom:9000/v1',
            model='custom-model'
        )
        assert client.api_key == 'custom-key'
        assert client.base_url == 'http://custom:9000/v1'
        assert client.model == 'custom-model'

    def test_init_without_api_key(self):
        """测试没有API密钥时抛出异常"""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="需要提供API密钥"):
                OpenAICompatibleClient()

    def test_init_with_openrouter_mode(self):
        """测试在OpenRouter模式下选择API Key"""
        with patch.dict('os.environ', {
            'LLM_API_KEY_MODE': 'openrouter',
            'OPENROUTER_API_KEY': 'router-key',
            # base_url不提供，让代码根据模式选择
        }, clear=True):
            client = OpenAICompatibleClient()
            assert client.api_key == 'router-key'
            assert client.base_url == "https://openrouter.ai/api/v1"

    @patch('openai.OpenAI')
    def test_generate_response(self, mock_openai):
        """测试生成回复"""
        # 模拟OpenAI客户端
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="测试回复"))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        # 创建客户端并测试
        client = OpenAICompatibleClient(
            api_key='test-key',
            base_url='http://localhost:8000/v1',
            model='test-model'
        )
        
        response = client.generate_response("测试问题")
        
        assert response == "测试回复"
        mock_client.chat.completions.create.assert_called_once()

    @patch('openai.OpenAI')
    def test_generate_response_with_custom_params(self, mock_openai):
        """测试使用自定义参数生成回复"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="自定义回复"))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = OpenAICompatibleClient(
            api_key='test-key',
            base_url='http://localhost:8000/v1'
        )
        
        response = client.generate_response(
            "测试问题",
            temperature=0.5,
            max_tokens=500
        )
        
        assert response == "自定义回复"
        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs['temperature'] == 0.5
        assert call_args.kwargs['max_tokens'] == 500

    @patch('openai.OpenAI')
    def test_generate_structured_response(self, mock_openai):
        """测试生成结构化回复"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content='{"key": "value"}'))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = OpenAICompatibleClient(
            api_key='test-key',
            base_url='http://localhost:8000/v1'
        )
        
        schema = {"key": "value"}
        response = client.generate_structured_response("测试问题", schema)
        
        assert response == {"key": "value"}

    @patch('openai.OpenAI')
    def test_generate_structured_response_fallback(self, mock_openai):
        """测试结构化回复解析失败时的回退"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content='无效的JSON'))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = OpenAICompatibleClient(
            api_key='test-key',
            base_url='http://localhost:8000/v1'
        )
        
        schema = {"key": "value"}
        response = client.generate_structured_response("测试问题", schema)
        
        assert "raw_response" in response
        assert response["raw_response"] == "无效的JSON"

    @patch('openai.OpenAI')
    def test_api_error_handling(self, mock_openai):
        """测试API错误处理"""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API错误")
        mock_openai.return_value = mock_client

        client = OpenAICompatibleClient(
            api_key='test-key',
            base_url='http://localhost:8000/v1'
        )
        
        with pytest.raises(Exception, match="OpenAI Compatible API调用失败"):
            client.generate_response("测试问题")


class TestGetLLMClientWithOpenAICompatible:
    """测试get_llm_client函数对OpenAI Compatible的支持"""

    @patch('src.config.load_env_config')
    def test_get_openai_compatible_client(self, mock_load_env):
        """测试获取OpenAI Compatible客户端"""
        mock_load_env.return_value = {
            'openai_compatible_api_key': 'test-key',
            'openai_compatible_base_url': 'http://localhost:8000/v1',
            'openai_compatible_model': 'test-model'
        }

        client = get_llm_client(
            client_type="openai_compatible",
            api_key='test-key'
        )
        
        assert isinstance(client, OpenAICompatibleClient)
        assert client.api_key == 'test-key'

    @patch('src.config.load_env_config')
    def test_get_openai_client_alias(self, mock_load_env):
        """测试使用'openai'别名获取客户端"""
        mock_load_env.return_value = {
            'openai_compatible_api_key': 'test-key',
            'openai_api_key': 'fallback-key'
        }

        client = get_llm_client(
            client_type="openai",
            api_key='test-key'
        )
        
        assert isinstance(client, OpenAICompatibleClient)

    @patch('src.config.load_env_config')
    def test_get_client_with_custom_base_url(self, mock_load_env):
        """测试使用自定义base_url获取客户端"""
        mock_load_env.return_value = {}

        client = get_llm_client(
            client_type="openai_compatible",
            api_key='test-key',
            base_url='http://custom:9000/v1',
            model='custom-model'
        )
        
        assert isinstance(client, OpenAICompatibleClient)
        assert client.base_url == 'http://custom:9000/v1'
        assert client.model == 'custom-model'

    @patch('src.config.load_env_config')
    def test_get_client_respects_api_key_mode(self, mock_load_env):
        """测试根据API Key模式选择密钥"""
        mock_load_env.return_value = {
            'llm_api_key_mode': 'openrouter',
            'openrouter_api_key': 'router-key',
            'openai_compatible_model': 'test-model'
        }

        client = get_llm_client(client_type="openai_compatible")
        assert isinstance(client, OpenAICompatibleClient)
        assert client.api_key == 'router-key'
        assert client.base_url == "https://openrouter.ai/api/v1"


class TestOpenAICompatibleIntegration:
    """OpenAI Compatible集成测试"""

    @patch('openai.OpenAI')
    def test_full_workflow(self, mock_openai):
        """测试完整工作流程"""
        # 模拟OpenAI客户端
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="集成测试回复"))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        # 创建客户端
        client = OpenAICompatibleClient(
            api_key='test-key',
            base_url='http://localhost:8000/v1',
            model='test-model'
        )

        # 测试基本回复
        response1 = client.generate_response("问题1")
        assert response1 == "集成测试回复"

        # 测试带参数的回复
        response2 = client.generate_response(
            "问题2",
            temperature=0.8,
            max_tokens=1500
        )
        assert response2 == "集成测试回复"

        # 验证调用次数
        assert mock_client.chat.completions.create.call_count == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
