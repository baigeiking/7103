"""
LLM工具类 - 优化版本
支持缓存、多模型配置、上下文压缩
"""

import os
import json
import re
from typing import Dict, Any, Optional
from .llm_cache import LLMCache

class LLMClient:
    """优化的LLM客户端封装 - 支持缓存和多模型"""
    
    def __init__(self, provider: str = "openai", api_key: str = None, model: str = None, 
                 base_url: str = None, use_cache: bool = True, fast_model: str = None):
        self.provider = provider
        self.api_key = api_key
        self.model = model
        self.fast_model = fast_model or model  # 快速模型（用于简单任务）
        self.base_url = base_url
        self.use_cache = use_cache
        
        # 初始化缓存
        if use_cache:
            self.cache = LLMCache()
        else:
            self.cache = None
        
        # 初始化客户端
        if provider == "openai_compatible":
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=api_key,
                    base_url=base_url
                )
            except ImportError:
                print("请安装openai库: pip install openai")
                self.client = None
                
        elif provider == "openai":
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=api_key)
            except ImportError:
                print("请安装openai库: pip install openai")
                self.client = None

        elif provider == "openrouter":
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=api_key,
                    base_url="https://openrouter.ai/api/v1"
                )
            except ImportError:
                print("请安装openai库: pip install openai")
                self.client = None
                
    def generate_response(self, prompt: str, use_fast_model: bool = False, 
                         temperature: float = 0.7, max_tokens: Optional[int] = None) -> str:
        """
        生成回复 - 支持缓存和模型选择
        
        Args:
            prompt: 提示词
            use_fast_model: 是否使用快速模型（用于简单任务）
            temperature: 温度参数
            max_tokens: 最大token数
            
        Returns:
            LLM响应
        """
        if not self.client:
            return "LLM客户端未初始化"
        
        # 选择模型
        model_to_use = self.fast_model if use_fast_model else self.model
        
        # 检查缓存
        if self.cache:
            cached_response = self.cache.get(prompt, model_to_use, temperature=temperature)
            if cached_response:
                print(f"✅ 使用缓存响应 (模型: {model_to_use})")
                return cached_response
            
        try:
            # 记录请求日志
            self._log_interaction(prompt, "input", model=model_to_use)
            
            if self.provider in ["openai", "openai_compatible", "openrouter"]:
                # 构建请求参数
                request_params = {
                    "model": model_to_use,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature
                }
                if max_tokens:
                    request_params["max_tokens"] = max_tokens
                
                response = self.client.chat.completions.create(**request_params)
                
                # 详细检查响应
                if not response.choices:
                    error_msg = f"❌ LLM返回空choices列表 (模型: {model_to_use})"
                    print(error_msg)
                    self._log_interaction(error_msg, "error", model=model_to_use)
                    raise ValueError(f"模型 {model_to_use} 返回空响应。可能是免费模型限额耗尽或模型不可用。请更换模型。")
                
                result = response.choices[0].message.content
                finish_reason = response.choices[0].finish_reason
                
                # 检查空响应
                if not result or not result.strip():
                    error_msg = f"❌ LLM返回空内容 (模型: {model_to_use}, finish_reason: {finish_reason})"
                    print(error_msg)
                    
                    # 记录详细信息
                    if hasattr(response, 'usage') and response.usage:
                        error_msg += f" | tokens: {response.usage.total_tokens if hasattr(response.usage, 'total_tokens') else 'unknown'}"
                    
                    self._log_interaction(error_msg, "error", model=model_to_use)
                    
                    # 抛出异常让上层处理
                    raise ValueError(f"模型返回空内容 (finish_reason: {finish_reason})。建议：1) 更换模型 2) 检查API配额 3) 简化提示词")
                
                # 保存到缓存
                if self.cache:
                    self.cache.set(prompt, model_to_use, result, temperature=temperature)
                
                # 记录响应日志
                self._log_interaction(result, "output", model=model_to_use)
                return result
            
            return "不支持的LLM提供商"
            
        except Exception as e:
            error_msg = f"LLM调用出错: {str(e)}"
            print(error_msg)
            self._log_interaction(error_msg, "error", model=model_to_use)
            return f"出错: {str(e)}"
    
    def generate_response_fast(self, prompt: str, temperature: float = 0.7) -> str:
        """使用快速模型生成响应（用于简单任务）"""
        return self.generate_response(prompt, use_fast_model=True, temperature=temperature)
    
    def minimize_context(self, text: str, max_length: int = 2000) -> str:
        """
        最小化上下文长度
        
        Args:
            text: 原始文本
            max_length: 最大字符数
            
        Returns:
            压缩后的文本
        """
        if len(text) <= max_length:
            return text
        
        # 智能截断：保留开头和结尾
        head_length = int(max_length * 0.6)
        tail_length = max_length - head_length - 20  # 留20字符给省略号说明
        
        head = text[:head_length]
        tail = text[-tail_length:]
        
        return f"{head}\n\n... [中间省略 {len(text) - max_length} 字符] ...\n\n{tail}"

    def _log_interaction(self, content: str, type: str, model: str = None) -> None:
        """记录LLM交互日志"""
        from datetime import datetime
        
        model_name = model or self.model
        
        # 1. 输出到控制台
        prefix = {
            "input": "📝 LLM Input",
            "output": "🤖 LLM Output",
            "error": "❌ LLM Error"
        }.get(type, "LLM Log")
        
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] {prefix} ({model_name}):")
        print("-" * 50)
        print(content[:500] + "..." if len(content) > 500 else content)
        print("-" * 50 + "\n")
        
        # 2. 输出到日志文件
        try:
            log_dir = "logs"
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)
                
            log_file = os.path.join(log_dir, "llm_interactions.jsonl")
            
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "type": type,
                "model": model_name,
                "provider": self.provider,
                "content": content
            }
            
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
        except Exception as e:
            print(f"写入日志失败: {str(e)}")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        if self.cache:
            return self.cache.get_stats()
        return {"cache_enabled": False}
    
    def clear_cache(self, older_than_hours: Optional[int] = None):
        """清除缓存"""
        if self.cache:
            self.cache.clear(older_than_hours)
        else:
            print("缓存未启用")

def get_llm_client(client_type: str = None) -> LLMClient:
    """获取指定类型的LLM客户端 - 支持缓存和快速模型"""
    from ..config import load_env_config
    config = load_env_config()
    
    # 如果未指定类型，使用默认配置的提供商
    if client_type is None:
        client_type = config.get("llm_provider", "openai_compatible")
    
    # 缓存配置
    use_cache = config.get("llm_cache_enabled", True)
        
    if client_type == "openrouter":
        return LLMClient(
            provider="openrouter",
            api_key=config.get("openrouter_api_key"),
            model=config.get("openrouter_model"),
            fast_model=config.get("openrouter_fast_model"),
            use_cache=use_cache
        )
    elif client_type == "openai_compatible":
        return LLMClient(
            provider="openai_compatible",
            api_key=config.get("openai_compatible_api_key"),
            model=config.get("openai_compatible_model"),
            fast_model=config.get("openai_compatible_fast_model"),
            base_url=config.get("openai_compatible_base_url"),
            use_cache=use_cache
        )
    elif client_type == "openai":
        return LLMClient(
            provider="openai",
            api_key=config.get("openai_api_key"),
            model=config.get("llm_model"),
            fast_model=config.get("fast_llm_model"),
            use_cache=use_cache
        )
    else:
        # 默认回退到openai_compatible
        return LLMClient(
            provider="openai_compatible",
            api_key=config.get("openai_compatible_api_key"),
            model=config.get("openai_compatible_model"),
            fast_model=config.get("openai_compatible_fast_model"),
            base_url=config.get("openai_compatible_base_url"),
            use_cache=use_cache
        )

def get_default_llm_client() -> LLMClient:
    """获取默认配置的LLM客户端"""
    return get_llm_client()

def parse_json_from_llm_response(response: str) -> Dict[str, Any]:
    """
    从LLM响应中解析JSON
    支持解析被```json ... ```包裹的内容，以及处理常见的格式问题
    """
    if not response:
        return {}
        
    # 1. 尝试直接解析
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass
        
    # 2. 尝试提取代码块
    try:
        # 匹配 ```json ... ``` 或 ``` ... ```
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if match:
            json_str = match.group(1)
            return json.loads(json_str)
    except json.JSONDecodeError:
        pass
        
    # 3. 尝试提取第一个JSON对象
    try:
        # 寻找第一个 { 和最后一个 }
        start_idx = response.find('{')
        end_idx = response.rfind('}')
        
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = response[start_idx:end_idx+1]
            return json.loads(json_str)
    except json.JSONDecodeError:
        pass
    
    # 4. 尝试修复常见的JSON错误 (如控制字符未转义)
    try:
        if start_idx != -1 and end_idx != -1:
            json_str = response[start_idx:end_idx+1]
            # 修复未转义的换行符
            json_str = json_str.replace('\\n', '\\\\n')
            return json.loads(json_str)
    except:
        pass
        
    print(f"无法从响应中解析JSON: {response[:100]}...")
    return {}
