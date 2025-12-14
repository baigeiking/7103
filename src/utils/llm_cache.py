"""
LLM响应缓存系统
通过缓存重复请求来提高性能
"""

import json
import hashlib
import time
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime, timedelta


class LLMCache:
    """LLM响应缓存管理器"""
    
    def __init__(self, cache_dir: str = "cache/llm", ttl_hours: int = 24):
        """
        初始化缓存
        
        Args:
            cache_dir: 缓存目录路径
            ttl_hours: 缓存过期时间（小时），默认24小时
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl = timedelta(hours=ttl_hours)
        self.cache_file = self.cache_dir / "cache_index.json"
        self.cache_index = self._load_cache_index()
        
        # 统计信息
        self.hits = 0
        self.misses = 0
        
    def _load_cache_index(self) -> Dict[str, Any]:
        """加载缓存索引"""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"加载缓存索引失败: {e}")
                return {}
        return {}
    
    def _save_cache_index(self):
        """保存缓存索引"""
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache_index, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存缓存索引失败: {e}")
    
    def _generate_key(self, prompt: str, model: str, **kwargs) -> str:
        """
        生成缓存键
        基于prompt、model和其他参数生成唯一hash
        """
        # 构建缓存键的字符串
        key_data = {
            "prompt": prompt,
            "model": model,
            "temperature": kwargs.get("temperature", 0.7),
            # 可以添加其他影响输出的参数
        }
        key_str = json.dumps(key_data, sort_keys=True, ensure_ascii=False)
        
        # 生成SHA256 hash
        return hashlib.sha256(key_str.encode('utf-8')).hexdigest()
    
    def get(self, prompt: str, model: str, **kwargs) -> Optional[str]:
        """
        从缓存获取响应
        
        Args:
            prompt: LLM提示词
            model: 模型名称
            **kwargs: 其他参数
            
        Returns:
            缓存的响应，如果不存在或过期则返回None
        """
        cache_key = self._generate_key(prompt, model, **kwargs)
        
        if cache_key in self.cache_index:
            cache_info = self.cache_index[cache_key]
            cached_at = datetime.fromisoformat(cache_info["cached_at"])
            
            # 检查是否过期
            if datetime.now() - cached_at < self.ttl:
                # 读取缓存的响应
                cache_response_file = self.cache_dir / f"{cache_key}.json"
                if cache_response_file.exists():
                    try:
                        with open(cache_response_file, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            self.hits += 1
                            return data["response"]
                    except Exception as e:
                        print(f"读取缓存失败: {e}")
            else:
                # 缓存已过期，删除
                self._delete_cache_entry(cache_key)
        
        self.misses += 1
        return None
    
    def set(self, prompt: str, model: str, response: str, **kwargs):
        """
        保存响应到缓存
        
        Args:
            prompt: LLM提示词
            model: 模型名称
            response: LLM响应
            **kwargs: 其他参数
        """
        cache_key = self._generate_key(prompt, model, **kwargs)
        
        # 保存响应内容
        cache_response_file = self.cache_dir / f"{cache_key}.json"
        try:
            with open(cache_response_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "prompt": prompt[:200] + "..." if len(prompt) > 200 else prompt,  # 只保存前200字符
                    "model": model,
                    "response": response,
                    "cached_at": datetime.now().isoformat()
                }, f, ensure_ascii=False, indent=2)
            
            # 更新索引
            self.cache_index[cache_key] = {
                "cached_at": datetime.now().isoformat(),
                "model": model,
                "prompt_preview": prompt[:100]
            }
            self._save_cache_index()
            
        except Exception as e:
            print(f"保存缓存失败: {e}")
    
    def _delete_cache_entry(self, cache_key: str):
        """删除缓存条目"""
        cache_response_file = self.cache_dir / f"{cache_key}.json"
        if cache_response_file.exists():
            cache_response_file.unlink()
        
        if cache_key in self.cache_index:
            del self.cache_index[cache_key]
            self._save_cache_index()
    
    def clear(self, older_than_hours: Optional[int] = None):
        """
        清除缓存
        
        Args:
            older_than_hours: 只清除超过指定小时数的缓存，None表示清除全部
        """
        if older_than_hours is None:
            # 清除所有缓存
            for cache_file in self.cache_dir.glob("*.json"):
                if cache_file.name != "cache_index.json":
                    cache_file.unlink()
            self.cache_index = {}
            self._save_cache_index()
            print("已清除所有缓存")
        else:
            # 只清除旧缓存
            cutoff_time = datetime.now() - timedelta(hours=older_than_hours)
            keys_to_delete = []
            
            for cache_key, cache_info in self.cache_index.items():
                cached_at = datetime.fromisoformat(cache_info["cached_at"])
                if cached_at < cutoff_time:
                    keys_to_delete.append(cache_key)
            
            for cache_key in keys_to_delete:
                self._delete_cache_entry(cache_key)
            
            print(f"已清除 {len(keys_to_delete)} 个过期缓存")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        total_requests = self.hits + self.misses
        hit_rate = (self.hits / total_requests * 100) if total_requests > 0 else 0
        
        return {
            "total_cached": len(self.cache_index),
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "cache_dir": str(self.cache_dir),
            "ttl_hours": self.ttl.total_seconds() / 3600
        }
    
    def print_stats(self):
        """打印缓存统计信息"""
        stats = self.get_stats()
        print("\n" + "="*50)
        print("LLM缓存统计")
        print("="*50)
        print(f"缓存条目数: {stats['total_cached']}")
        print(f"缓存命中: {stats['cache_hits']}")
        print(f"缓存未命中: {stats['cache_misses']}")
        print(f"命中率: {stats['hit_rate']}")
        print(f"TTL: {stats['ttl_hours']} 小时")
        print("="*50 + "\n")

