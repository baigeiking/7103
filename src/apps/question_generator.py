"""
智能出题系统
"""

import json
import random
import re
from typing import Dict, List, Any, Optional
from pathlib import Path

from ..rag import LLMRAGAgent, TraditionalRAG
from ..utils import get_default_llm_client
from ..utils.llm_utils import parse_json_from_llm_response

class QuestionGenerator:
    """智能出题系统"""

    def __init__(self, data_path: str, rag_type: str = "llm_agent", llm_client=None):
        self.data_path = Path(data_path)
        self.llm_client = llm_client or get_default_llm_client()
        self.rag_type = rag_type
        self.rag_system = None
        self.generated_questions = []

    def initialize(self) -> None:
        """初始化出题系统"""
        if self.rag_type.lower() == "llm_agent":
            self.rag_system = LLMRAGAgent(str(self.data_path), self.llm_client)
        elif self.rag_type.lower() == "traditional":
            self.rag_system = TraditionalRAG(str(self.data_path), self.llm_client)
        else:
            raise ValueError(f"不支持的RAG类型: {self.rag_type}")

        self.rag_system.initialize(str(self.data_path))
        print(f"智能出题系统初始化完成，使用 {self.rag_type} RAG方案")

    def generate_question(
        self,
        knowledge_point: str = None,
        difficulty: str = "中等",
        question_type: str = "选择",
        topic: str = None,
        progress_callback=None,
        custom_requirements: str = None,
        **kwargs
    ) -> Dict[str, Any]:
        """生成单道题目"""
        if not self.rag_system:
            raise RuntimeError("系统未初始化，请先调用initialize()")

        try:
            # 确定生成策略
            if knowledge_point:
                result = self._generate_by_knowledge_point(knowledge_point, difficulty, question_type, progress_callback, custom_requirements)
            elif topic:
                result = self._generate_by_topic(topic, difficulty, question_type, progress_callback, custom_requirements)
            else:
                result = self._generate_random_question(difficulty, question_type, progress_callback, custom_requirements, **kwargs)

        except Exception as e:
            if progress_callback:
                progress_callback(f"❌ 生成失败: {str(e)}", 0.0)
            
            # 记录生成失败的日志
            self._log_generation_error({
                "error": str(e),
                "knowledge_point": knowledge_point,
                "topic": topic,
                "difficulty": difficulty,
                "question_type": question_type,
                "custom_requirements": custom_requirements
            })
            
            result = self._recover_from_generation_error(
                knowledge_point=knowledge_point,
                topic=topic,
                original_error=e,
                difficulty=difficulty,
                question_type=question_type,
                custom_requirements=custom_requirements,
                progress_callback=progress_callback,
                **kwargs
            )

        self._record_question_result(result)
        return result

    def _generate_by_knowledge_point(self, knowledge_point: str, difficulty: str, question_type: str, progress_callback=None, custom_requirements: str = None) -> Dict[str, Any]:
        """根据知识点生成题目"""
        print(f"   📝 正在生成题目...")
        print(f"      知识点: {knowledge_point}")
        print(f"      难度: {difficulty}")
        print(f"      题型: {question_type}")
        if custom_requirements:
            print(f"      具体要求: {custom_requirements}")

        # 使用增强的知识库检索策略
        if progress_callback:
            progress_callback("🔍 步骤1/5: 从知识库检索相关学习资料...", 0.2)
        print(f"   🔍 步骤1/5: 从知识库检索相关学习资料...")
        retrieved_docs = self._enhanced_knowledge_retrieval(knowledge_point, difficulty, question_type)

        if not retrieved_docs:
            if progress_callback:
                progress_callback("⚠️ 未找到相关资料，将直接生成题目", 0.5)
            print(f"      ⚠️  未找到相关资料，将直接生成题目")
            # 如果没有检索到内容，直接基于知识点生成
            return self._generate_question_directly(knowledge_point, difficulty, question_type, progress_callback, custom_requirements)

        if progress_callback:
            progress_callback(f"✅ 找到 {len(retrieved_docs)} 份相关资料", 0.3)
        print(f"      ✅ 找到 {len(retrieved_docs)} 份相关资料")

        # 构建增强的上下文
        if progress_callback:
            progress_callback("📚 步骤2/5: 分析学习资料...", 0.4)
        print(f"   📚 步骤2/5: 分析学习资料...")
        context = self._build_enhanced_context_from_docs(retrieved_docs, knowledge_point, difficulty)

        # 分析exam题目模式（如果知识库中有exam数据）
        if progress_callback:
            progress_callback("📋 步骤3/5: 分析参考题目格式...", 0.6)
        print(f"   📋 步骤3/5: 分析参考题目格式...")
        exam_patterns = self._get_exam_question_patterns(knowledge_point)

        # 构建用户要求的增强提示
        if progress_callback:
            progress_callback("📝 步骤4/5: 整合用户要求...", 0.8)
        print(f"   📝 步骤4/5: 整合用户要求...")
        requirements_prompt = self._build_requirements_prompt(custom_requirements, difficulty, question_type)

        # 构建exam参考提示
        exam_reference_prompt = self._build_exam_reference_prompt(exam_patterns, question_type, difficulty)

        # 生成题目
        if progress_callback:
            progress_callback("🤖 步骤5/5: 调用LLM生成题目...", 0.95)
        print(f"   🤖 步骤5/5: 调用LLM生成题目...")
        
        # 生成随机种子以增加多样性
        import random
        import time
        diversity_seed = random.randint(1000, 9999)
        timestamp = int(time.time() * 1000) % 10000
        
        # 随机选择题目考查角度
        focus_angles = [
            "侧重概念定义和理解",
            "侧重实际应用场景",
            "侧重计算和推理过程",
            "侧重概念之间的比较",
            "侧重实例分析"
        ]
        focus_angle = random.choice(focus_angles)
        
        prompt = f"""基于以下知识库学习资料，为知识点"{knowledge_point}"生成一道{difficulty}难度的{question_type}题：

知识库学习资料：
{context}

{exam_reference_prompt}

用户的具体要求：
{requirements_prompt}

生成要求：
1. 题目（要求：符合{difficulty}难度，考查核心概念，基于实际资料内容，满足用户的具体要求，参考exam题目格式风格）
2. 答案（详细解答过程，引用资料中的关键信息）
3. 解析（解题思路和知识点说明，结合资料背景，考虑用户要求的重点）
4. 选项（如果是选择题，选项应基于资料内容设计，具有合理的迷惑性）
5. **题目角度**：{focus_angle}
6. **唯一性要求**：确保这道题目有独特性，与常见题目有所区别（题目ID: {diversity_seed}-{timestamp}）

请以JSON格式返回（确保所有文本在一行内，不要包含换行符）：
{{
    "question": "题目内容（单行，不包含换行符）",
    "options": ["A. 选项1", "B. 选项2", "C. 选项3", "D. 选项4"],
    "answer": "正确答案（单行）",
    "explanation": "详细解析（可以用句号分隔，但不要换行）",
    "difficulty": "{difficulty}",
    "knowledge_points": "{knowledge_point}",
    "question_type": "{question_type}",
    "custom_requirements_applied": "{bool(custom_requirements)}",
    "exam_style_applied": "{bool(exam_patterns.get('found_examples', 0) > 0)}"
}}

**JSON格式要求**：
1. 所有字符串值必须在一行内，不要包含换行符
2. 如果题目很长，使用分号(;)或句号(。)分隔，但保持在一行
3. 确保返回的是有效的JSON格式
4. 不要在JSON外添加任何解释文字

注意：请确保题目内容基于提供的知识库资料，避免编造不存在的信息。同时，必须认真考虑和满足用户的具体要求，并尽可能参考提供的exam题目格式风格。
**重要**：每道题目都应该有自己的独特性和创新性，避免生成雷同的题目。"""

        try:
            # 使用较高的temperature增加多样性，但限制max_tokens避免响应过长
            response = self.llm_client.generate_response(prompt, temperature=0.9, max_tokens=1500)
            
            # 检查响应是否有效
            if not response or response.startswith("LLM返回空响应") or response.startswith("出错:"):
                error_msg = f"LLM未返回有效响应: {response}"
                print(f"      ❌ {error_msg}")
                if progress_callback:
                    progress_callback(f"❌ {error_msg}", 0.95)
                # 尝试降低temperature重试一次
                print(f"      🔄 尝试降低temperature重新生成...")
                response = self.llm_client.generate_response(prompt, temperature=0.5, max_tokens=1500)
                if not response or response.startswith("LLM返回空响应") or response.startswith("出错:"):
                    raise ValueError(f"LLM多次尝试后仍未返回有效响应")
            
            question_data = self._parse_llm_json_response(response)

            # 添加额外信息
            question_data.update({
                "success": True,
                "generation_method": "knowledge_point_enhanced",
                "retrieved_docs_count": len(retrieved_docs),
                "knowledge_sources": [doc.get("metadata", {}).get("title", "") for doc in retrieved_docs[:3]]
            })

            if progress_callback:
                progress_callback("✅ 题目生成完成！", 1.0)
            return question_data

        except Exception as e:
            error_str = str(e)
            print(f"      ❌ 生成失败: {error_str}")
            
            # 检查是否是空响应错误
            if "返回空" in error_str or "finish_reason" in error_str:
                print(f"      ⚠️  检测到模型返回空响应，这通常是因为：")
                print(f"         1. 免费模型配额已用完")
                print(f"         2. 模型不稳定或已下线")
                print(f"         3. 请求被过滤")
                print(f"      💡 建议：在.env中更换为其他模型")
            
            if progress_callback:
                progress_callback(f"❌ 生成失败，尝试备用方案: {error_str[:100]}", 0.9)
            
            # 尝试使用更简单的prompt直接生成
            return self._generate_question_directly(knowledge_point, difficulty, question_type, progress_callback, custom_requirements)

    def _generate_by_topic(self, topic: str, difficulty: str, question_type: str, progress_callback=None, custom_requirements: str = None) -> Dict[str, Any]:
        """根据主题生成题目"""
        if progress_callback:
            progress_callback(f"🔍 基于主题 '{topic}' 检索相关资料...", 0.1)
        search_query = f"{topic} {difficulty} 重点内容"
        retrieved_docs = self.rag_system.retrieve(search_query, top_k=8)

        return self._generate_by_knowledge_point(topic, difficulty, question_type, progress_callback, custom_requirements)

    def _generate_random_question(self, difficulty: str, question_type: str, progress_callback=None, custom_requirements: str = None, **kwargs) -> Dict[str, Any]:
        """生成随机题目"""
        if progress_callback:
            progress_callback("🎲 随机选择知识点...", 0.1)

        # 从数据中随机选择一些内容
        all_tags = self._get_available_tags()
        if not all_tags:
            # 如果没有标签，使用通用主题
            knowledge_point = "人工智能基础概念"
        else:
            knowledge_point = random.choice(all_tags)

        if progress_callback:
            progress_callback(f"🎯 选择的知识点: {knowledge_point}", 0.2)

        return self._generate_by_knowledge_point(knowledge_point, difficulty, question_type, progress_callback, custom_requirements)

    # =========================
    # JSON辅助处理
    # =========================
    def _parse_llm_json_response(self, response: str) -> Dict[str, Any]:
        """解析LLM返回的JSON - 增强版"""
        try:
            # 首先尝试标准解析
            return parse_json_from_llm_response(response)
        except Exception as e:
            # 如果失败，尝试多种修复策略
            try:
                fixed_response = self._fix_json_response(response)
                return parse_json_from_llm_response(fixed_response)
            except Exception as e2:
                snippet = response[:200].replace("\n", " ")
                raise ValueError(f"解析LLM返回的JSON失败: {str(e)}. 响应片段: {snippet}")
    
    def _fix_json_response(self, response: str) -> str:
        """修复常见的JSON格式问题"""
        import re
        
        # 1. 移除markdown代码块标记
        response = re.sub(r'^```json\s*\n?', '', response, flags=re.IGNORECASE)
        response = re.sub(r'^```\s*\n?', '', response)
        response = re.sub(r'\n?```\s*$', '', response)
        
        # 2. 查找JSON对象的开始和结束
        start_idx = response.find('{')
        end_idx = response.rfind('}')
        
        if start_idx == -1 or end_idx == -1:
            return response
            
        json_str = response[start_idx:end_idx+1]
        
        # 3. 修复字符串值中的换行符（在双引号内的换行符）
        # 使用正则表达式找到所有字符串值并修复
        def fix_string_value(match):
            value = match.group(1)
            # 转义换行符
            value = value.replace('\n', '\\n')
            value = value.replace('\r', '\\r')
            value = value.replace('\t', '\\t')
            return f'"{value}"'
        
        # 匹配 "key": "value" 格式
        json_str = re.sub(r'"([^"]*(?:"[^"]*"[^"]*)*)"', fix_string_value, json_str)
        
        return json_str

    def _strip_code_fences(self, text: str) -> str:
        """去除```json ... ``` 格式的代码块"""
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
            text = re.sub(r"```$", "", text).strip()
        return text

    def _sanitize_invalid_json_escapes(self, text: str) -> str:
        """修复JSON字符串中无效的反斜杠和控制字符"""
        text = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
        return re.sub(r'(?<!\\)\r', '\\\\r', text)

    def _extract_json_object(self, text: str) -> str:
        """从文本中提取第一个JSON对象"""
        match = re.search(r'\{.*\}', text, re.DOTALL)
        return match.group(0) if match else text

    def _escape_unescaped_newlines(self, text: str) -> str:
        """转义JSON字符串中未正确处理的换行符"""
        result = []
        in_string = False
        escape = False

        for char in text:
            if char == '"' and not escape:
                in_string = not in_string

            if char == '\n' and in_string:
                result.append('\\n')
            elif char == '\r' and in_string:
                result.append('\\r')
            else:
                result.append(char)

            if char == '\\' and not escape:
                escape = True
            else:
                escape = False

        return ''.join(result)

    def _record_question_result(self, result: Dict[str, Any]) -> None:
        """记录生成结果（成功或失败）"""
        if not isinstance(result, dict):
            return
        if "success" not in result:
            result["success"] = False
        self.generated_questions.append(result)

    def _log_generation_error(self, error_details: Dict[str, Any]) -> None:
        """记录生成错误到日志文件"""
        try:
            from datetime import datetime
            import os
            
            # 创建日志目录
            log_dir = "logs"
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)
                
            log_file = os.path.join(log_dir, "generation_errors.jsonl")
            
            # 记录错误信息
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "rag_type": self.rag_type,
                **error_details
            }
            
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
                
        except Exception as e:
            print(f"⚠️ 写入错误日志失败: {str(e)}")

    def _recover_from_generation_error(
        self,
        knowledge_point: Optional[str],
        topic: Optional[str],
        original_error: Exception,
        difficulty: str,
        question_type: str,
        custom_requirements: Optional[str],
        progress_callback=None,
        **kwargs
    ) -> Dict[str, Any]:
        """当LLM输出格式错误时，提示LLM重新返回有效JSON"""
        error_message = str(original_error)
        if "解析LLM返回的JSON失败" not in error_message:
            return {
                "success": False,
                "error": error_message,
                "question": "",
                "answer": "",
                "explanation": ""
            }

        snippet_match = re.search(r"响应片段: (.*)", error_message)
        snippet = snippet_match.group(1) if snippet_match else ""
        if snippet:
            self._save_failed_json_snippet(snippet, error_message)

        fallback_prompt = f"""你上一次的输出无法被解析为有效的JSON，错误详情如下：
{error_message}

请重新返回严格符合以下格式的JSON，不要添加任何额外说明或markdown代码块：
{{
    "question": "...",
    "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
    "answer": "...",
    "explanation": "...",
    "difficulty": "{difficulty}",
    "knowledge_points": "{knowledge_point or topic or '未知'}",
    "question_type": "{question_type}",
    "custom_requirements_applied": "{bool(custom_requirements)}",
    "exam_style_applied": "False"
}}

如果你上一条消息包含了题目内容，请根据该内容重新生成一次并确保符合JSON格式。"""

        try:
            if progress_callback:
                progress_callback("🔁 解析失败，正在请求LLM重新输出JSON...", 0.99)
            response = self.llm_client.generate_response(fallback_prompt)
            question_data = self._parse_llm_json_response(response)
            question_data.update({
                "success": True,
                "generation_method": "retry_after_parse_error",
                "retrieved_docs_count": 0
            })
            return question_data
        except Exception as retry_error:
            combined_error = f"{error_message} | 重试仍失败: {retry_error}"
            if snippet:
                self._save_failed_json_snippet(snippet, combined_error)
            return {
                "success": False,
                "error": combined_error,
                "question": snippet,
                "answer": "",
                "explanation": ""
            }

    def _save_failed_json_snippet(self, snippet: str, error_message: str) -> None:
        """将解析失败的JSON片段记录到文件"""
        try:
            from datetime import datetime
            import json as _json
            from pathlib import Path

            exports_dir = Path("exports")
            exports_dir.mkdir(exist_ok=True)

            failed_dir = exports_dir / "failed_questions"
            failed_dir.mkdir(exist_ok=True)

            log_file = failed_dir / "failed_questions_log.jsonl"
            record = {
                "timestamp": datetime.now().isoformat(),
                "error": error_message,
                "raw_response": snippet
            }

            with open(log_file, "a", encoding="utf-8") as f:
                f.write(_json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as log_error:
            print(f"⚠️ 无法保存失败的JSON片段: {log_error}")

    def _build_requirements_prompt(self, custom_requirements: str, difficulty: str, question_type: str) -> str:
        """构建用户要求的提示文本"""
        if not custom_requirements or not custom_requirements.strip():
            return "无特殊要求，按常规标准生成题目。"

        # 根据题型和难度调整要求提示
        difficulty_hints = {
            "简单": "题目应该基础易懂，适合初学者",
            "中等": "题目应该有一定挑战性，需要理解核心概念",
            "困难": "题目应该有较高的复杂度，需要深入理解和综合运用"
        }

        type_hints = {
            "选择": "选项设计要合理，错误选项要有迷惑性但不过于刁钻",
            "填空": "填空要考查关键概念，答案要明确唯一",
            "简答": "问题要有一定开放性，但答案要有明确的评分标准",
            "分析": "要考查分析推理能力，需要详细的逻辑分析过程"
        }

        base_hint = difficulty_hints.get(difficulty, "") + "。" + type_hints.get(question_type, "")

        return f"用户具体要求：{custom_requirements}\n\n基于用户要求的生成指导：{base_hint}"

    def _generate_question_directly(self, knowledge_point: str, difficulty: str, question_type: str, progress_callback=None, custom_requirements: str = None) -> Dict[str, Any]:
        """直接生成题目（不依赖检索结果）"""
        if progress_callback:
            progress_callback(f"🔍 分析exam题目模式...", 0.5)

        # 即使是直接生成，也尝试分析exam模式来提供格式参考
        exam_patterns = self._get_exam_question_patterns(knowledge_point)

        if progress_callback:
            progress_callback(f"🤖 直接生成 {knowledge_point} 相关题目...", 0.8)

        # 构建用户要求的提示
        requirements_prompt = self._build_requirements_prompt(custom_requirements, difficulty, question_type)

        # 构建exam参考提示
        exam_reference_prompt = self._build_exam_reference_prompt(exam_patterns, question_type, difficulty)

        # 增加多样性控制
        import random
        import time
        diversity_seed = random.randint(1000, 9999)
        timestamp = int(time.time() * 1000) % 10000
        
        # 随机选择题目考查角度
        focus_angles = [
            "侧重基本概念和定义",
            "侧重实际应用和案例",
            "侧重原理和机制",
            "侧重对比和区分",
            "侧重步骤和流程"
        ]
        focus_angle = random.choice(focus_angles)
        
        prompt = f"""请为知识点"{knowledge_point}"生成一道{difficulty}难度的{question_type}题：

{exam_reference_prompt}

{requirements_prompt}

基本要求：
1. 题目内容准确、清晰
2. 符合{difficulty}难度水平
3. 答案详细准确
4. 解析说明到位
5. 认真考虑并满足用户的具体要求
6. 参考提供的exam题目格式和风格
7. **题目考查角度**：{focus_angle}
8. **唯一性**：确保题目有创新性，避免常见题型（题目编号: Q-{diversity_seed}-{timestamp}）

请以JSON格式返回（确保所有文本在一行内）：
{{
    "question": "题目内容（单行，不包含换行符）",
    "options": ["A. 选项1", "B. 选项2", "C. 选项3", "D. 选项4"],
    "answer": "正确答案（单行）",
    "explanation": "详细解析（可以用句号分隔，但不要换行）",
    "difficulty": "{difficulty}",
    "knowledge_points": "{knowledge_point}",
    "question_type": "{question_type}",
    "custom_requirements_applied": "{bool(custom_requirements)}",
    "exam_style_applied": "{bool(exam_patterns.get('found_examples', 0) > 0)}"
}}

**JSON格式要求**：
1. 所有字符串值必须在一行内，不要包含换行符
2. 确保返回的是有效的JSON格式
3. 不要在JSON外添加任何解释文字

**重要提示**：请生成具有独特性的题目，从不同角度考查知识点，避免题目雷同。"""

        try:
            if progress_callback:
                progress_callback("🔄 调用LLM生成题目...", 0.9)
            # 使用较高的temperature增加随机性，限制max_tokens
            response = self.llm_client.generate_response(prompt, temperature=0.9, max_tokens=1500)
            
            # 检查响应是否有效
            if not response or response.startswith("LLM返回空响应") or response.startswith("出错:"):
                error_msg = f"LLM未返回有效响应: {response}"
                print(f"      ❌ {error_msg}")
                if progress_callback:
                    progress_callback(f"❌ {error_msg}", 0.95)
                # 尝试降低temperature重试
                print(f"      🔄 尝试降低temperature重新生成...")
                response = self.llm_client.generate_response(prompt, temperature=0.5, max_tokens=1500)
                if not response or response.startswith("LLM返回空响应") or response.startswith("出错:"):
                    raise ValueError(f"LLM多次尝试后仍未返回有效响应")
            
            question_data = self._parse_llm_json_response(response)

            question_data.update({
                "success": True,
                "generation_method": "direct",
                "retrieved_docs_count": 0
            })

            if progress_callback:
                progress_callback("✅ 题目生成完成！", 1.0)
            return question_data

        except Exception as e:
            error_str = str(e)
            print(f"      ❌ 直接生成也失败: {error_str}")
            
            if "返回空" in error_str:
                print(f"      ⚠️  模型持续返回空响应")
                print(f"      💡 解决方法：")
                print(f"         1. 检查 .env 文件中的模型配置")
                print(f"         2. 尝试其他免费模型，如：")
                print(f"            - meta-llama/Meta-Llama-3-8B-Instruct:free")
                print(f"            - google/gemma-7b-it:free")
                print(f"         3. 或使用付费模型确保稳定性")
            
            if progress_callback:
                progress_callback(f"❌ 生成失败: {error_str[:100]}", 0.0)
            
            return {
                "success": False,
                "error": error_str,
                "question": f"生成{knowledge_point}相关{question_type}题失败 (模型问题)",
                "answer": "",
                "explanation": "建议：更换.env中的模型配置",
                "model_issue": True
            }

    def _get_exam_question_patterns(self, knowledge_point: str = None) -> Dict[str, Any]:
        """分析exam知识库中的题目格式和模式"""
        try:
            # 从知识库中搜索exam类别的文档
            exam_docs = []
            if hasattr(self.rag_system, 'search_knowledge_base'):
                try:
                    # 搜索exam相关的文档
                    exam_results = self.rag_system.search_knowledge_base(
                        knowledge_point or "题目",
                        category="exam",
                        limit=10
                    )

                    for result in exam_results:
                        doc = self.rag_system.get_document_by_id(result["id"])
                        if doc and doc.get("content"):
                            exam_docs.append(doc)
                except Exception as e:
                    print(f"搜索exam文档失败: {str(e)}")

            # 如果没有找到exam文档，使用通用检索并过滤exam类别
            if not exam_docs and hasattr(self.rag_system, 'retrieve'):
                try:
                    all_docs = self.rag_system.retrieve("exam 题目 选择题", top_k=15)
                    for doc in all_docs:
                        metadata = doc.get("metadata", {})
                        if metadata.get("category") == "exam" or "exam" in metadata.get("tags", []):
                            exam_docs.append({
                                "content": doc.get("content", ""),
                                "metadata": metadata,
                                "index": doc.get("index", "")
                            })
                except Exception as e:
                    print(f"通用检索exam文档失败: {str(e)}")

            # 分析exam题目的特征
            patterns = {
                "found_examples": len(exam_docs),
                "question_patterns": [],
                "answer_patterns": [],
                "difficulty_distribution": {},
                "topic_patterns": {},
                "example_questions": []
            }

            for doc in exam_docs[:5]:  # 最多分析5个例子
                content = doc.get("content", "")
                metadata = doc.get("metadata", {})

                if not content:
                    continue

                # 提取题目特征
                question_pattern = self._extract_question_features(content, metadata)
                if question_pattern:
                    patterns["question_patterns"].append(question_pattern)

                # 收集难度信息
                difficulty = metadata.get("difficulty_level", "中等")
                patterns["difficulty_distribution"][difficulty] = patterns["difficulty_distribution"].get(difficulty, 0) + 1

                # 收集主题信息
                topic = metadata.get("topic", knowledge_point or "通用")
                if topic in patterns["topic_patterns"]:
                    patterns["topic_patterns"][topic] += 1
                else:
                    patterns["topic_patterns"][topic] = 1

                # 收集示例
                if len(patterns["example_questions"]) < 3:
                    patterns["example_questions"].append({
                        "content": content[:500] + "..." if len(content) > 500 else content,
                        "metadata": metadata
                    })

            return patterns

        except Exception as e:
            print(f"分析exam题目模式时出错: {str(e)}")
            # 返回默认模式
            return {
                "found_examples": 0,
                "question_patterns": ["选择题模式", "填空题模式", "简答题模式"],
                "answer_patterns": ["标准答案格式", "分步骤解答"],
                "difficulty_distribution": {"简单": 1, "中等": 2, "困难": 1},
                "topic_patterns": {knowledge_point or "通用": 1},
                "example_questions": []
            }

    def _extract_question_features(self, content: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """提取单个题目的特征"""
        features = {
            "length_category": "short" if len(content) < 200 else "medium" if len(content) < 800 else "long",
            "has_options": False,
            "has_numbers": False,
            "question_type": metadata.get("question_type", "未知"),
            "structure_clues": []
        }

        # 检测是否包含选项（A、B、C、D等）
        import re
        option_patterns = [r'\bA[.\)]', r'\bB[.\)]', r'\bC[.\)]', r'\bD[.\)]']
        option_count = sum(1 for pattern in option_patterns if re.search(pattern, content, re.IGNORECASE))
        features["has_options"] = option_count >= 2

        # 检测数字
        if re.search(r'\d+', content):
            features["has_numbers"] = True

        # 检测结构线索
        if "what is" in content.lower() or "什么是" in content:
            features["structure_clues"].append("定义型题目")
        if "calculate" in content.lower() or "计算" in content:
            features["structure_clues"].append("计算型题目")
        if "compare" in content.lower() or "比较" in content or "区别" in content:
            features["structure_clues"].append("比较型题目")
        if "example" in content.lower() or "举例" in content:
            features["structure_clues"].append("举例型题目")

        return features

    def _build_exam_reference_prompt(self, exam_patterns: Dict[str, Any], question_type: str, difficulty: str) -> str:
        """构建基于exam题目模式的参考提示"""
        if exam_patterns.get("found_examples", 0) == 0:
            return "参考格式：按照标准教育题目格式生成，确保结构清晰、表述准确。"

        reference_parts = []
        reference_parts.append(f"📋 参考题目格式分析 (基于{exam_patterns['found_examples']}个exam题目示例):")

        # 添加结构特征提示
        if exam_patterns.get("question_patterns"):
            patterns = exam_patterns["question_patterns"]
            common_features = []

            # 统计常见特征
            has_options_count = sum(1 for p in patterns if p.get("has_options", False))
            has_numbers_count = sum(1 for p in patterns if p.get("has_numbers", False))

            if has_options_count > 0:
                common_features.append(f"包含多选项格式 ({has_options_count}/{len(patterns)})")
            if has_numbers_count > 0:
                common_features.append(f"包含数字计算 ({has_numbers_count}/{len(patterns)})")

            if common_features:
                reference_parts.append("结构特征：" + "，".join(common_features))

        # 添加难度分布信息
        difficulty_dist = exam_patterns.get("difficulty_distribution", {})
        if difficulty_dist:
            most_common_difficulty = max(difficulty_dist.items(), key=lambda x: x[1])[0]
            reference_parts.append(f"常见难度级别：{most_common_difficulty}（占比{difficulty_dist[most_common_difficulty]}/{sum(difficulty_dist.values())}）")

        # 添加示例题目
        example_questions = exam_patterns.get("example_questions", [])
        if example_questions:
            reference_parts.append("参考题目示例：")
            for i, example in enumerate(example_questions[:2], 1):
                content = example["content"]
                metadata = example.get("metadata", {})

                example_desc = f"示例{i}: {content[:200]}..."
                if metadata.get("question_type"):
                    example_desc += f" (类型: {metadata['question_type']})"

                reference_parts.append(example_desc)

        # 根据目标题型提供格式建议
        format_suggestions = []
        if question_type == "选择":
            format_suggestions.append("选择题应有明确的题干和4个选项(A、B、C、D)")
            format_suggestions.append("错误选项应具有合理的迷惑性")
        elif question_type == "填空":
            format_suggestions.append("填空题应考查关键概念和术语")
            format_suggestions.append("答案应明确唯一")
        elif question_type == "简答":
            format_suggestions.append("简答题应有明确的评分要点")
            format_suggestions.append("答案应结构化、条理清晰")

        if format_suggestions:
            reference_parts.append("格式要求：" + "；".join(format_suggestions))

        return "\n".join(reference_parts)

    def _enhanced_knowledge_retrieval(self, knowledge_point: str, difficulty: str, question_type: str) -> List[Dict[str, Any]]:
        """增强的知识库检索策略"""
        retrieved_docs = []

        # 策略1: 基于知识点的直接检索
        search_queries = [
            f"{knowledge_point} 基本概念 定义",
            f"{knowledge_point} 原理 方法",
            f"{knowledge_point} 应用 实例",
            f"{knowledge_point} 例题 练习"
        ]

        # 根据题目类型调整搜索策略
        if question_type == "选择":
            search_queries.append(f"{knowledge_point} 选择题 判断")
        elif question_type == "填空":
            search_queries.append(f"{knowledge_point} 关键词 术语")
        elif question_type == "简答":
            search_queries.append(f"{knowledge_point} 解释 说明")
        elif question_type == "分析":
            search_queries.append(f"{knowledge_point} 分析 比较")

        # 执行多轮检索
        for query in search_queries[:3]:  # 限制查询次数
            docs = self.rag_system.retrieve(query, top_k=3)
            for doc in docs:
                # 避免重复添加相同文档
                doc_id = doc.get("index", "")
                if doc_id and not any(d.get("index") == doc_id for d in retrieved_docs):
                    retrieved_docs.append(doc)

            if len(retrieved_docs) >= 5:  # 找到足够的文档就停止
                break

        # 策略2: 如果直接检索结果不足，尝试基于难度和类别的检索
        if len(retrieved_docs) < 3:
            # 根据难度调整搜索词
            difficulty_keywords = {
                "简单": ["基础", "入门", "概述"],
                "中等": ["原理", "方法", "应用"],
                "困难": ["深入", "高级", "复杂"]
            }

            if difficulty in difficulty_keywords:
                for keyword in difficulty_keywords[difficulty]:
                    query = f"{knowledge_point} {keyword}"
                    docs = self.rag_system.retrieve(query, top_k=2)
                    for doc in docs:
                        doc_id = doc.get("index", "")
                        if doc_id and not any(d.get("index") == doc_id for d in retrieved_docs):
                            retrieved_docs.append(doc)

                    if len(retrieved_docs) >= 5:
                        break

        # 策略3: 如果有StoreRAG的额外搜索功能，使用它
        if hasattr(self.rag_system, 'search_knowledge_base') and len(retrieved_docs) < 3:
            try:
                # 基于标签搜索
                additional_docs = self.rag_system.search_knowledge_base(
                    knowledge_point,
                    limit=5,
                    tags=[knowledge_point] if len(knowledge_point) < 10 else None
                )
                for doc_info in additional_docs:
                    doc = self.rag_system.get_document_by_id(doc_info["id"])
                    if doc:
                        doc_id = doc.get("id", "")
                        if doc_id and not any(d.get("index") == doc_id for d in retrieved_docs):
                            # 转换格式以保持一致性
                            formatted_doc = {
                                "index": doc_id,
                                "content": doc.get("content", ""),
                                "metadata": {
                                    "title": doc.get("title", ""),
                                    "category": doc.get("category", ""),
                                    "tags": doc.get("tags", []),
                                    "summary": doc.get("summary", ""),
                                    "similarity": 0.8  # 标签搜索默认高相似度
                                }
                            }
                            retrieved_docs.append(formatted_doc)

                    if len(retrieved_docs) >= 5:
                        break
            except Exception as e:
                print(f"      ⚠️  增强搜索失败: {str(e)}")

        # 按相似度排序并返回前5个文档
        retrieved_docs.sort(key=lambda x: x.get("metadata", {}).get("similarity", 0), reverse=True)
        return retrieved_docs[:5]

    def _build_enhanced_context_from_docs(self, docs: List[Dict[str, Any]], knowledge_point: str, difficulty: str) -> str:
        """从检索的文档构建增强的上下文"""
        context_parts = []

        for i, doc in enumerate(docs[:4], 1):  # 最多使用4个文档
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            title = metadata.get("title", "")
            category = metadata.get("category", "")
            tags = metadata.get("tags", [])
            similarity = metadata.get("similarity", 0)

            if content:
                # 构建文档标题
                doc_title = f"{title}" if title else f"资料{i}"
                if category:
                    doc_title += f" ({category})"

                # 选择合适的内容长度
                if len(content) > 800:
                    # 对于长文档，智能截取
                    if knowledge_point.lower() in content.lower():
                        # 如果包含知识点，尝试围绕知识点截取
                        content_parts = []
                        sentences = content.split('。')
                        for j, sentence in enumerate(sentences):
                            if knowledge_point.lower() in sentence.lower():
                                # 包含知识点的句子和前后句子
                                start_idx = max(0, j-1)
                                end_idx = min(len(sentences), j+2)
                                relevant_part = '。'.join(sentences[start_idx:end_idx])
                                if relevant_part.strip():
                                    content_parts.append(relevant_part.strip())

                        if content_parts:
                            content = '。'.join(content_parts[:2])  # 最多取两部分
                        else:
                            content = content[:800] + "..."
                    else:
                        content = content[:800] + "..."

                # 构建文档信息
                doc_info = f"资料{i}：{doc_title}\n"

                # 添加标签信息
                if tags:
                    relevant_tags = [tag for tag in tags if any(word in tag.lower() for word in knowledge_point.split())]
                    if relevant_tags:
                        doc_info += f"相关标签：{', '.join(relevant_tags[:3])}\n"

                # 添加内容
                doc_info += f"内容：{content}\n"

                # 添加相似度信息
                if similarity > 0:
                    doc_info += f"相关度：{similarity:.2f}\n"

                context_parts.append(doc_info)

        return "\n".join(context_parts) if context_parts else "未找到相关资料"

    def _build_context_from_docs(self, docs: List[Dict[str, Any]]) -> str:
        """从检索的文档构建上下文（保持向后兼容）"""
        return self._build_enhanced_context_from_docs(docs, "", "中等")

    def _get_available_tags(self) -> List[str]:
        """获取可用的标签（增强版，基于知识库）"""
        tags = set()

        try:
            # 策略1: 如果使用StoreRAG，直接从知识库获取标签
            if hasattr(self.rag_system, 'knowledge_store'):
                try:
                    # 获取知识库统计信息，从中提取标签
                    stats = self.rag_system.knowledge_store.get_statistics()
                    if 'categories' in stats:
                        tags.update(stats['categories'].keys())

                    # 从知识库文档中提取所有标签
                    for doc_info in self.rag_system.knowledge_store.get_all_documents():
                        doc = self.rag_system.knowledge_store.get_document(doc_info["id"])
                        if doc and doc.get("tags"):
                            tags.update(doc["tags"])
                except Exception as e:
                    print(f"从知识库获取标签失败: {str(e)}")

            # 策略2: 从检索系统中获取标签信息
            if hasattr(self.rag_system, 'search_knowledge_base'):
                try:
                    # 搜索一些通用概念来获取标签
                    common_topics = ["人工智能", "机器学习", "深度学习", "算法", "数据结构", "编程"]
                    for topic in common_topics:
                        results = self.rag_system.search_knowledge_base(topic, limit=3)
                        for doc_info in results:
                            doc = self.rag_system.get_document_by_id(doc_info["id"])
                            if doc and doc.get("tags"):
                                tags.update(doc["tags"])
                except Exception as e:
                    print(f"从搜索系统获取标签失败: {str(e)}")

            # 策略3: 兜底方案，使用一些常见的教育相关标签
            if not tags:
                tags.update([
                    "人工智能", "机器学习", "深度学习", "神经网络", "自然语言处理",
                    "计算机视觉", "算法", "数据结构", "编程", "Python",
                    "数学", "统计学", "线性代数", "概率论", "优化",
                    "基础概念", "原理", "方法", "应用", "实例", "练习"
                ])

        except Exception as e:
            print(f"获取可用标签时出错: {str(e)}")
            # 返回一些默认标签
            return ["人工智能", "机器学习", "算法", "编程", "基础概念"]

        # 清理和过滤标签
        cleaned_tags = []
        for tag in tags:
            tag = str(tag).strip()
            # 过滤掉太短、太长或无意义的标签
            if 2 <= len(tag) <= 20 and not tag.isdigit() and tag != "None":
                cleaned_tags.append(tag)

        return sorted(list(set(cleaned_tags)))  # 去重并排序

    def generate_question_set(
        self,
        count: int = 5,
        knowledge_points: List[str] = None,
        difficulty_levels: List[str] = None,
        question_types: List[str] = None
    ) -> List[Dict[str, Any]]:
        """生成题目集合"""
        if not self.rag_system:
            raise RuntimeError("系统未初始化，请先调用initialize()")

        questions = []
        difficulties = difficulty_levels or ["简单", "中等", "困难"]
        types = question_types or ["选择", "填空", "简答"]

        print(f"\n🎯 开始生成 {count} 道题目...")
        print(f"   难度范围: {', '.join(difficulties)}")
        print(f"   题型范围: {', '.join(types)}")
        if knowledge_points:
            print(f"   知识点: {', '.join(knowledge_points)}")
        print(f"   多样性控制: 启用（temperature=0.9，随机角度）")
        print()

        # 尝试导入tqdm
        try:
            from tqdm import tqdm
            iterator = tqdm(range(count), desc="生成题目", unit="题")
        except ImportError:
            iterator = range(count)
            print("提示: 安装tqdm可以显示进度条 (pip install tqdm)")

        # 用于跟踪已生成的题目，避免重复
        generated_patterns = set()

        for i in iterator:
            question_number = i + 1
            
            # 增加随机性：根据题目编号调整参数选择
            if i < count // 3:
                # 前1/3优先选简单题
                difficulty = random.choices(difficulties, weights=[0.5, 0.3, 0.2])[0] if "简单" in difficulties else random.choice(difficulties)
            elif i < 2 * count // 3:
                # 中1/3优先选中等题
                difficulty = random.choices(difficulties, weights=[0.2, 0.6, 0.2])[0] if "中等" in difficulties else random.choice(difficulties)
            else:
                # 后1/3优先选困难题
                difficulty = random.choices(difficulties, weights=[0.2, 0.3, 0.5])[0] if "困难" in difficulties else random.choice(difficulties)
            
            # 随机选择题型
            question_type = random.choice(types)

            if knowledge_points:
                # 指定知识点 - 增加循环使用逻辑
                # 确保不同题目使用不同知识点（如果可能）
                if len(knowledge_points) > 1:
                    knowledge_point = knowledge_points[i % len(knowledge_points)]
                else:
                    knowledge_point = random.choice(knowledge_points)
                    
                if not isinstance(iterator, range):
                    iterator.set_description(f"生成题目 [{knowledge_point}]")
                else:
                    print(f"  [{i+1}/{count}] 正在生成 {knowledge_point} - {difficulty} - {question_type}题...")
                
                # 生成题目特定的要求以增加多样性
                variation_hints = [
                    f"请从理论角度出发设计题目",
                    f"请结合实际应用场景设计题目",
                    f"请侧重考查核心概念",
                    f"请侧重考查实践能力",
                    f"请设计一道创新性题目"
                ]
                custom_hint = random.choice(variation_hints)
                
                question = self.generate_question(
                    knowledge_point=knowledge_point,
                    difficulty=difficulty,
                    question_type=question_type,
                    custom_requirements=custom_hint
                )
            else:
                # 随机生成
                if not isinstance(iterator, range):
                    iterator.set_description(f"生成题目 [{difficulty}-{question_type}]")
                else:
                    print(f"  [{i+1}/{count}] 正在生成 {difficulty} - {question_type}题...")
                
                # 添加随机提示增加多样性
                variation_hints = [
                    "题目应具有创新性",
                    "题目应贴近实际应用",
                    "题目应考查深层理解",
                    "题目应具有启发性",
                    "题目应注重实践性"
                ]
                custom_hint = random.choice(variation_hints)
                
                question = self.generate_question(
                    difficulty=difficulty,
                    question_type=question_type,
                    custom_requirements=custom_hint
                )

            # 简单的重复检测
            if question.get("success", False):
                question_text = question.get("question", "")
                # 创建题目指纹（前100字符）
                pattern = question_text[:100] if question_text else ""
                if pattern and pattern in generated_patterns:
                    print(f"     ⚠️ 检测到可能重复的题目，已标记")
                    question["possible_duplicate"] = True
                generated_patterns.add(pattern)
            
            questions.append(question)
            if question.get("success", False):
                if isinstance(iterator, range):
                    print(f"     ✅ 成功")
            else:
                error_msg = question.get("error", "未知错误")
                failure_message = f"❌ 第 {question_number} 道题目生成失败: {error_msg}"
                if hasattr(iterator, "write"):
                    iterator.write(failure_message)
                else:
                    print(f"     {failure_message}")

        print(f"\n✅ 题目生成完成！成功生成 {len(questions)}/{count} 道题目\n")
        return questions

    def export_questions(self, format: str = "txt") -> str:
        """导出生成的题目"""
        if not self.generated_questions:
            return "暂无生成的题目"

        if format.lower() == "txt":
            lines = []
            lines.append("智能出题系统 - 题目集合")
            lines.append(f"题目总数: {len(self.generated_questions)}")
            lines.append(f"RAG类型: {self.rag_type}")
            lines.append("=" * 50)

            for i, question in enumerate(self.generated_questions, 1):
                lines.append(f"\n第{i}题:")
                lines.append(f"题目类型: {question.get('question_type', '未知')}")
                lines.append(f"难度: {question.get('difficulty', '未知')}")
                lines.append(f"知识点: {question.get('knowledge_points', '未知')}")
                lines.append(f"题目: {question.get('question', '')}")

                if question.get('options'):
                    lines.append("选项:")
                    for option in question['options']:
                        lines.append(f"  {option}")

                lines.append(f"答案: {question.get('answer', '')}")
                lines.append(f"解析: {question.get('explanation', '')}")
                lines.append("-" * 30)

            return "\n".join(lines)

        elif format.lower() == "json":
            import json
            import os
            from datetime import datetime
            from pathlib import Path

            # 创建导出目录
            export_dir = Path("exports")
            export_dir.mkdir(exist_ok=True)

            # 创建questions子目录
            questions_dir = export_dir / "questions"
            questions_dir.mkdir(exist_ok=True)

            # 生成文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"questions_export_{timestamp}.json"
            filepath = questions_dir / filename

            # 生成导出数据
            export_data = {
                "export_info": {
                    "version": "1.0",
                    "exported_at": datetime.now().isoformat(),
                    "rag_type": self.rag_type,
                    "total_questions": len(self.generated_questions)
                },
                "questions": self.generated_questions
            }

            # 保存到文件
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)

            print(f"题目已导出到: {filepath}")
            return json.dumps(export_data, ensure_ascii=False, indent=2)

        else:
            return "不支持的导出格式"

    def get_generation_stats(self) -> Dict[str, Any]:
        """获取生成统计"""
        if not self.generated_questions:
            return {"message": "暂无生成记录"}

        stats = {
            "total_generated": len(self.generated_questions),
            "rag_type": self.rag_type,
            "difficulty_distribution": {},
            "type_distribution": {},
            "generation_methods": {}
        }

        for question in self.generated_questions:
            # 统计难度分布
            difficulty = question.get("difficulty", "未知")
            stats["difficulty_distribution"][difficulty] = stats["difficulty_distribution"].get(difficulty, 0) + 1

            # 统计题型分布
            q_type = question.get("question_type", "未知")
            stats["type_distribution"][q_type] = stats["type_distribution"].get(q_type, 0) + 1

            # 统计生成方法
            method = question.get("generation_method", "未知")
            stats["generation_methods"][method] = stats["generation_methods"].get(method, 0) + 1

        return stats
