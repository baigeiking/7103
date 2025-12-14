"""
知识点讲解系统
"""

from typing import Dict, List, Any, Optional
from pathlib import Path

from ..rag import LLMRAGAgent, TraditionalRAG
from ..utils import get_default_llm_client
from ..utils.llm_utils import parse_json_from_llm_response

class KnowledgeExplainer:
    """知识点讲解系统"""

    def __init__(self, data_path: str, rag_type: str = "llm_agent", llm_client=None):
        self.data_path = Path(data_path)
        self.llm_client = llm_client or get_default_llm_client()
        self.rag_type = rag_type
        self.rag_system = None
        self.explanation_cache = {}

    def initialize(self) -> None:
        """初始化讲解系统"""
        if self.rag_type.lower() == "llm_agent":
            self.rag_system = LLMRAGAgent(str(self.data_path), self.llm_client)
        elif self.rag_type.lower() == "traditional":
            self.rag_system = TraditionalRAG(str(self.data_path), self.llm_client)
        else:
            raise ValueError(f"不支持的RAG类型: {self.rag_type}")

        self.rag_system.initialize(str(self.data_path))
        print(f"知识点讲解系统初始化完成，使用 {self.rag_type} RAG方案")

    def explain_knowledge_point(
        self,
        knowledge_point: str,
        depth: str = "standard",
        include_examples: bool = True,
        include_applications: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """讲解知识点"""
        if not self.rag_system:
            raise RuntimeError("系统未初始化，请先调用initialize()")

        # 检查缓存
        cache_key = f"{knowledge_point}_{depth}_{include_examples}_{include_applications}"
        if cache_key in self.explanation_cache:
            return self.explanation_cache[cache_key]

        try:
            # 检索相关内容
            retrieved_docs = self._retrieve_knowledge_content(knowledge_point)

            if not retrieved_docs:
                # 如果没有检索到内容，生成通用讲解
                explanation = self._generate_general_explanation(
                    knowledge_point, depth, include_examples, include_applications
                )
            else:
                # 基于检索内容生成讲解
                explanation = self._generate_contextual_explanation(
                    knowledge_point, retrieved_docs, depth, include_examples, include_applications
                )

            # 添加额外信息
            result = {
                "knowledge_point": knowledge_point,
                "explanation": explanation,
                "depth": depth,
                "include_examples": include_examples,
                "include_applications": include_applications,
                "retrieved_docs_count": len(retrieved_docs),
                "success": True
            }

            # 缓存结果
            self.explanation_cache[cache_key] = result
            return result

        except Exception as e:
            return {
                "knowledge_point": knowledge_point,
                "explanation": f"生成讲解时出错: {str(e)}",
                "success": False,
                "error": str(e)
            }

    def _retrieve_knowledge_content(self, knowledge_point: str) -> List[Dict[str, Any]]:
        """检索知识点相关内容"""
        # 构建多个查询以获取全面的信息
        queries = [
            f"{knowledge_point} 定义 概念",
            f"{knowledge_point} 原理 特点",
            f"{knowledge_point} 应用 实例",
            f"{knowledge_point} 分类 类型"
        ]

        all_docs = []
        for query in queries:
            docs = self.rag_system.retrieve(query, top_k=3)
            all_docs.extend(docs)

        # 去重（基于文档索引）
        seen_indices = set()
        unique_docs = []
        for doc in all_docs:
            index = doc.get("index", "")
            if index not in seen_indices:
                seen_indices.add(index)
                unique_docs.append(doc)

        return unique_docs[:8]  # 最多返回8个文档

    def _generate_contextual_explanation(
        self,
        knowledge_point: str,
        retrieved_docs: List[Dict[str, Any]],
        depth: str,
        include_examples: bool,
        include_applications: bool
    ) -> Dict[str, Any]:
        """基于检索内容生成讲解"""
        # 构建上下文
        context_parts = []
        for i, doc in enumerate(retrieved_docs[:5], 1):  # 最多使用5个文档
            content = doc.get("content", "")
            if content:
                context_parts.append(f"资料{i}: {content}")

        context = "\n\n".join(context_parts)

        # 构建讲解要求
        depth_instructions = {
            "basic": "提供基础、简洁的解释，适合初学者理解",
            "standard": "提供标准、详细的解释，包含核心概念和原理",
            "comprehensive": "提供全面、深入的解释，包含细节、原理、应用和前沿发展"
        }

        prompt = f"""基于以下学习资料，请对知识点"{knowledge_point}"进行详细讲解：

{depth_instructions.get(depth, depth_instructions['standard'])}

学习资料：
{context}

请生成包含以下内容的讲解：
1. 概念定义：清晰定义该知识点
2. 核心原理：解释其工作原理或理论基础
3. 主要特点：列出主要特征和要点{"，4. 实例说明：提供具体的例子和应用场景" if include_examples else ""}
{"5. 应用领域：说明实际应用领域和价值" if include_applications else ""}
{"6. 学习建议：提供学习该知识点的建议和方法" if depth == "comprehensive" else ""}

请以JSON格式返回：
{{
    "definition": "概念定义",
    "principles": "核心原理",
    "characteristics": ["特点1", "特点2", "特点3"],
    "examples": ["实例1", "实例2"],
    "applications": ["应用1", "应用2"],
    "learning_tips": "学习建议",
    "related_concepts": ["相关概念1", "相关概念2"],
    "explanation_text": "完整的讲解文本"
}}"""

        try:
            response = self.llm_client.generate_response(prompt)
            explanation_data = parse_json_from_llm_response(response)

            # 确保包含必要的字段
            explanation_data.setdefault("examples", [] if not include_examples else [])
            explanation_data.setdefault("applications", [] if not include_applications else [])

            return explanation_data

        except Exception as e:
            print(f"生成上下文讲解时出错: {str(e)}")
            return self._generate_general_explanation(knowledge_point, depth, include_examples, include_applications)

    def _generate_general_explanation(
        self,
        knowledge_point: str,
        depth: str,
        include_examples: bool,
        include_applications: bool
    ) -> Dict[str, Any]:
        """生成通用讲解（不依赖检索结果）"""
        depth_instructions = {
            "basic": "提供基础、简洁的解释，适合初学者理解",
            "standard": "提供标准、详细的解释，包含核心概念和原理",
            "comprehensive": "提供全面、深入的解释，包含细节、原理、应用和前沿发展"
        }

        prompt = f"""请对知识点"{knowledge_point}"进行详细讲解：

{depth_instructions.get(depth, depth_instructions['standard'])}

请生成包含以下内容的讲解：
1. 概念定义：清晰定义该知识点
2. 核心原理：解释其工作原理或理论基础
3. 主要特点：列出主要特征和要点{"，4. 实例说明：提供具体的例子和应用场景" if include_examples else ""}
{"5. 应用领域：说明实际应用领域和价值" if include_applications else ""}
{"6. 学习建议：提供学习该知识点的建议和方法" if depth == "comprehensive" else ""}

请以JSON格式返回：
{{
    "definition": "概念定义",
    "principles": "核心原理",
    "characteristics": ["特点1", "特点2", "特点3"],
    "examples": ["实例1", "实例2"],
    "applications": ["应用1", "应用2"],
    "learning_tips": "学习建议",
    "related_concepts": ["相关概念1", "相关概念2"],
    "explanation_text": "完整的讲解文本"
}}"""

        try:
            response = self.llm_client.generate_response(prompt)
            explanation_data = parse_json_from_llm_response(response)

            # 确保包含必要的字段
            explanation_data.setdefault("examples", [] if not include_examples else [])
            explanation_data.setdefault("applications", [] if not include_applications else [])

            return explanation_data

        except Exception as e:
            print(f"生成通用讲解时出错: {str(e)}")
            return {
                "definition": f"{knowledge_point}的相关概念讲解",
                "principles": "由于技术限制，无法提供详细原理说明",
                "characteristics": ["待补充"],
                "examples": [] if not include_examples else ["待补充"],
                "applications": [] if not include_applications else ["待补充"],
                "learning_tips": "" if depth != "comprehensive" else "建议查阅相关教材和资料",
                "related_concepts": ["相关概念"],
                "explanation_text": f"关于{knowledge_point}的讲解内容生成失败，请稍后重试。"
            }

    def compare_concepts(self, concept1: str, concept2: str) -> Dict[str, Any]:
        """比较两个概念"""
        try:
            # 分别获取两个概念的讲解
            explanation1 = self.explain_knowledge_point(concept1, depth="standard")
            explanation2 = self.explain_knowledge_point(concept2, depth="standard")

            # 生成比较
            prompt = f"""请比较以下两个概念的异同：

概念1：{concept1}
概念2：{concept2}

基于以下信息：

概念1说明：
{explanation1.get('explanation', {}).get('definition', '')}

概念2说明：
{explanation2.get('explanation', {}).get('definition', '')}

请从以下方面进行比较：
1. 定义差异
2. 主要区别
3. 联系关系
4. 应用场景差异

请以JSON格式返回：
{{
    "concept1": "{concept1}",
    "concept2": "{concept2}",
    "definition_comparison": "定义比较",
    "key_differences": ["区别1", "区别2", "区别3"],
    "similarities": ["相似点1", "相似点2"],
    "relationship": "概念间关系",
    "application_differences": "应用场景差异",
    "comparison_summary": "比较总结"
}}"""

            response = self.llm_client.generate_response(prompt)
            comparison_data = parse_json_from_llm_response(response)

            comparison_data.update({
                "success": True
            })

            return comparison_data

        except Exception as e:
            return {
                "concept1": concept1,
                "concept2": concept2,
                "error": str(e),
                "success": False
            }

    def get_knowledge_map(self, knowledge_point: str, depth: int = 2) -> Dict[str, Any]:
        """获取知识点图谱"""
        try:
            # 获取基础讲解
            base_explanation = self.explain_knowledge_point(knowledge_point, depth="standard")
            related_concepts = base_explanation.get("explanation", {}).get("related_concepts", [])

            knowledge_map = {
                "central_concept": knowledge_point,
                "related_concepts": [],
                "depth": depth
            }

            if depth > 1 and related_concepts:
                # 获取相关概念的基本信息
                for concept in related_concepts[:5]:  # 限制相关概念数量
                    concept_info = {
                        "name": concept,
                        "definition": "",  # 可以进一步获取定义
                        "relationship": "相关"
                    }
                    knowledge_map["related_concepts"].append(concept_info)

            return knowledge_map

        except Exception as e:
            return {
                "error": str(e),
                "success": False
            }

    def export_explanation(self, knowledge_point: str, format: str = "txt") -> str:
        """导出知识点讲解"""
        # 先获取讲解
        result = self.explain_knowledge_point(knowledge_point)
        if not result.get("success"):
            return f"获取{knowledge_point}讲解失败"

        explanation = result.get("explanation", {})

        if format.lower() == "txt":
            lines = []
            lines.append(f"知识点讲解: {knowledge_point}")
            lines.append(f"讲解深度: {result.get('depth', 'standard')}")
            lines.append("=" * 50)

            lines.append(f"\n1. 概念定义:")
            lines.append(explanation.get("definition", ""))

            lines.append(f"\n2. 核心原理:")
            lines.append(explanation.get("principles", ""))

            lines.append(f"\n3. 主要特点:")
            for char in explanation.get("characteristics", []):
                lines.append(f"  - {char}")

            if explanation.get("examples"):
                lines.append(f"\n4. 实例说明:")
                for example in explanation.get("examples", []):
                    lines.append(f"  - {example}")

            if explanation.get("applications"):
                lines.append(f"\n5. 应用领域:")
                for app in explanation.get("applications", []):
                    lines.append(f"  - {app}")

            if explanation.get("learning_tips"):
                lines.append(f"\n6. 学习建议:")
                lines.append(explanation.get("learning_tips", ""))

            lines.append(f"\n7. 相关概念:")
            for concept in explanation.get("related_concepts", []):
                lines.append(f"  - {concept}")

            return "\n".join(lines)

        elif format.lower() == "json":
            import json
            return json.dumps(result, ensure_ascii=False, indent=2)

        else:
            return "不支持的导出格式"

    def clear_cache(self) -> None:
        """清空讲解缓存"""
        self.explanation_cache.clear()

    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        return {
            "cached_explanations": len(self.explanation_cache),
            "cache_keys": list(self.explanation_cache.keys())
        }
