"""
智能问答系统
"""

from typing import Dict, List, Any, Optional
from pathlib import Path

from ..rag import LLMRAGAgent, TraditionalRAG
from ..utils import get_default_llm_client

class IntelligentQA:
    """智能问答系统"""

    def __init__(self, data_path: str, rag_type: str = "llm_agent", llm_client=None):
        self.data_path = Path(data_path)
        self.llm_client = llm_client or get_default_llm_client()
        self.rag_type = rag_type
        self.rag_system = None
        self.conversation_history = []

    def initialize(self) -> None:
        """初始化问答系统"""
        if self.rag_type.lower() == "llm_agent":
            self.rag_system = LLMRAGAgent(str(self.data_path), self.llm_client)
        elif self.rag_type.lower() == "traditional":
            self.rag_system = TraditionalRAG(str(self.data_path), self.llm_client)
        else:
            raise ValueError(f"不支持的RAG类型: {self.rag_type}")

        self.rag_system.initialize(str(self.data_path))
        print(f"智能问答系统初始化完成，使用 {self.rag_type} RAG方案")

    def ask_question(self, question: str, include_context: bool = True, **kwargs) -> Dict[str, Any]:
        """提问"""
        if not self.rag_system:
            raise RuntimeError("系统未初始化，请先调用initialize()")

        try:
            # 构建上下文增强的问题
            if self.conversation_history and include_context:
                enhanced_question = self._build_contextual_question(question)
            else:
                enhanced_question = question

            # 使用RAG系统回答问题
            result = self.rag_system.query(enhanced_question, **kwargs)

            # 添加到对话历史
            self.conversation_history.append({
                "question": question,
                "answer": result.get("answer", ""),
                "context_used": enhanced_question != question
            })

            # 保持对话历史长度
            if len(self.conversation_history) > 10:
                self.conversation_history = self.conversation_history[-10:]

            # 添加额外信息
            result.update({
                "rag_type": self.rag_type,
                "conversation_id": len(self.conversation_history),
                "context_enhanced": enhanced_question != question,
                "retrieved_count": result.get("doc_count", 0)
            })

            return result

        except Exception as e:
            return {
                "question": question,
                "answer": f"处理问题时出错: {str(e)}",
                "success": False,
                "error": str(e),
                "rag_type": self.rag_type
            }

    def _build_contextual_question(self, current_question: str) -> str:
        """构建上下文增强的问题"""
        if not self.conversation_history:
            return current_question

        # 获取最近的对话
        recent_history = self.conversation_history[-3:]  # 最近3轮对话

        context_parts = []
        for i, exchange in enumerate(recent_history):
            context_parts.append(f"用户问题{i+1}: {exchange['question']}")
            context_parts.append(f"回答{i+1}: {exchange['answer'][:200]}...")  # 只取前200字符

        context_text = "\n".join(context_parts)

        enhanced_question = f"""基于以下对话上下文，请回答当前问题：

对话历史：
{context_text}

当前问题：{current_question}

请结合之前的对话内容来回答当前问题。如果当前问题与之前内容无关，可以直接回答。"""

        return enhanced_question

    def clear_history(self) -> None:
        """清空对话历史"""
        self.conversation_history = []

    def get_conversation_summary(self) -> Dict[str, Any]:
        """获取对话摘要"""
        if not self.conversation_history:
            return {"message": "暂无对话历史"}

        return {
            "total_exchanges": len(self.conversation_history),
            "rag_type": self.rag_type,
            "recent_questions": [exchange["question"] for exchange in self.conversation_history[-5:]],
            "conversation_history": self.conversation_history
        }

    def switch_rag_type(self, new_type: str) -> None:
        """切换RAG类型"""
        if new_type.lower() == self.rag_type.lower():
            return

        self.rag_type = new_type.lower()
        self.initialize()
        self.clear_history()  # 切换时清空历史
        print(f"已切换到 {new_type} RAG方案")

    def get_system_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        if not self.rag_system:
            return {"error": "系统未初始化"}

        stats = {
            "rag_type": self.rag_type,
            "data_path": str(self.data_path),
            "conversation_history_length": len(self.conversation_history)
        }

        # 添加特定RAG系统的统计信息
        if hasattr(self.rag_system, 'get_data_summary'):
            stats["data_summary"] = self.rag_system.get_data_summary()

        if hasattr(self.rag_system, 'get_retrieval_stats'):
            stats["retrieval_stats"] = self.rag_system.get_retrieval_stats()

        return stats

    def batch_ask_questions(self, questions: List[str], **kwargs) -> List[Dict[str, Any]]:
        """批量提问"""
        results = []
        for i, question in enumerate(questions):
            print(f"正在处理问题 {i+1}/{len(questions)}: {question[:50]}...")
            result = self.ask_question(question, **kwargs)
            results.append(result)

        return results

    def export_conversation(self, format: str = "txt") -> str:
        """导出对话历史"""
        if not self.conversation_history:
            return "暂无对话历史"

        if format.lower() == "txt":
            lines = []
            lines.append(f"智能问答系统对话记录")
            lines.append(f"RAG类型: {self.rag_type}")
            lines.append(f"对话轮数: {len(self.conversation_history)}")
            lines.append("=" * 50)

            for i, exchange in enumerate(self.conversation_history, 1):
                lines.append(f"\n第{i}轮对话:")
                lines.append(f"问题: {exchange['question']}")
                lines.append(f"回答: {exchange['answer']}")
                lines.append("-" * 30)

            return "\n".join(lines)

        elif format.lower() == "json":
            import json
            return json.dumps({
                "rag_type": self.rag_type,
                "total_exchanges": len(self.conversation_history),
                "conversation_history": self.conversation_history
            }, ensure_ascii=False, indent=2)

        else:
            return "不支持的导出格式"