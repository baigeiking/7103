"""
RAG系统评估器
"""

import time
import json
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass

@dataclass
class EvaluationMetrics:
    """评估指标"""
    retrieval_precision: float = 0.0
    retrieval_recall: float = 0.0
    retrieval_f1: float = 0.0
    answer_relevance: float = 0.0
    answer_accuracy: float = 0.0
    response_time: float = 0.0
    success_rate: float = 0.0

class RAGEvaluator:
    """RAG系统评估器"""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client
        self.evaluation_results = {}

    def evaluate_rag_system(
        self,
        rag_system,
        test_questions: List[Dict[str, Any]],
        evaluation_name: str = "default"
    ) -> Dict[str, Any]:
        """评估RAG系统"""
        print(f"开始评估RAG系统: {evaluation_name}")
        print(f"测试问题数量: {len(test_questions)}")

        results = {
            "evaluation_name": evaluation_name,
            "total_questions": len(test_questions),
            "metrics": {},
            "detailed_results": [],
            "summary": {}
        }

        # 批量评估问题
        all_metrics = []
        successful_evaluations = 0

        for i, test_case in enumerate(test_questions, 1):
            print(f"评估问题 {i}/{len(test_questions)}: {test_case['question'][:50]}...")

            # 评估单个问题
            metric_result = self._evaluate_single_question(rag_system, test_case)
            all_metrics.append(metric_result)

            if metric_result.get("success", False):
                successful_evaluations += 1

            results["detailed_results"].append(metric_result)

        # 计算总体指标
        overall_metrics = self._calculate_overall_metrics(all_metrics)
        results["metrics"] = overall_metrics
        results["summary"] = {
            "successful_evaluations": successful_evaluations,
            "success_rate": successful_evaluations / len(test_questions) * 100,
            "avg_response_time": sum(m.get("response_time", 0) for m in all_metrics) / len(all_metrics),
            "evaluation_completed_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }

        # 保存结果
        self.evaluation_results[evaluation_name] = results
        print(f"评估完成，成功率: {results['summary']['success_rate']:.1f}%")

        return results

    def _evaluate_single_question(self, rag_system, test_case: Dict[str, Any]) -> Dict[str, Any]:
        """评估单个问题"""
        question = test_case["question"]
        expected_answer = test_case.get("expected_answer", "")
        expected_retrieval_docs = test_case.get("expected_retrieval_docs", [])

        try:
            start_time = time.time()

            # 执行查询
            result = rag_system.query(question)
            response_time = time.time() - start_time

            # 计算各种指标
            retrieval_metrics = self._evaluate_retrieval(
                result.get("retrieved_docs", []),
                expected_retrieval_docs
            )

            answer_metrics = self._evaluate_answer(
                result.get("answer", ""),
                expected_answer,
                question
            )

            return {
                "question": question,
                "answer": result.get("answer", ""),
                "retrieved_docs": result.get("retrieved_docs", []),
                "success": result.get("success", False),
                "response_time": response_time,
                "retrieval_precision": retrieval_metrics["precision"],
                "retrieval_recall": retrieval_metrics["recall"],
                "retrieval_f1": retrieval_metrics["f1"],
                "answer_relevance": answer_metrics["relevance"],
                "answer_accuracy": answer_metrics["accuracy"],
                "error": result.get("error", "")
            }

        except Exception as e:
            return {
                "question": question,
                "success": False,
                "error": str(e),
                "response_time": 0,
                "retrieval_precision": 0,
                "retrieval_recall": 0,
                "retrieval_f1": 0,
                "answer_relevance": 0,
                "answer_accuracy": 0
            }

    def _evaluate_retrieval(
        self,
        retrieved_docs: List[Dict[str, Any]],
        expected_docs: List[str]
    ) -> Dict[str, float]:
        """评估检索质量"""
        if not expected_docs:
            # 如果没有期望的检索文档，基于文档数量和质量进行简单评估
            return {
                "precision": min(1.0, len(retrieved_docs) / 5.0),  # 假设期望5个文档
                "recall": min(1.0, len(retrieved_docs) / 5.0),
                "f1": 0.5
            }

        # 提取检索到的文档索引
        retrieved_indices = [doc.get("index", "") for doc in retrieved_docs]
        expected_set = set(expected_docs)
        retrieved_set = set(retrieved_indices)

        # 计算精确率和召回率
        true_positives = len(expected_set & retrieved_set)
        precision = true_positives / len(retrieved_set) if retrieved_set else 0
        recall = true_positives / len(expected_set) if expected_set else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

    def _evaluate_answer(
        self,
        generated_answer: str,
        expected_answer: str,
        question: str
    ) -> Dict[str, float]:
        """评估答案质量"""
        if not expected_answer:
            # 如果没有期望答案，使用简单的启发式评估
            return self._heuristic_answer_evaluation(generated_answer, question)

        if not self.llm_client:
            # 如果没有LLM客户端，使用启发式方法
            return self._heuristic_answer_evaluation(generated_answer, question)

        try:
            # 使用LLM评估答案质量
            prompt = f"""请评估以下生成的答案的质量：

问题：{question}

标准答案：{expected_answer}

生成答案：{generated_answer}

请从以下方面评估（0-1分）：
1. 相关性：答案是否与问题相关
2. 准确性：答案是否准确正确
3. 完整性：答案是否完整全面

请以JSON格式返回评分：
{{
    "relevance": 0.0-1.0,
    "accuracy": 0.0-1.0,
    "completeness": 0.0-1.0,
    "overall_score": 0.0-1.0,
    "feedback": "评估反馈"
}}"""

            response = self.llm_client.generate_response(prompt)
            evaluation = json.loads(response)

            return {
                "relevance": evaluation.get("relevance", 0.5),
                "accuracy": evaluation.get("accuracy", 0.5),
                "completeness": evaluation.get("completeness", 0.5)
            }

        except Exception as e:
            print(f"LLM评估答案时出错: {str(e)}")
            return self._heuristic_answer_evaluation(generated_answer, question)

    def _heuristic_answer_evaluation(self, answer: str, question: str) -> Dict[str, float]:
        """启发式答案评估"""
        if not answer:
            return {"relevance": 0.0, "accuracy": 0.0}

        # 简单的启���式规则
        answer_length = len(answer)
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())

        # 相关性：基于词汇重叠
        relevance = len(question_words & answer_words) / len(question_words) if question_words else 0

        # 准确性：基于答案长度和内容丰富度（简化）
        accuracy = min(1.0, answer_length / 100)  # 假设100个字符为满分

        return {
            "relevance": min(1.0, relevance),
            "accuracy": accuracy
        }

    def _calculate_overall_metrics(self, all_metrics: List[Dict[str, Any]]) -> Dict[str, float]:
        """计算总体指标"""
        if not all_metrics:
            return {}

        # 计算平均值
        metrics = {}
        metric_keys = [
            "retrieval_precision", "retrieval_recall", "retrieval_f1",
            "answer_relevance", "answer_accuracy", "response_time"
        ]

        for key in metric_keys:
            values = [m.get(key, 0) for m in all_metrics if key in m]
            if values:
                metrics[f"avg_{key}"] = sum(values) / len(values)
                metrics[f"max_{key}"] = max(values)
                metrics[f"min_{key}"] = min(values)

        return metrics

    def generate_test_questions(self, data_path: str, count: int = 20) -> List[Dict[str, Any]]:
        """生成测试问题"""
        data_path = Path(data_path)
        test_questions = []

        # 从不同的数据类型生成问题
        for data_type in ["ppt", "exam", "ebook"]:
            type_path = data_path / data_type
            if not type_path.exists():
                continue

            # 收集该类型的文档
            docs = []
            for json_file in type_path.glob("**/*.json"):
                if json_file.name != "summary.json":
                    try:
                        with open(json_file, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            docs.append(data)
                    except:
                        continue

            # 为该类型生成问题
            type_questions = self._generate_questions_for_type(docs, data_type, count // 3)
            test_questions.extend(type_questions)

        # 随机选择指定数量的问题
        import random
        random.shuffle(test_questions)
        return test_questions[:count]

    def _generate_questions_for_type(
        self,
        docs: List[Dict[str, Any]],
        data_type: str,
        count: int
    ) -> List[Dict[str, Any]]:
        """为特定数据类型生成问题"""
        questions = []
        if not docs:
            return questions

        # 根据数据类型选择问题模板
        if data_type == "ppt":
            templates = [
                "什么是{}？",
                "{}的主要特点是什么？",
                "请解释{}的概念。",
                "{}是如何工作的？",
                "{}的应用有哪些？"
            ]
        elif data_type == "exam":
            templates = [
                "请解答关于{}的问题。",
                "如何解决{}相关的问题？",
                "{}的重点是什么？",
                "请分析{}的解题方法。"
            ]
        else:  # ebook
            templates = [
                "请详细介绍{}。",
                "{}的理论基础是什么？",
                "如何理解{}？",
                "{}的核心内容是什么？"
            ]

        # 从文档中提取关键词作为问题基础
        all_tags = set()
        for doc in docs:
            tags = doc.get("tag", "")
            if tags:
                all_tags.update(tag.strip() for tag in tags.split(",") if tag.strip())

        # 生成问题
        tag_list = list(all_tags)
        for i in range(min(count, len(tag_list))):
            keyword = tag_list[i % len(tag_list)]
            template = templates[i % len(templates)]
            question = template.format(keyword)

            # 使用文档内容作为期望答案的一部分
            relevant_doc = docs[i % len(docs)]
            expected_answer = relevant_doc.get("raw", "")[:200] + "..." if len(relevant_doc.get("raw", "")) > 200 else relevant_doc.get("raw", "")

            questions.append({
                "question": question,
                "expected_answer": expected_answer,
                "expected_retrieval_docs": [relevant_doc.get("index", "")],
                "data_type": data_type,
                "keyword": keyword
            })

        return questions

    def export_evaluation_results(
        self,
        evaluation_name: str = None,
        format: str = "json"
    ) -> str:
        """导出评估结果"""
        if evaluation_name:
            results = self.evaluation_results.get(evaluation_name)
            if not results:
                return f"未找到评估结果: {evaluation_name}"
            results_to_export = {evaluation_name: results}
        else:
            results_to_export = self.evaluation_results

        if format.lower() == "json":
            return json.dumps(results_to_export, ensure_ascii=False, indent=2)
        elif format.lower() == "txt":
            return self._format_results_as_text(results_to_export)
        else:
            return "不支持的导出格式"

    def _format_results_as_text(self, results: Dict[str, Any]) -> str:
        """将结果格式化为文本"""
        lines = []
        lines.append("RAG系统评估报告")
        lines.append("=" * 50)

        for eval_name, eval_data in results.items():
            lines.append(f"\n评估名称: {eval_name}")
            lines.append(f"总问题数: {eval_data.get('total_questions', 0)}")

            summary = eval_data.get("summary", {})
            lines.append(f"成功率: {summary.get('success_rate', 0):.1f}%")
            lines.append(f"平均响应时间: {summary.get('avg_response_time', 0):.2f}秒")

            metrics = eval_data.get("metrics", {})
            if metrics:
                lines.append("\n性能指标:")
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        lines.append(f"  {key}: {value:.3f}")

        return "\n".join(lines)

    def get_evaluation_summary(self) -> Dict[str, Any]:
        """获取评估摘要"""
        if not self.evaluation_results:
            return {"message": "暂无评估结果"}

        summary = {
            "total_evaluations": len(self.evaluation_results),
            "evaluation_names": list(self.evaluation_results.keys()),
            "best_performing": {},
            "performance_comparison": {}
        }

        # 比较不同评估的性能
        for name, data in self.evaluation_results.items():
            summary["performance_comparison"][name] = {
                "success_rate": data.get("summary", {}).get("success_rate", 0),
                "avg_response_time": data.get("summary", {}).get("avg_response_time", 0),
                "avg_accuracy": data.get("metrics", {}).get("avg_answer_accuracy", 0)
            }

        return summary