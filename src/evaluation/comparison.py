"""
RAG系统比较器
"""

import time
from typing import Dict, List, Any, Optional
from pathlib import Path

from .evaluator import RAGEvaluator

class RAGComparison:
    """RAG系统比较器"""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client
        self.evaluator = RAGEvaluator(llm_client)
        self.comparison_results = {}

    def compare_rag_systems(
        self,
        rag_systems: Dict[str, Any],
        test_questions: List[Dict[str, Any]],
        comparison_name: str = "default_comparison"
    ) -> Dict[str, Any]:
        """比较多个RAG系统"""
        print(f"开始RAG系统比较: {comparison_name}")
        print(f"比较系统数量: {len(rag_systems)}")
        print(f"测试问题数量: {len(test_questions)}")

        comparison_results = {
            "comparison_name": comparison_name,
            "rag_systems": list(rag_systems.keys()),
            "total_questions": len(test_questions),
            "individual_results": {},
            "comparison_metrics": {},
            "ranking": {},
            "detailed_comparison": []
        }

        # 逐个评估系统
        for system_name, rag_system in rag_systems.items():
            print(f"\n评估系统: {system_name}")
            system_results = self.evaluator.evaluate_rag_system(
                rag_system,
                test_questions,
                f"{comparison_name}_{system_name}"
            )
            comparison_results["individual_results"][system_name] = system_results

        # 生成比较指标
        comparison_results["comparison_metrics"] = self._generate_comparison_metrics(
            comparison_results["individual_results"]
        )

        # 生成排名
        comparison_results["ranking"] = self._generate_ranking(
            comparison_results["comparison_metrics"]
        )

        # 生成详细比较
        comparison_results["detailed_comparison"] = self._generate_detailed_comparison(
            comparison_results["individual_results"],
            test_questions
        )

        # 保存结果
        self.comparison_results[comparison_name] = comparison_results

        # 打印摘要
        self._print_comparison_summary(comparison_results)

        return comparison_results

    def _generate_comparison_metrics(self, individual_results: Dict[str, Any]) -> Dict[str, Any]:
        """生成比较指标"""
        metrics = {}

        # 收集所有系统的指标
        for system_name, results in individual_results.items():
            summary = results.get("summary", {})
            metrics[system_name] = {
                "success_rate": summary.get("success_rate", 0),
                "avg_response_time": summary.get("avg_response_time", 0),
                "avg_precision": results.get("metrics", {}).get("avg_retrieval_precision", 0),
                "avg_recall": results.get("metrics", {}).get("avg_retrieval_recall", 0),
                "avg_f1": results.get("metrics", {}).get("avg_retrieval_f1", 0),
                "avg_answer_relevance": results.get("metrics", {}).get("avg_answer_relevance", 0),
                "avg_answer_accuracy": results.get("metrics", {}).get("avg_answer_accuracy", 0)
            }

        # 计算相对性能
        if len(metrics) > 1:
            metrics["relative_performance"] = self._calculate_relative_performance(metrics)

        return metrics

    def _calculate_relative_performance(self, metrics: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
        """计算相对性能"""
        relative = {}

        # 找到每个指标的最佳值
        metric_names = ["success_rate", "avg_precision", "avg_recall", "avg_f1", "avg_answer_relevance", "avg_answer_accuracy"]
        best_values = {}

        for metric in metric_names:
            values = [data[metric] for data in metrics.values() if metric in data]
            if values:
                best_values[metric] = max(values)

        # 计算相对性能（相对于最佳值）
        for system_name, system_metrics in metrics.items():
            relative[system_name] = {}
            for metric in metric_names:
                if metric in best_values and best_values[metric] > 0:
                    relative[system_name][metric] = system_metrics.get(metric, 0) / best_values[metric]
                else:
                    relative[system_name][metric] = 0

            # 响应时间是越小越好，所以要特殊处理
            if "avg_response_time" in best_values and best_values["avg_response_time"] > 0:
                best_time = min(data.get("avg_response_time", float('inf')) for data in metrics.values())
                if best_time > 0:
                    relative[system_name]["avg_response_time"] = best_time / system_metrics.get("avg_response_time", float('inf'))

        return relative

    def _generate_ranking(self, comparison_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """生成系统排名"""
        rankings = {}

        if "relative_performance" not in comparison_metrics:
            return {"error": "无法生成排名：缺少相对性能数据"}

        relative_perf = comparison_metrics["relative_performance"]

        # 计算综合得分
        composite_scores = {}
        for system_name, metrics in relative_perf.items():
            # 排除响应时间，使用其他指标的平均值
            score_metrics = ["success_rate", "avg_precision", "avg_recall", "avg_f1", "avg_answer_relevance", "avg_answer_accuracy"]
            valid_scores = [metrics.get(metric, 0) for metric in score_metrics if metric in metrics]
            composite_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0
            composite_scores[system_name] = composite_score

        # 排名
        sorted_systems = sorted(composite_scores.items(), key=lambda x: x[1], reverse=True)

        rankings["composite_scores"] = composite_scores
        rankings["overall_ranking"] = [{"system": system, "score": score} for system, score in sorted_systems]
        rankings["best_system"] = sorted_systems[0][0] if sorted_systems else None

        # 各项指标排名
        metric_names = ["success_rate", "avg_precision", "avg_recall", "avg_f1", "avg_answer_relevance", "avg_answer_accuracy", "avg_response_time"]
        rankings["metric_rankings"] = {}

        for metric in metric_names:
            metric_values = {}
            for system_name, system_metrics in comparison_metrics.items():
                if metric in system_metrics:
                    metric_values[system_name] = system_metrics[metric]

            if metric_values:
                # 对于响应时间，越小越好；其他指标，越大越好
                reverse_ranking = metric != "avg_response_time"
                sorted_metric = sorted(metric_values.items(), key=lambda x: x[1], reverse=reverse_ranking)
                rankings["metric_rankings"][metric] = [
                    {"system": system, "value": value, "rank": i+1}
                    for i, (system, value) in enumerate(sorted_metric)
                ]

        return rankings

    def _generate_detailed_comparison(
        self,
        individual_results: Dict[str, Any],
        test_questions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """生成详细比较"""
        detailed_comparison = []

        # 对每个问题进行详细比较
        for i, question_data in enumerate(test_questions):
            question = question_data["question"]
            comparison_item = {
                "question": question,
                "question_index": i + 1,
                "system_results": {},
                "winner": None,
                "analysis": ""
            }

            # 收集各系统对这个问题结果
            for system_name, results in individual_results.items():
                detailed_results = results.get("detailed_results", [])
                if i < len(detailed_results):
                    system_result = detailed_results[i]
                    comparison_item["system_results"][system_name] = {
                        "answer": system_result.get("answer", ""),
                        "success": system_result.get("success", False),
                        "response_time": system_result.get("response_time", 0),
                        "retrieval_precision": system_result.get("retrieval_precision", 0),
                        "answer_relevance": system_result.get("answer_relevance", 0),
                        "answer_accuracy": system_result.get("answer_accuracy", 0)
                    }

            # 确定最佳系统（基于综合得分）
            system_scores = {}
            for system_name, result_data in comparison_item["system_results"].items():
                # 计算综合得分（排除响应时间）
                score = (
                    result_data.get("retrieval_precision", 0) * 0.3 +
                    result_data.get("answer_relevance", 0) * 0.4 +
                    result_data.get("answer_accuracy", 0) * 0.3
                )
                system_scores[system_name] = score

            if system_scores:
                best_system = max(system_scores.items(), key=lambda x: x[1])
                comparison_item["winner"] = best_system[0]
                comparison_item["analysis"] = f"{best_system[0]} 在此问题上表现最佳（得分: {best_system[1]:.3f}）"

            detailed_comparison.append(comparison_item)

        return detailed_comparison

    def _print_comparison_summary(self, comparison_results: Dict[str, Any]) -> None:
        """打印比较摘要"""
        print(f"\n{'='*60}")
        print("RAG系统比较结果摘要")
        print(f"{'='*60}")

        # 整体排名
        ranking = comparison_results.get("ranking", {})
        if ranking.get("overall_ranking"):
            print("\n🏆 综合排名:")
            for i, item in enumerate(ranking["overall_ranking"], 1):
                system = item["system"]
                score = item["score"]
                print(f"  {i}. {system}: {score:.3f}")

        # 各项指标最佳系统
        metric_rankings = ranking.get("metric_rankings", {})
        if metric_rankings:
            print("\n📊 各项指标最佳系统:")
            metric_display_names = {
                "success_rate": "成功率",
                "avg_precision": "检索精确率",
                "avg_recall": "检索召回率",
                "avg_f1": "检索F1分数",
                "avg_answer_relevance": "答案相关性",
                "avg_answer_accuracy": "答案准确性",
                "avg_response_time": "响应时间"
            }

            for metric, rankings in metric_rankings.items():
                if rankings and len(rankings) > 0:
                    best = rankings[0]
                    display_name = metric_display_names.get(metric, metric)
                    print(f"  {display_name}: {best['system']} ({best['value']:.3f})")

        # 性能对比
        comparison_metrics = comparison_results.get("comparison_metrics", {})
        if comparison_metrics:
            print("\n📈 性能对比:")
            for system_name, metrics in comparison_metrics.items():
                if isinstance(metrics, dict):
                    print(f"\n  {system_name}:")
                    for metric_name, value in metrics.items():
                        if isinstance(value, (int, float)):
                            print(f"    {metric_name}: {value:.3f}")

        print(f"\n{'='*60}")

    def export_comparison_results(
        self,
        comparison_name: str = None,
        format: str = "json"
    ) -> str:
        """导出比较结果"""
        if comparison_name:
            results = self.comparison_results.get(comparison_name)
            if not results:
                return f"未找到比较结果: {comparison_name}"
            results_to_export = {comparison_name: results}
        else:
            results_to_export = self.comparison_results

        if format.lower() == "json":
            import json
            return json.dumps(results_to_export, ensure_ascii=False, indent=2)
        elif format.lower() == "txt":
            return self._format_comparison_as_text(results_to_export)
        elif format.lower() == "csv":
            return self._format_comparison_as_csv(results_to_export)
        else:
            return "不支持的导出格式"

    def _format_comparison_as_text(self, results: Dict[str, Any]) -> str:
        """将比较结果格式化为文本"""
        lines = []
        lines.append("RAG系统比较报告")
        lines.append("=" * 60)

        for comp_name, comp_data in results.items():
            lines.append(f"\n比较名称: {comp_name}")
            lines.append(f"比较系统: {', '.join(comp_data.get('rag_systems', []))}")

            # 整体排名
            ranking = comp_data.get("ranking", {})
            overall_ranking = ranking.get("overall_ranking", [])
            if overall_ranking:
                lines.append("\n🏆 综合排名:")
                for i, item in enumerate(overall_ranking, 1):
                    system = item["system"]
                    score = item["score"]
                    lines.append(f"  {i}. {system}: {score:.3f}")

            # 各项指标排名
            metric_rankings = ranking.get("metric_rankings", {})
            if metric_rankings:
                lines.append("\n📊 各项指标排名:")
                for metric, rankings in metric_rankings.items():
                    if rankings:
                        best = rankings[0]
                        lines.append(f"  {metric}: {best['system']} (第1名)")

        return "\n".join(lines)

    def _format_comparison_as_csv(self, results: Dict[str, Any]) -> str:
        """将比较结果格式化为CSV"""
        lines = ["比较名称,系统名称,成功率,平均响应时间,检索精确率,检索召回率,F1分数,答案相关性,答案准确性"]

        for comp_name, comp_data in results.items():
            comparison_metrics = comp_data.get("comparison_metrics", {})
            for system_name, metrics in comparison_metrics.items():
                if isinstance(metrics, dict):
                    line = f"{comp_name},{system_name}"
                    for metric in ["success_rate", "avg_response_time", "avg_precision", "avg_recall", "avg_f1", "avg_answer_relevance", "avg_answer_accuracy"]:
                        value = metrics.get(metric, 0)
                        line += f",{value:.3f}"
                    lines.append(line)

        return "\n".join(lines)

    def get_comparison_summary(self) -> Dict[str, Any]:
        """获取比较摘要"""
        if not self.comparison_results:
            return {"message": "暂无比较结果"}

        summary = {
            "total_comparisons": len(self.comparison_results),
            "comparison_names": list(self.comparison_results.keys()),
            "best_performing_systems": {},
            "comparison_trends": {}
        }

        # 找出各项表现最佳的系统
        for comp_name, comp_data in self.comparison_results.items():
            ranking = comp_data.get("ranking", {})
            best_system = ranking.get("best_system")
            if best_system:
                if best_system not in summary["best_performing_systems"]:
                    summary["best_performing_systems"][best_system] = 0
                summary["best_performing_systems"][best_system] += 1

        return summary