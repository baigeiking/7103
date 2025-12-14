"""
智能学习系统主入口
"""

import argparse
import sys
from pathlib import Path

# 设置标准输出编码为utf-8，解决Windows下 emoji 输出报错问题
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / "src"))

from src.config import get_config, load_env_config
from src.processors import PPTProcessor, PDFProcessor, EbookProcessor
from src.rag import LLMRAGAgent, TraditionalRAG
from src.apps import IntelligentQA, QuestionGenerator, KnowledgeExplainer
from src.evaluation import RAGEvaluator, RAGComparison
from src.store import DocumentManager, StoreRAG

def main():
    parser = argparse.ArgumentParser(description="基于RAG的智能学习系统")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # 数据处理命令
    process_parser = subparsers.add_parser("process", help="处理原始数据")
    process_parser.add_argument("--type", choices=["ppt", "pdf", "ebook", "all"], default="all", help="处理的数据类型")
    process_parser.add_argument("--input", "-i", required=True, help="输入目录路径")
    process_parser.add_argument("--output", "-o", help="输出目录路径（可选）")

    # 问答命令
    qa_parser = subparsers.add_parser("qa", help="智能问答")
    qa_parser.add_argument("--data", "-d", required=True, help="数据目录路径")
    qa_parser.add_argument("--rag-type", choices=["llm_agent", "traditional"], default="llm_agent", help="RAG类型")
    qa_parser.add_argument("--interactive", "-i", action="store_true", help="交互式问答")

    # 出题命令
    question_parser = subparsers.add_parser("question", help="智能出题")
    question_parser.add_argument("--data", "-d", required=True, help="数据目录路径")
    question_parser.add_argument("--rag-type", choices=["llm_agent", "traditional"], default="llm_agent", help="RAG类型")
    question_parser.add_argument("--count", "-c", type=int, default=5, help="出题数量")
    question_parser.add_argument("--knowledge-point", "-k", help="指定知识点")
    question_parser.add_argument("--difficulty", choices=["简单", "中等", "困难"], default="中等", help="难度")

    # 知识讲解命令
    explain_parser = subparsers.add_parser("explain", help="知识点讲解")
    explain_parser.add_argument("--data", "-d", required=True, help="数据目录路径")
    explain_parser.add_argument("--rag-type", choices=["llm_agent", "traditional"], default="llm_agent", help="RAG类型")
    explain_parser.add_argument("--knowledge-point", "-k", required=True, help="要讲解的知识点")

    # 评估命令
    eval_parser = subparsers.add_parser("eval", help="系统评估")
    eval_parser.add_argument("--data", "-d", required=True, help="数据目录路径")
    eval_parser.add_argument("--rag-types", choices=["llm_agent", "traditional", "both"], default="both", help="评估的RAG类型")
    eval_parser.add_argument("--questions", "-q", type=int, default=20, help="测试问题数量")

    # Web界面命令
    web_parser = subparsers.add_parser("web", help="启动Web界面")
    web_parser.add_argument("--data", "-d", default="./store/documents", help="数据目录路径（默认: ./store/documents）")
    web_parser.add_argument("--port", "-p", type=int, default=8501, help="端口号")

    # store/documents 原始文件处理命令
    docs_parser = subparsers.add_parser("docs", help="处理store/documents下的原始文件并更新知识库")
    docs_parser.add_argument("--max-workers", type=int, default=None, help="并行处理线程数（默认自动）")
    docs_parser.add_argument("--force", action="store_true", help="忽略缓存，强制重新处理所有文件")

    # 知识库管理命令
    store_parser = subparsers.add_parser("store", help="知识库管理")
    store_parser.add_argument("--action", choices=["migrate", "add", "search", "stats", "export", "rebuild"], required=True, help="知识库操作")
    store_parser.add_argument("--processed-data", help="processed数据目录路径（用于迁移）")
    store_parser.add_argument("--title", help="添加文档的标题")
    store_parser.add_argument("--content", help="添加文档的内容")
    store_parser.add_argument("--category", choices=["ppt", "exam", "ebook"], default="ebook", help="文档类别")
    store_parser.add_argument("--tags", help="文档标签（逗号分隔）")
    store_parser.add_argument("--query", help="搜索查询")
    store_parser.add_argument("--output", help="输出文件路径")

    # 配置命令
    config_parser = subparsers.add_parser("config", help="配置管理")
    config_parser.add_argument("--show", action="store_true", help="显示当前配置")
    config_parser.add_argument("--check", action="store_true", help="检查配置")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    try:
        if args.command == "process":
            handle_process_command(args)
        elif args.command == "qa":
            handle_qa_command(args)
        elif args.command == "question":
            handle_question_command(args)
        elif args.command == "explain":
            handle_explain_command(args)
        elif args.command == "eval":
            handle_eval_command(args)
        elif args.command == "store":
            handle_store_command(args)
        elif args.command == "web":
            handle_web_command(args)
        elif args.command == "docs":
            handle_docs_command(args)
        elif args.command == "config":
            handle_config_command(args)
    except Exception as e:
        print(f"执行命令时出错: {str(e)}")
        sys.exit(1)

def handle_process_command(args):
    """处理数据处理命令"""
    print("🚀 开始数据处理...")
    config = get_config()

    input_dir = Path(args.input)
    output_dir = Path(args.output) if args.output else config["paths"]["processed_data"]

    if not input_dir.exists():
        print(f"❌ 输入目录不存在: {input_dir}")
        return

    processors = []
    if args.type in ["ppt", "all"]:
        processors.append(("PPT", PPTProcessor(), [".pptx"]))
    if args.type in ["pdf", "all"]:
        processors.append(("PDF", PDFProcessor(), [".pdf"]))
    if args.type in ["ebook", "all"]:
        processors.append(("Ebook", EbookProcessor(), [".pdf", ".epub", ".txt"]))

    for name, processor, extensions in processors:
        print(f"\n📁 处理{name}文件...")
        results = processor.process_batch_files(str(input_dir), str(output_dir / name.lower()), extensions)

        print(f"  ✅ 总文件数: {results['total_files']}")
        print(f"  ✅ 成功处理: {results['processed']}")
        print(f"  ❌ 处理失败: {results['failed']}")

        if results['failed_files']:
            print(f"  ⚠️ 失败文件:")
            for failed_file in results['failed_files']:
                print(f"    - {failed_file}")

    print(f"\n🎉 数据处理完成！结果保存在: {output_dir}")

def handle_qa_command(args):
    """处理问答命令"""
    print("🤖 启动智能问答系统...")

    qa_system = IntelligentQA(args.data, args.rag_type)
    qa_system.initialize()

    if args.interactive:
        print("\n💬 进入交互式问答模式（输入 'quit' 退出）:")
        while True:
            question = input("\n❓ 请输入您的问题: ").strip()
            if question.lower() in ['quit', 'exit', '退出']:
                break

            if not question:
                continue

            print("🔍 正在搜索答案...")
            result = qa_system.ask_question(question)

            print(f"\n📝 答案:")
            print(result.get("answer", "抱歉，无法生成答案"))

            if result.get("retrieved_count", 0) > 0:
                print(f"\n📚 参考资料数量: {result['retrieved_count']}")
    else:
        question = input("❓ 请输入您的问题: ").strip()
        if question:
            result = qa_system.ask_question(question)
            print(f"\n📝 答案:")
            print(result.get("answer", "抱歉，无法生成答案"))

def handle_question_command(args):
    """处理出题命令"""
    print("📝 启动智能出题系统...")

    generator = QuestionGenerator(args.data, args.rag_type)
    generator.initialize()

    if args.knowledge_point:
        print(f"🎯 为知识点 '{args.knowledge_point}' 生成 {args.count} 道题目...")
        questions = []
        failures = 0
        for i in range(args.count):
            question = generator.generate_question(
                knowledge_point=args.knowledge_point,
                difficulty=args.difficulty
            )
            questions.append(question)
            if not question.get("success"):
                failures += 1
                error_msg = question.get("error", "未知错误")
                print(f"❌ 第 {i+1} 道题目生成失败: {error_msg}")
        if failures and len(questions) == failures:
            print("⚠️ 所有题目均生成失败，请检查日志。")
        elif failures:
            print(f"⚠️ {failures} 道题目生成失败，详见错误信息。")
    else:
        print(f"🎲 随机生成 {args.count} 道题目...")
        questions = generator.generate_question_set(count=args.count)

    print(f"\n📋 生成题目 ({len(questions)}道):")
    for i, question in enumerate(questions, 1):
        if not question.get("success", False):
            print(f"\n❌ 第{i}题生成失败: {question.get('error', '未知错误')}")
            continue

        print(f"\n第{i}题:")
        print(f"题目: {question.get('question', '')}")
        if question.get('options'):
            for option in question['options']:
                print(f"  {option}")
        print(f"答案: {question.get('answer', '')}")
        print(f"解析: {question.get('explanation', '')}")
        print("-" * 40)

def handle_explain_command(args):
    """处理知识讲解命令"""
    print("📚 启动知识点讲解系统...")

    explainer = KnowledgeExplainer(args.data, args.rag_type)
    explainer.initialize()

    print(f"🔍 正在讲解知识点: {args.knowledge_point}")
    result = explainer.explain_knowledge_point(args.knowledge_point)

    if result.get("success"):
        explanation = result["explanation"]
        print(f"\n📖 知识点讲解: {args.knowledge_point}")
        print(f"📝 概念定义: {explanation.get('definition', '')}")
        print(f"⚙️ 核心原理: {explanation.get('principles', '')}")

        if explanation.get('characteristics'):
            print(f"🔧 主要特点:")
            for char in explanation['characteristics']:
                print(f"  • {char}")

        if explanation.get('examples'):
            print(f"💡 实例说明:")
            for example in explanation['examples']:
                print(f"  • {example}")

        if explanation.get('applications'):
            print(f"🎯 应用领域:")
            for app in explanation['applications']:
                print(f"  • {app}")
    else:
        print(f"❌ 生成讲解失败: {result.get('error', '')}")

def handle_eval_command(args):
    """处理评估命令"""
    print("📊 启动系统评估...")

    evaluator = RAGEvaluator()

    # 生成测试问题
    print("🔍 生成测试问题...")
    test_questions = evaluator.generate_test_questions(args.data, args.questions)
    print(f"生成 {len(test_questions)} 个测试问题")

    # 准备RAG系统
    rag_systems = {}
    if args.rag_types in ["llm_agent", "both"]:
        print("🤖 初始化LLM RAG Agent...")
        rag_systems["LLM_RAG_Agent"] = LLMRAGAgent(args.data)
        rag_systems["LLM_RAG_Agent"].initialize()

    if args.rag_types in ["traditional", "both"]:
        print("📚 初始化传统RAG...")
        rag_systems["Traditional_RAG"] = TraditionalRAG(args.data)
        rag_systems["Traditional_RAG"].initialize()

    # 执行比较评估
    if len(rag_systems) > 1:
        print("🆚 执行系统比较...")
        comparison = RAGComparison()
        results = comparison.compare_rag_systems(rag_systems, test_questions)

        print("\n📈 评估结果:")
        print(results.get("ranking", {}).get("best_system", "无法确定最佳系统"))

        # 导出结果
        report = comparison.export_comparison_results()
        with open("evaluation_report.txt", "w", encoding="utf-8") as f:
            f.write(report)
        print("📄 详细报告已保存到: evaluation_report.txt")

    elif len(rag_systems) == 1:
        print("📊 执行单系统评估...")
        system_name, rag_system = list(rag_systems.items())[0]
        results = evaluator.evaluate_rag_system(rag_system, test_questions)

        summary = results.get("summary", {})
        print(f"\n📊 {system_name} 评估结果:")
        print(f"成功率: {summary.get('success_rate', 0):.1f}%")
        print(f"平均响应时间: {summary.get('avg_response_time', 0):.2f}秒")

def handle_web_command(args):
    """处理Web界面命令"""
    print("🌐 启动Web界面...")

    try:
        import streamlit
        import os
        script_path = Path(__file__).parent / "src" / "web" / "app.py"

        if script_path.exists():
            import subprocess
            # 设置环境变量传递数据路径
            env = os.environ.copy()
            env['AUTORAG_DATA_PATH'] = args.data
            
            cmd = [
                sys.executable, "-m", "streamlit", "run", str(script_path),
                "--server.port", str(args.port)
            ]
            subprocess.run(cmd, env=env)
        else:
            print(f"❌ Web界面文件不存在: {script_path}")
            print("请确保已安装streamlit: pip install streamlit")
    except ImportError:
        print("❌ 未安装streamlit，请运行: pip install streamlit")

def handle_store_command(args):
    """处理知识库管理命令"""
    print("📚 知识库管理系统...")

    if args.action == "migrate":
        if not args.processed_data:
            print("❌ 请指定--processed-data参数")
            return

        print(f"🔄 迁移数据从 {args.processed_data} 到知识库...")
        doc_manager = DocumentManager(args.processed_data)
        stats = doc_manager.migrate_from_processed()

        print(f"\n📊 迁移统计:")
        print(f"  总文件数: {stats['total_files']}")
        print(f"  成功迁移: {stats['migrated_files']}")
        print(f"  迁移失败: {stats['failed_files']}")

        if stats["categories"]:
            print(f"  分类统计:")
            for category, count in stats["categories"].items():
                print(f"    {category}: {count}")

    elif args.action == "add":
        if not args.title or not args.content:
            print("❌ 请指定--title和--content参数")
            return

        doc_manager = DocumentManager()
        tags = args.tags.split(",") if args.tags else []

        doc_id = doc_manager.add_custom_document(
            title=args.title,
            content=args.content,
            category=args.category,
            tags=tags
        )

        print(f"✅ 文档添加成功，ID: {doc_id}")

    elif args.action == "search":
        if not args.query:
            print("❌ 请指定--query参数")
            return

        doc_manager = DocumentManager()
        results = doc_manager.search_in_store(args.query, limit=10)

        if results:
            print(f"🔍 找到 {len(results)} 个相关文档:")
            for i, doc in enumerate(results, 1):
                print(f"\n{i}. {doc.get('title', '无标题')}")
                print(f"   类别: {doc.get('category', '未知')}")
                print(f"   标签: {', '.join(doc.get('tags', []))}")
                print(f"   摘要: {doc.get('summary', '')[:100]}...")
        else:
            print("❌ 没有找到相关文档")

    elif args.action == "stats":
        doc_manager = DocumentManager()
        stats = doc_manager.get_store_statistics()

        print("📊 知识库统计信息:")
        print(f"  总文档数: {stats['total_documents']}")
        print(f"  总Token数: {stats['total_tokens']}")
        print(f"  平均Token/文档: {stats['avg_tokens_per_doc']:.1f}")

        if stats.get("categories"):
            print(f"  分类统计:")
            for category, count in stats["categories"].items():
                print(f"    {category}: {count}")

        print(f"  知识库路径: {stats['store_path']}")
        print(f"  最后更新: {stats['last_updated']}")

    elif args.action == "export":
        doc_manager = DocumentManager()
        output_file = args.output or f"knowledge_base_export.json"

        exported_file = doc_manager.knowledge_store.export_knowledge_base(output_file)
        print(f"✅ 知识库导出到: {exported_file}")

    elif args.action == "rebuild":
        doc_manager = DocumentManager()
        print("🔄 重建知识库索引...")
        doc_manager.knowledge_store.rebuild_index()
        print("✅ 知识库索引重建完成")

def handle_docs_command(args):
    """处理store/documents下的原始文件"""
    import json

    print("🚀 开始处理 store/documents 下的原始文件...")
    doc_manager = DocumentManager()
    force_processing = args.force

    total_docs = doc_manager.knowledge_store.kb_index.get("total_documents", 0)
    if total_docs == 0 and not force_processing:
        print("⚠️ 检测到知识库为空，自动切换到强制重新处理模式")
        force_processing = True

    if force_processing:
        print("♻️ 正在清空处理缓存以重新构建知识库...")
        doc_manager.processing_cache.clear_cache()

    stats = doc_manager.process_and_migrate_documents(max_workers=args.max_workers)

    if not stats:
        print("⚠️ 未收到处理结果，请查看日志。")
        return

    if stats.get("error"):
        print(f"❌ 处理失败: {stats['error']}")
        return

    processed = stats.get("processed_files", 0)
    skipped = stats.get("skipped_files", 0)
    failed = stats.get("failed_files", 0)
    total = stats.get("total_files", processed + skipped + failed)

    print(f"✅ 文档处理完成: 共{total}个文件，新增处理{processed}个，跳过{skipped}个，失败{failed}个")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

def handle_config_command(args):
    """处理配置命令"""
    if args.show:
        print("⚙️ 当前配置:")
        config = get_config()
        import json
        print(json.dumps(config, ensure_ascii=False, indent=2))

    if args.check:
        print("🔍 检查配置...")
        load_env_config()
        env_config = load_env_config()

        print("✅ 环境变量检查:")
        for key, value in env_config.items():
            if value:
                print(f"  ✅ {key}: 已配置")
            else:
                print(f"  ❌ {key}: 未配置")

if __name__ == "__main__":
    main()
