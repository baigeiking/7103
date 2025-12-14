"""
Streamlit Web应用界面
"""

import streamlit as st
import sys
import os
from pathlib import Path

# 设置标准输出编码为utf-8，解决Windows下 emoji 输出报错问题
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import get_config, load_env_config
from src.apps import IntelligentQA, QuestionGenerator, KnowledgeExplainer
from src.evaluation import RAGEvaluator, RAGComparison
from src.store import DocumentManager, StoreRAG

# 从环境变量获取数据路径，默认使用store/documents
DEFAULT_DATA_PATH = os.environ.get('AUTORAG_DATA_PATH', './store/documents')

# 页面配置
st.set_page_config(
    page_title="智能学习系统",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-message {
        color: #00a86b;
        font-weight: bold;
    }
    .error-message {
        color: #ff6b6b;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """初始化会话状态"""
    if "qa_system" not in st.session_state:
        st.session_state.qa_system = None
    if "question_generator" not in st.session_state:
        st.session_state.question_generator = None
    if "knowledge_explainer" not in st.session_state:
        st.session_state.knowledge_explainer = None
    if "data_path" not in st.session_state:
        st.session_state.data_path = DEFAULT_DATA_PATH
    if "rag_type" not in st.session_state:
        st.session_state.rag_type = "llm_agent"
    if "use_store" not in st.session_state:
        st.session_state.use_store = False
    if "store_path" not in st.session_state:
        st.session_state.store_path = ""
    if "initialized" not in st.session_state:
        st.session_state.initialized = False
    if "parallel_workers" not in st.session_state:
        # 默认使用 CPU 核心数
        import multiprocessing
        st.session_state.parallel_workers = max(2, multiprocessing.cpu_count())

def sidebar():
    """侧边栏配置"""
    st.sidebar.title("⚙️ 系统配置")

    # 数据路径配置
    data_path = st.sidebar.text_input(
        "数据目录路径",
        value=st.session_state.data_path,
        help="包含处理后数据的目录路径"
    )

    if data_path != st.session_state.data_path:
        st.session_state.data_path = data_path
        st.session_state.initialized = False  # 重置初始化状态

    # RAG类型选择
    rag_type = st.sidebar.selectbox(
        "RAG系统类型",
        ["llm_agent", "traditional"],
        format_func=lambda x: "LLM RAG Agent" if x == "llm_agent" else "传统向量RAG",
        index=0 if st.session_state.rag_type == "llm_agent" else 1
    )

    if rag_type != st.session_state.rag_type:
        st.session_state.rag_type = rag_type
        st.session_state.initialized = False

    # 数据源选择
    st.sidebar.markdown("---")
    st.sidebar.subheader("📚 数据源选择")
    use_store = st.sidebar.checkbox("使用知识库存储", value=st.session_state.use_store,
                                   help="使用结构化的知识库作为数据源")

    if use_store != st.session_state.use_store:
        st.session_state.use_store = use_store
        st.session_state.initialized = False

    if use_store:
        st.sidebar.info("💡 知识库存储模式下无需指定数据路径")
    else:
        st.sidebar.info("📁 传统模式下需要指定processed数据路径")

    # 并行处理配置
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚡ 并行处理设置")
    import multiprocessing
    cpu_count = multiprocessing.cpu_count()
    parallel_workers = st.sidebar.slider(
        "并行处理线程数",
        min_value=1,
        max_value=min(16, cpu_count * 2),
        value=st.session_state.parallel_workers,
        help=f"同时处理多个文件的线程数（CPU核心数: {cpu_count}）"
    )
    if parallel_workers != st.session_state.parallel_workers:
        st.session_state.parallel_workers = parallel_workers
    
    st.sidebar.info(f"⚡ 当前设置: {parallel_workers}个线程并行处理")

    # 初始化按钮
    if st.sidebar.button("🚀 初始化系统", type="primary"):
        if not st.session_state.data_path and not st.session_state.use_store:
            st.sidebar.error("请输入数据路径或启用知识库存储")
            return

        try:
            initialize_systems()
            st.sidebar.success("✅ 系统初始化成功")
        except Exception as e:
            st.sidebar.error(f"❌ 初始化失败: {str(e)}")

    # 系统状态
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 系统状态")

    if st.session_state.initialized:
        st.sidebar.success("✅ 系统已初始化")
    else:
        st.sidebar.warning("⚠️ 系统未初始化")

    if st.session_state.data_path:
        st.sidebar.info(f"📁 数据路径: {st.session_state.data_path}")
        st.sidebar.info(f"🤖 RAG类型: {st.session_state.rag_type}")

def initialize_systems():
    """初始化系统组件"""
    import traceback
    
    data_path = st.session_state.data_path
    rag_type = st.session_state.rag_type
    use_store = st.session_state.use_store

    # 自动使用知识库模式
    use_store = True
    st.session_state.use_store = True
    
    # 第一步：自动处理store/documents下的文档
    st.info("📄 正在处理store/documents下的文档...")
    print("\n" + "="*80)
    print("🚀 开始处理store/documents下的文档...")
    print("="*80)

    doc_manager = DocumentManager()
    
    # 获取并行处理线程数
    max_workers = st.session_state.get('parallel_workers', None)
    
    # 显示并行处理信息
    if max_workers and max_workers > 1:
        st.info(f"⚡ 启用并行处理模式：{max_workers} 个线程同时处理文件")
    
    # 创建进度显示
    processing_progress = st.progress(0)
    processing_status = st.empty()
    file_progress_placeholder = st.empty()  # 用于显示所有文件进度的占位符

    # 定义进度回调函数（简化版，只显示总体进度）
    def processing_callback(status, progress, file_details=None):
        try:
            # 打印调试信息
            print(f"[回调] 进度: {progress:.2%} - {status}")
            
            # 更新总体进度条
            processing_progress.progress(min(progress, 1.0))
            processing_status.text(f"📄 {status}")
            
            # 显示简单的进度信息
            file_progress_placeholder.info(
                f"💡 详细进度请查看控制台输出（使用 tqdm 显示）\n\n"
                f"📊 当前进度：{int(progress * 100)}%\n"
                f"🔄 {status}"
            )
        except Exception as e:
            # 在多线程环境中，Streamlit 可能抛出异常
            print(f"[回调异常] {type(e).__name__}: {e}")

    try:
        # 处理并迁移文档到知识库，传递进度回调和并行线程数
        process_stats = doc_manager.process_and_migrate_documents(
            progress_callback=processing_callback,
            max_workers=max_workers
        )
        if process_stats is None:
             process_stats = {"error": "文档处理返回了空结果"}

        processing_progress.progress(1.0)

        if "error" in process_stats:
            error_msg = f"⚠️ {process_stats['error']}"
            st.warning(error_msg)
            processing_status.text(error_msg)
            print(f"\n❌ 错误: {error_msg}")
        else:
            # 构建更详细的成功消息
            skipped = process_stats.get('skipped_files', 0)
            processed = process_stats.get('processed_files', 0)
            failed = process_stats.get('failed_files', 0)
            total = process_stats.get('total_files', 0)

            if skipped > 0:
                success_msg = f"✅ 文档检查完成: 共{total}个文件，新增处理{processed}个，跳过{skipped}个已缓存文件"
            else:
                success_msg = f"✅ 文档处理完成: 共{total}个文件，成功{processed}个"

            if failed > 0:
                success_msg += f"，失败{failed}个"

            st.success(success_msg)
            processing_status.text(success_msg)
            print(f"\n{success_msg}")

            # 显示缓存统计
            if process_stats.get('cache_stats'):
                cache_stats = process_stats['cache_stats']
                st.markdown("#### 📋 缓存统计")
                cache_col1, cache_col2, cache_col3 = st.columns(3)
                with cache_col1:
                    st.metric("🔄 已处理", cache_stats.get('total_processed', 0))
                with cache_col2:
                    st.metric("❌ 失败", cache_stats.get('total_failed', 0))
                with cache_col3:
                    cache_categories = cache_stats.get('categories', {})
                    cached_total = sum(cache_categories.values())
                    st.metric("📁 缓存文件", cached_total)

            if failed > 0:
                warning_msg = f"⚠️ {failed}个文件处理失败"
                st.warning(warning_msg)
                print(f"\n{warning_msg}")

            # 显示详细分类统计
            if process_stats.get('categories'):
                st.markdown("#### 📊 分类统计")
                col1, col2, col3 = st.columns(3)
                with col1:
                    if process_stats['categories'].get('ppt', 0) > 0:
                        st.metric("📊 PPT课件", process_stats['categories']['ppt'])
                with col2:
                    if process_stats['categories'].get('exam', 0) > 0:
                        st.metric("📝 试卷题目", process_stats['categories']['exam'])
                with col3:
                    if process_stats['categories'].get('ebook', 0) > 0:
                        st.metric("📚 电子书", process_stats['categories']['ebook'])
    except Exception as e:
        error_msg = f"⚠️ 文档处理出现问题: {str(e)}"
        st.warning(error_msg)
        processing_status.text(error_msg)
        processing_progress.progress(0.0)
        print(f"\n❌ 文档处理异常:")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {str(e)}")
        print(f"\n完整堆栈跟踪:")
        traceback.print_exc()
    
    # 第二步：初始化RAG系统
    st.info("🤖 正在初始化RAG系统...")
    print("\n" + "="*80)
    print("🤖 开始初始化RAG系统...")
    print("="*80)
    
    try:
        # 直接使用StoreRAG，不需要通过应用层
        store_rag = StoreRAG()
        store_rag.initialize()
        print("✅ StoreRAG系统初始化完成")
        
        # 创建应用层对象，使用空字符串作为data_path（因为使用StoreRAG）
        st.session_state.qa_system = IntelligentQA("", rag_type)
        st.session_state.qa_system.rag_system = store_rag
        print("✅ 智能问答系统初始化完成")

        st.session_state.question_generator = QuestionGenerator("", rag_type)
        st.session_state.question_generator.rag_system = store_rag
        print("✅ 智能出题系统初始化完成")

        st.session_state.knowledge_explainer = KnowledgeExplainer("", rag_type)
        st.session_state.knowledge_explainer.rag_system = store_rag
        print("✅ 知识讲解系统初始化完成")

        st.session_state.initialized = True
        print("\n" + "="*80)
        print("🎉 所有系统初始化完成！")
        print("="*80 + "\n")
        
    except Exception as e:
        error_msg = f"❌ RAG系统初始化失败: {str(e)}"
        st.error(error_msg)
        print(f"\n{error_msg}")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {str(e)}")
        print(f"\n完整堆栈跟踪:")
        traceback.print_exc()
        raise

def home_page():
    """主页"""
    st.markdown('<h1 class="main-header">🎓 智能学习系统</h1>', unsafe_allow_html=True)

    # 系统介绍
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 智能问答</h3>
            <p>基于RAG技术的智能问答系统，能够准确回答各种学习问题。</p>
            <ul>
                <li>智能检索相关资料</li>
                <li>生成准确答案</li>
                <li>支持对话上下文</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>📝 智能出题</h3>
            <p>根据知识点智能生成练习题目，支持多种题型和难度。</p>
            <ul>
                <li>按知识点出题</li>
                <li>多种题型支持</li>
                <li>详细答案解析</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>📚 知识讲解</h3>
            <p>对各种知识点进行深入讲解，帮助理解复杂概念。</p>
            <ul>
                <li>概念定义</li>
                <li>原理解释</li>
                <li>应用实例</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # 系统特性
    st.markdown("---")
    st.subheader("🌟 系统特性")

    feature_col1, feature_col2 = st.columns(2)

    with feature_col1:
        st.markdown("""
        **🔧 技术特点**
        - 基于RAG技术的智能检索
        - 支持多种文档格式（PPT、PDF、EPUB）
        - 两种RAG方案可选（LLM Agent / 传统向量）
        - 智能数据预处理和标注
        """)

    with feature_col2:
        st.markdown("""
        **📊 支持内容**
        - 课程PPT内容解析
        - 试卷题目和答案
        - 电子书内容提取
        - 知识点标签和总结
        """)

def qa_page():
    """问答页面"""
    st.header("🤖 智能问答")

    if not st.session_state.initialized:
        st.warning("⚠️ 请先在侧边栏初始化系统")
        return

    qa_system = st.session_state.qa_system

    # 对话历史
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []

    # 问题输入
    col1, col2 = st.columns([4, 1])

    with col1:
        question = st.text_input(
            "请输入您的问题:",
            placeholder="例如：什么是机器学习？",
            key="qa_question"
        )

    with col2:
        ask_button = st.button("🔍 提问", type="primary")

    # 选项
    col1, col2, col3 = st.columns(3)

    with col1:
        include_context = st.checkbox("包含对话上下文", value=True)
    with col2:
        clear_history = st.button("🗑️ 清空历史")
    with col3:
        show_stats = st.button("📊 统计信息")

    # 清空历史
    if clear_history:
        st.session_state.qa_history = []
        qa_system.clear_history()
        st.success("✅ 对话历史已清空")

    # 显示统计信息
    if show_stats:
        stats = qa_system.get_system_stats()
        st.json(stats)

    # 处理提问
    if ask_button and question:
        with st.spinner("🔍 正在搜索答案..."):
            result = qa_system.ask_question(question, include_context=include_context)

        # 添加到历史
        st.session_state.qa_history.append({
            "question": question,
            "answer": result.get("answer", ""),
            "success": result.get("success", False),
            "retrieved_count": result.get("retrieved_count", 0)
        })

        # 显示答案
        if result.get("success"):
            st.success("✅ 回答生成成功")
            st.markdown("### 📝 答案")
            st.write(result.get("answer", ""))

            # 显示检索信息
            if result.get("retrieved_count", 0) > 0:
                with st.expander(f"📚 参考资料 ({result['retrieved_count']}个)"):
                    for doc in result.get("retrieved_docs", []):
                        st.markdown(f"**{doc.get('index', '')}**")
                        st.write(doc.get("content", "")[:200] + "...")
                        st.markdown("---")
        else:
            st.error(f"❌ {result.get('error', '回答生成失败')}")

    # 显示对话历史
    if st.session_state.qa_history:
        st.markdown("---")
        st.subheader("💬 对话历史")

        for i, exchange in enumerate(reversed(st.session_state.qa_history[-5:]), 1):
            with st.expander(f"Q{i}: {exchange['question'][:50]}..."):
                st.markdown(f"**问题:** {exchange['question']}")
                st.markdown(f"**答案:** {exchange['answer']}")
                if exchange.get('success'):
                    st.success("✅ 成功")
                else:
                    st.error("❌ 失败")

def question_page():
    """出题页面"""
    st.header("📝 智能出题")

    if not st.session_state.initialized:
        st.warning("⚠️ 请先在侧边栏初始化系统")
        return

    generator = st.session_state.question_generator

    # 出题配置
    col1, col2 = st.columns(2)

    with col1:
        question_type = st.selectbox(
            "题型",
            ["选择", "填空", "简答", "分析"],
            help="选择要生成的题型"
        )

        difficulty = st.selectbox(
            "难度",
            ["简单", "中等", "困难"],
            help="选择题目难度"
        )

    with col2:
        generation_mode = st.selectbox(
            "生成模式",
            ["随机生成", "指定知识点"],
            help="选择题目生成方式"
        )

        if generation_mode == "指定知识点":
            col1, col2 = st.columns([2, 1])

            with col1:
                knowledge_point = st.text_input(
                    "知识点",
                    placeholder="例如：机器学习、神经网络",
                    help="输入要考查的知识点，或从右侧选择现有知识点"
                )

            with col2:
                # 从知识库获取可用知识点
                if st.button("📚 获取知识点", help="从知识库中提取现有知识点"):
                    with st.spinner("正在从知识库提取知识点..."):
                        try:
                            available_knowledge_points = generator._get_available_tags()
                            if available_knowledge_points:
                                st.session_state.available_knowledge_points = available_knowledge_points[:50]  # 限制显示数量
                                st.success(f"✅ 找到 {len(available_knowledge_points)} 个知识点")
                            else:
                                st.warning("⚠️ 知识库暂无可用知��点")
                        except Exception as e:
                            st.error(f"❌ 获取知识点失败: {str(e)}")

                # 显示选择器
                if "available_knowledge_points" in st.session_state and st.session_state.available_knowledge_points:
                    selected_point = st.selectbox(
                        "或选择现有知识点",
                        [""] + st.session_state.available_knowledge_points,
                        help="从知识库中提取的知识点列表"
                    )

                    if selected_point and not knowledge_point:
                        knowledge_point = selected_point
        else:
            knowledge_point = None

        count = st.number_input(
            "题目数量",
            min_value=1,
            max_value=20,
            value=5,
            help="生成题目的数量"
        )

        # 添加具体要求输入框
        st.markdown("**📝 题目具体要求**")

        # 初始化session state
        if "custom_requirements" not in st.session_state:
            st.session_state.custom_requirements = ""

        custom_requirements = st.text_area(
            "详细描述您的题目要求",
            value=st.session_state.custom_requirements,
            placeholder="例如：\n- 重点考查算法的实际应用场景\n- 题目要结合实际案例\n- 难度适中但有挑战性\n- 选项要具有迷惑性\n- 解析要详细说明解题思路",
            help="详细描述您对生成题目的具体要求，这将帮助系统更准确地生成符合您需求的题目",
            height=120
        )

        # 预设要求模板
        with st.expander("📋 快速选择要求模板", expanded=False):
            col1, col2 = st.columns(2)

            with col1:
                if st.button("🎯 基础概念考查", help="重点考查基本概念和定义"):
                    st.session_state.custom_requirements = "重点考查基本概念、定义和核心原理，题目应清晰明了，适合初学者掌握基础知识。"
                    st.rerun()

                if st.button("🔧 实际应用", help="结合实际应用场景"):
                    st.session_state.custom_requirements = "结合实际应用场景和工程实践，题目要体现理论在现实中的应用，最好有具体的案例背景。"
                    st.rerun()

                if st.button("🧮 计算能力", help="重点考查计算和推导能力"):
                    st.session_state.custom_requirements = "重点考查计算能力和数学推导，题目需要详细的计算步骤和过程，答案要准确。"
                    st.rerun()

            with col2:
                if st.button("🔍 分析比较", help="考查分析和比较能力"):
                    st.session_state.custom_requirements = "重点考查分析比较和辨析能力，题目可以包含多个概念的对比，需要有深入的逻辑推理。"
                    st.rerun()

                if st.button("💡 创新思维", help="考查创新和思维拓展"):
                    st.session_state.custom_requirements = "重点考查创新思维和问题解决能力，题目可以设置一些开放性的场景，鼓励多角度思考。"
                    st.rerun()

                if st.button("📊 综合能力", help="考查综合运用能力"):
                    st.session_state.custom_requirements = "综合考查多个知识点的运用能力，题目要有一定的复杂度，需要整合多个概念来解决。"
                    st.rerun()

        # Exam风格选项
        st.markdown("**🎓 题目风格选项**")
        use_exam_style = st.checkbox(
            "📋 启用Exam风格模仿",
            value=True,
            help="如果知识库中有exam类别的题目，系统会分析并模仿其格式和风格来生成新题目"
        )

    # 生成按钮
    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        generate_button = st.button("🎯 生成题目", type="primary")

    with col2:
        export_button = st.button("📄 导出题目")

    with col3:
        stats_button = st.button("📊 生成统计")

    # 显示统计信息
    if stats_button:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 出题统计")
            generation_stats = generator.get_generation_stats()
            st.json(generation_stats)

        with col2:
            st.subheader("📚 知识库统计")
            try:
                # 获取知识库统计信息
                if hasattr(generator.rag_system, 'get_knowledge_base_stats'):
                    kb_stats = generator.rag_system.get_knowledge_base_stats()

                    # 显示关键指标
                    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

                    with metric_col1:
                        st.metric("总文档数", kb_stats.get('total_documents', 0))

                    with metric_col2:
                        st.metric("总Token数", f"{kb_stats.get('total_tokens', 0):,}")

                    with metric_col3:
                        avg_tokens = kb_stats.get('avg_tokens_per_doc', 0)
                        st.metric("平均Token", f"{avg_tokens:.0f}")

                    with metric_col4:
                        categories = kb_stats.get('categories', {})
                        st.metric("分类数", len(categories))

                    # 显示分类统计
                    if categories:
                        st.markdown("**📁 分类分布:**")
                        for category, count in categories.items():
                            st.write(f"- {category}: {count}个文档")

                    # 显示向量库状态
                    if kb_stats.get('vector_db_initialized'):
                        st.success("✅ 向量数据库已初始化")
                        vector_type = kb_stats.get('vector_store_type', 'unknown')
                        st.info(f"向量库类型: {vector_type}")
                    else:
                        st.warning("⚠️ 向量数据库未初始化")

                else:
                    st.info("知识库统计信息不可用")

            except Exception as e:
                st.error(f"❌ 获取知识库统计失败: {str(e)}")

    # 生成题目
    if generate_button:
        # 创建进度显示区域
        overall_progress = st.progress(0)
        overall_status = st.empty()
        current_status = st.empty()
        detail_info = st.empty()

        # 题目显示容器
        questions_container = st.container()

        # 初始化题目计数与展示列表
        questions_generated = 0
        questions_failed = 0
        displayed_questions = []

        try:
            overall_status.text(f"🎯 开始生成 {count} 道题目...")

            # 构建配置信息显示
            config_info = f"知识点: {knowledge_point or '随机'} | 难度: {difficulty} | 题型: {question_type}"
            if custom_requirements.strip():
                config_info += f" | 有具体要求"
                st.info(f"📋 您的要求: {custom_requirements.strip()}")

            detail_info.info(f"整体配置 | {config_info}")

            # 创建一个占位符用于显示生成的题目
            generated_questions_placeholder = st.empty()

            for i in range(count):
                # 计算整体进度
                base_progress = i / count
                current_question_progress = (i + 1) / count

                def progress_callback(status, step_progress):
                    """进度回调函数"""
                    # 计算总体进度（题目进度 + 当前步骤进度）
                    total_progress = base_progress + (step_progress / count)
                    total_progress = min(total_progress, 1.0)

                    overall_progress.progress(total_progress)
                    current_status.text(f"📝 第 {i+1}/{count} 题 - {status}")

                    # 更新详细信息
                    if knowledge_point:
                        detail_info.info(f"第 {i+1} 题 | 知识点: {knowledge_point} | 难度: {difficulty} | 题型: {question_type}")
                    else:
                        detail_info.info(f"第 {i+1} 题 | 随机生成 | 难度: {difficulty} | 题型: {question_type}")

                # 生成单道题目，传递具体要求
                if knowledge_point:
                    question = generator.generate_question(
                        knowledge_point=knowledge_point,
                        difficulty=difficulty,
                        question_type=question_type,
                        progress_callback=progress_callback,
                        custom_requirements=custom_requirements.strip() if custom_requirements else None
                    )
                else:
                    question = generator.generate_question(
                        difficulty=difficulty,
                        question_type=question_type,
                        progress_callback=progress_callback,
                        custom_requirements=custom_requirements.strip() if custom_requirements else None
                    )

                # 记录并展示
                displayed_questions.append({
                    "index": i + 1,
                    "question": question,
                    "success": question.get("success", False),
                    "meta": {
                        "difficulty": question.get("difficulty", difficulty),
                        "question_type": question.get("question_type", question_type),
                        "knowledge_points": question.get("knowledge_points", knowledge_point or "随机"),
                    }
                })

                if question.get("success"):
                    questions_generated += 1
                    overall_status.text(f"✅ 第 {i+1} 道题目生成完成")
                else:
                    questions_failed += 1
                    overall_status.text(f"❌ 第 {i+1} 道题目生成失败: {question.get('error', '未知错误')}")

                # 重新渲染全部题目
                with generated_questions_placeholder.container():
                    for item in displayed_questions:
                        idx = item["index"]
                        q_data = item["question"]
                        st.markdown("---")
                        if item["success"]:
                            st.markdown(f"### 🎯 第 {idx} 题")
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                st.markdown(f"**题目:** {q_data.get('question', '')}")
                            with col2:
                                diff_val = q_data.get('difficulty', '中等')
                                diff_color = {
                                    '简单': '🟢',
                                    '中等': '🟡',
                                    '困难': '🔴'
                                }.get(diff_val, '⚪')
                                st.markdown(f"**难度:** {diff_color} {diff_val}")

                            if q_data.get('options'):
                                st.markdown("**选项:**")
                                for option in q_data['options']:
                                    st.write(f"  {option}")

                            with st.expander("📝 查看答案和解析", expanded=False):
                                st.markdown(f"**答案:** {q_data.get('answer', '')}")
                                st.markdown(f"**解析:** {q_data.get('explanation', '')}")

                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.markdown(f"**知识点:** {q_data.get('knowledge_points', '')}")
                            with col2:
                                st.markdown(f"**题型:** {q_data.get('question_type', '')}")
                            with col3:
                                st.markdown(f"**生成方式:** {q_data.get('generation_method', '未知')}")

                            if q_data.get('knowledge_sources'):
                                st.markdown("**📚 知识来源:**")
                                for source in q_data['knowledge_sources']:
                                    if source:
                                        st.write(f"  📄 {source}")
                            elif q_data.get('retrieved_docs_count', 0) > 0:
                                st.info(f"🔍 基于知识库中 {q_data.get('retrieved_docs_count')} 份相关资料生成")

                            if q_data.get('custom_requirements_applied') == 'True':
                                st.success("✅ 已应用您的具体要求生成此题目")
                            elif custom_requirements and custom_requirements.strip():
                                st.info("📝 此题目尝试根据您的具体要求生成")

                            if q_data.get('exam_style_applied') == 'True':
                                st.info("📋 此题目参考了exam库中的题目格式和风格")
                            else:
                                st.info("📋 此题目按照标准教育格式生成")
                        else:
                            st.error(f"❌ 第 {idx} 道题目生成失败: {q_data.get('error', '未知错误')}")

                # 更新总体进度
                overall_progress.progress(current_question_progress)

            # 完成所有题目生成
            overall_progress.progress(1.0)
            overall_status.text(f"🎉 题目生成完成！成功 {questions_generated}/{count} 道")
            current_status.text("✅ 所有题目生成完成")
            detail_info.success(f"✅ 成功生成 {questions_generated} 道题目 | 失败 {questions_failed} 道")

        except Exception as e:
            overall_progress.progress(0.0)
            overall_status.text("❌ 生成过程出错")
            current_status.text(f"错误信息")
            detail_info.error(f"错误详情: {str(e)}")

        if questions_generated == 0:
            st.error("❌ 没有成功生成任何题目")

    # 导出功能
    if export_button:
        try:
            export_format = st.selectbox("导出格式", ["txt", "json"])
            if st.button("确认导出"):
                if export_format == "txt":
                    content = generator.export_questions("txt")
                    st.download_button(
                        label="下载题目 (txt)",
                        data=content,
                        file_name="generated_questions.txt",
                        mime="text/plain"
                    )
                else:  # json format
                    import glob
                    from pathlib import Path

                    # 导出JSON文件（同时保存到exports目录）
                    content = generator.export_questions("json")

                    # 查找最新的导出文件
                    exports_dir = Path("exports/questions")
                    if exports_dir.exists():
                        json_files = list(exports_dir.glob("questions_export_*.json"))
                        if json_files:
                            # 获取最新的文件
                            latest_file = max(json_files, key=lambda x: x.stat().st_mtime)

                            # 读取文件内容用于下载
                            with open(latest_file, 'r', encoding='utf-8') as f:
                                download_content = f.read()

                            st.success(f"✅ 题目已导出到: {latest_file}")
                            st.download_button(
                                label=f"下载题目 (json)",
                                data=download_content,
                                file_name=latest_file.name,
                                mime="application/json"
                            )
                        else:
                            st.error("❌ 未找到导出的JSON文件")
                    else:
                        st.error("❌ 导出目录不存在")

        except Exception as e:
            st.error(f"❌ 导出失败: {str(e)}")

def explain_page():
    """知识讲解页面"""
    st.header("📚 知识点讲解")

    if not st.session_state.initialized:
        st.warning("⚠️ 请先在侧边栏初始化系统")
        return

    explainer = st.session_state.knowledge_explainer

    # 讲解配置
    col1, col2 = st.columns(2)

    with col1:
        knowledge_point = st.text_input(
            "知识点",
            placeholder="例如：深度学习、卷积神经网络",
            help="输入要讲解的知识点"
        )

        depth = st.selectbox(
            "讲解深度",
            ["basic", "standard", "comprehensive"],
            format_func=lambda x: {
                "basic": "基础",
                "standard": "标准",
                "comprehensive": "全面"
            }[x],
            help="选择讲解的详细程度"
        )

    with col2:
        include_examples = st.checkbox("包含实例", value=True)
        include_applications = st.checkbox("包含应用", value=True)

    # 按钮
    col1, col2, col3 = st.columns(3)

    with col1:
        explain_button = st.button("📖 开始讲解", type="primary")

    with col2:
        compare_button = st.button("🆚 概念比较")

    with col3:
        export_button = st.button("📄 导出讲解")

    # 讲解知识点
    if explain_button and knowledge_point:
        with st.spinner("📖 正在生成讲解..."):
            result = explainer.explain_knowledge_point(
                knowledge_point,
                depth=depth,
                include_examples=include_examples,
                include_applications=include_applications
            )

        if result.get("success"):
            explanation = result["explanation"]
            st.success(f"✅ 成功生成 '{knowledge_point}' 的讲解")

            # 显示讲解内容
            st.markdown(f"## 📚 {knowledge_point} 知识讲解")

            # 概念定义
            if explanation.get("definition"):
                with st.expander("📝 概念定义", expanded=True):
                    st.write(explanation["definition"])

            # 核心原理
            if explanation.get("principles"):
                with st.expander("⚙️ 核心原理", expanded=True):
                    st.write(explanation["principles"])

            # 主要特点
            if explanation.get("characteristics"):
                with st.expander("🔧 主要特点"):
                    for char in explanation["characteristics"]:
                        st.write(f"• {char}")

            # 实例说明
            if explanation.get("examples"):
                with st.expander("💡 实例说明"):
                    for example in explanation["examples"]:
                        st.write(f"• {example}")

            # 应用领域
            if explanation.get("applications"):
                with st.expander("🎯 应用领域"):
                    for app in explanation["applications"]:
                        st.write(f"• {app}")

            # 学习建议
            if explanation.get("learning_tips"):
                with st.expander("💡 学习建议"):
                    st.write(explanation["learning_tips"])

            # 相关概念
            if explanation.get("related_concepts"):
                with st.expander("🔗 相关概念"):
                    for concept in explanation["related_concepts"]:
                        st.write(f"• {concept}")
        else:
            st.error(f"❌ 讲解生成失败: {result.get('error', '')}")

    # 概念比较
    if compare_button:
        st.markdown("### 🆚 概念比较")
        col1, col2 = st.columns(2)

        with col1:
            concept1 = st.text_input("概念1", placeholder="输入第一个概念")

        with col2:
            concept2 = st.text_input("概念2", placeholder="输入第二个概念")

        if st.button("开始比较"):
            if concept1 and concept2:
                with st.spinner("🆚 正在比较概念..."):
                    comparison = explainer.compare_concepts(concept1, concept2)

                if comparison.get("success"):
                    st.markdown(f"## 🆚 {concept1} vs {comparison.get('concept2', concept2)}")

                    if comparison.get("definition_comparison"):
                        st.markdown("### 📝 定义比较")
                        st.write(comparison["definition_comparison"])

                    if comparison.get("key_differences"):
                        st.markdown("### 🔍 主要区别")
                        for diff in comparison["key_differences"]:
                            st.write(f"• {diff}")

                    if comparison.get("similarities"):
                        st.markdown("### 🔗 相似之处")
                        for sim in comparison["similarities"]:
                            st.write(f"• {sim}")

                    if comparison.get("relationship"):
                        st.markdown("### 🤝 概念关系")
                        st.write(comparison["relationship"])

                    if comparison.get("comparison_summary"):
                        st.markdown("### 📊 比较总结")
                        st.write(comparison["comparison_summary"])
                else:
                    st.error(f"❌ 概念比较失败: {comparison.get('error', '')}")
            else:
                st.warning("⚠️ 请输入两个概念进行比较")

    # 导出功能
    if export_button and knowledge_point:
        try:
            export_format = st.selectbox("导出格式", ["txt", "json"])
            if st.button("确认导出"):
                content = explainer.export_explanation(knowledge_point, export_format)
                st.download_button(
                    label=f"下载讲解 ({export_format})",
                    data=content,
                    file_name=f"{knowledge_point}_explanation.{export_format}",
                    mime="text/plain"
                )
        except Exception as e:
            st.error(f"❌ 导出失败: {str(e)}")

def evaluation_page():
    """评估页面"""
    st.header("📊 系统评估")

    if not st.session_state.initialized:
        st.warning("⚠️ 请先在侧边栏初始化系统")
        return

    # 评估配置
    col1, col2 = st.columns(2)

    with col1:
        eval_type = st.selectbox(
            "评估类型",
            ["单系统评估", "系统比较"],
            help="选择评估方式"
        )

        rag_types = st.multiselect(
            "选择RAG系统",
            ["llm_agent", "traditional"],
            format_func=lambda x: "LLM RAG Agent" if x == "llm_agent" else "传统向量RAG",
            default=["llm_agent", "traditional"] if eval_type == "系统比较" else ["llm_agent"]
        )

    with col2:
        question_count = st.number_input(
            "测试问题数量",
            min_value=5,
            max_value=50,
            value=20,
            help="生成测试问题的数量"
        )

    # 评估按钮
    if st.button("🚀 开始评估", type="primary"):
        if not rag_types:
            st.error("❌ 请选择至少一个RAG系统")
            return

        data_path = st.session_state.data_path

        try:
            with st.spinner("📊 正在进行系统评估..."):
                evaluator = RAGEvaluator()
                test_questions = evaluator.generate_test_questions(data_path, question_count)

                if eval_type == "系统比较" and len(rag_types) > 1:
                    # 系统比较评估
                    from src.rag import LLMRAGAgent, TraditionalRAG

                    rag_systems = {}
                    for rag_type in rag_types:
                        if rag_type == "llm_agent":
                            rag_systems["LLM_RAG_Agent"] = LLMRAGAgent(data_path)
                        else:
                            rag_systems["Traditional_RAG"] = TraditionalRAG(data_path)
                        rag_systems[list(rag_systems.keys())[-1]].initialize()

                    comparison = RAGComparison()
                    results = comparison.compare_rag_systems(rag_systems, test_questions)

                    # 显示比较结果
                    st.success("✅ 系统比较评估完成")

                    # 显示排名
                    ranking = results.get("ranking", {})
                    if ranking.get("overall_ranking"):
                        st.markdown("### 🏆 综合排名")
                        for i, item in enumerate(ranking["overall_ranking"], 1):
                            system = item["system"]
                            score = item["score"]
                            st.write(f"{i}. **{system}**: {score:.3f}")

                    # 显示详细指标
                    comparison_metrics = results.get("comparison_metrics", {})
                    if comparison_metrics:
                        st.markdown("### 📊 性能对比")
                        import pandas as pd
                        df = pd.DataFrame(comparison_metrics).T
                        st.dataframe(df)

                    # 导出结果
                    report = comparison.export_comparison_results()
                    st.download_button(
                        label="📄 下载评估报告",
                        data=report,
                        file_name="rag_comparison_report.txt",
                        mime="text/plain"
                    )

                else:
                    # 单系统评估
                    from src.rag import LLMRAGAgent, TraditionalRAG

                    rag_type = rag_types[0]
                    if rag_type == "llm_agent":
                        rag_system = LLMRAGAgent(data_path)
                        system_name = "LLM_RAG_Agent"
                    else:
                        rag_system = TraditionalRAG(data_path)
                        system_name = "Traditional_RAG"

                    rag_system.initialize()

                    eval_results = evaluator.evaluate_rag_system(rag_system, test_questions, system_name)

                    # 显示评估结果
                    st.success(f"✅ {system_name} 评估完成")

                    summary = eval_results.get("summary", {})
                    metrics = eval_results.get("metrics", {})

                    # 显示关键指标
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("成功率", f"{summary.get('success_rate', 0):.1f}%")

                    with col2:
                        st.metric("平均响应时间", f"{summary.get('avg_response_time', 0):.2f}s")

                    with col3:
                        st.metric("检索F1", f"{metrics.get('avg_retrieval_f1', 0):.3f}")

                    with col4:
                        st.metric("答案准确性", f"{metrics.get('avg_answer_accuracy', 0):.3f}")

                    # 详细结果表格
                    if eval_results.get("detailed_results"):
                        st.markdown("### 📋 详细结果")
                        import pandas as pd
                        df = pd.DataFrame(eval_results["detailed_results"])
                        st.dataframe(df)

        except Exception as e:
            st.error(f"❌ 评估失败: {str(e)}")

def knowledge_base_page():
    """知识库管理页面"""
    st.header("📚 知识库管理")
    
    doc_manager = DocumentManager()
    
    # 功能选项卡
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 统计信息", "🔍 搜索文档", "➕ 添加文档", "⚙️ 管理操作", "📋 缓存管理"])
    
    with tab1:
        st.subheader("📊 知识库统计")
        
        if st.button("🔄 刷新统计", key="refresh_stats"):
            stats = doc_manager.get_store_statistics()
            
            # 显示关键指标
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("总文档数", stats.get('total_documents', 0))
            
            with col2:
                st.metric("总Token数", f"{stats.get('total_tokens', 0):,}")
            
            with col3:
                st.metric("平均Token/文档", f"{stats.get('avg_tokens_per_doc', 0):.0f}")
            
            with col4:
                categories = stats.get('categories', {})
                st.metric("分类数", len(categories))
            
            # 分类统计
            if categories:
                st.markdown("### 📁 分类统计")
                import pandas as pd
                df = pd.DataFrame([
                    {"分类": k, "文档数": v} 
                    for k, v in categories.items()
                ])
                st.dataframe(df, use_container_width=True)
            
            # 其他信息
            st.info(f"📁 知识库路径: {stats.get('store_path', '')}")
            st.info(f"🕐 最后更新: {stats.get('last_updated', '')}")
    
    with tab2:
        st.subheader("🔍 搜索文档")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            search_query = st.text_input(
                "搜索关键词",
                placeholder="输入关键词搜索文档...",
                key="search_query"
            )
        
        with col2:
            search_limit = st.number_input(
                "结果数量",
                min_value=1,
                max_value=50,
                value=10,
                key="search_limit"
            )
        
        if st.button("🔍 搜索", type="primary", key="search_btn"):
            if search_query:
                with st.spinner("🔍 正在搜索..."):
                    results = doc_manager.search_in_store(search_query, limit=search_limit)
                
                if results:
                    st.success(f"✅ 找到 {len(results)} 个相关文档")
                    
                    for i, doc in enumerate(results, 1):
                        with st.expander(f"{i}. {doc.get('title', '无标题')}"):
                            st.markdown(f"**ID**: {doc.get('id', '')}")
                            st.markdown(f"**类别**: {doc.get('category', '未知')}")
                            st.markdown(f"**标签**: {', '.join(doc.get('tags', []))}")
                            st.markdown(f"**摘要**: {doc.get('summary', '')}")
                            
                            if st.button(f"查看完整内容", key=f"view_{i}"):
                                st.text_area(
                                    "完整内容",
                                    doc.get('content', ''),
                                    height=300,
                                    key=f"content_{i}"
                                )
                else:
                    st.warning("❌ 没有找到相关文档")
            else:
                st.warning("⚠️ 请输入搜索关键词")
    
    with tab3:
        st.subheader("➕ 添加文档")
        
        col1, col2 = st.columns(2)
        
        with col1:
            doc_title = st.text_input(
                "文档标题",
                placeholder="输入文档标题...",
                key="doc_title"
            )
            
            doc_category = st.selectbox(
                "文档类别",
                ["ppt", "exam", "ebook"],
                format_func=lambda x: {
                    "ppt": "📊 PPT课件",
                    "exam": "📝 试卷题目",
                    "ebook": "📚 电子书"
                }[x],
                key="doc_category"
            )
        
        with col2:
            doc_tags = st.text_input(
                "文档标签",
                placeholder="用逗号分隔多个标签，如: AI, 机器学习",
                key="doc_tags"
            )
            
            doc_summary = st.text_area(
                "文档摘要",
                placeholder="输入文档摘要...",
                height=100,
                key="doc_summary"
            )
        
        doc_content = st.text_area(
            "文档内容",
            placeholder="输入文档内容...",
            height=300,
            key="doc_content"
        )
        
        if st.button("➕ 添加文档", type="primary", key="add_doc_btn"):
            if doc_title and doc_content:
                try:
                    tags = [tag.strip() for tag in doc_tags.split(",") if tag.strip()]
                    
                    doc_id = doc_manager.add_custom_document(
                        title=doc_title,
                        content=doc_content,
                        category=doc_category,
                        tags=tags,
                        summary=doc_summary if doc_summary else None
                    )
                    
                    st.success(f"✅ 文档添加成功！ID: {doc_id}")
                    
                    # 清空表单
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ 添加失败: {str(e)}")
                    print(f"\n❌ 添加文档失败:")
                    print(f"错误: {str(e)}")
                    import traceback
                    traceback.print_exc()
            else:
                st.warning("⚠️ 请填写标题和内容")
    
    with tab4:
        st.subheader("⚙️ 管理操作")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📤 导出知识库")
            export_filename = st.text_input(
                "导出文件名",
                value="knowledge_base_export.json",
                key="export_filename"
            )
            
            if st.button("📤 导出", type="primary", key="export_btn"):
                try:
                    with st.spinner("📤 正在导出..."):
                        exported_file = doc_manager.knowledge_store.export_knowledge_base(export_filename)
                    
                    st.success(f"✅ 导出成功: {exported_file}")
                    
                    # 提供下载
                    with open(exported_file, 'r', encoding='utf-8') as f:
                        st.download_button(
                            label="💾 下载导出文件",
                            data=f.read(),
                            file_name=export_filename,
                            mime="application/json"
                        )
                except Exception as e:
                    st.error(f"❌ 导出失败: {str(e)}")
        
        with col2:
            st.markdown("### 🔄 重建索引")
            st.warning("⚠️ 重建索引会重新处理所有文档，可能需要一些时间")
            
            if st.button("🔄 重建索引", key="rebuild_btn"):
                try:
                    with st.spinner("🔄 正在重建索引..."):
                        doc_manager.knowledge_store.rebuild_index()
                    
                    st.success("✅ 索引重建完成")
                except Exception as e:
                    st.error(f"❌ 重建失败: {str(e)}")
        
        st.markdown("---")
        
        # 处理和迁移文档
        st.markdown("### 📁 处理文档")
        st.info("💡 自动处理store/documents目录下的所有文档并添加到知识库")
        
        if st.button("🚀 处理并迁移文档", type="primary", key="process_btn"):
            try:
                # 获取并行处理线程数
                max_workers = st.session_state.get('parallel_workers', None)
                
                # 显示并行处理信息
                if max_workers and max_workers > 1:
                    st.info(f"⚡ 启用并行处理模式：{max_workers} 个线程同时处理文件")
                
                # 创建进度显示
                kb_processing_progress = st.progress(0)
                kb_processing_status = st.empty()
                kb_file_progress_placeholder = st.empty()  # 用于显示所有文件进度的占位符

                # 定义进度回调函数
                def kb_processing_callback(status, progress, file_details=None):
                    try:
                        # 打印调试信息
                        print(f"[回调] 进度: {progress:.2%} - {status}")
                        
                        # 更新总体进度条
                        kb_processing_progress.progress(min(progress, 1.0))
                        kb_processing_status.text(f"📁 {status}")
                        
                        # 显示简单的进度信息
                        kb_file_progress_placeholder.info(
                            f"💡 详细进度请查看控制台输出（使用 tqdm 显示）\n\n"
                            f"📊 当前进度：{int(progress * 100)}%\n"
                            f"🔄 {status}"
                        )
                    except Exception as e:
                        # 在多线程环境中，Streamlit 可能抛出异常
                        print(f"[回调异常] {type(e).__name__}: {e}")
                    
                    # 不再显示详细文件进度（避免多线程问题）
                    if False and file_details and len(file_details) > 0:
                        try:
                            # 清空并重新渲染整个容器
                            kb_file_progress_placeholder.empty()
                            
                            with kb_file_progress_placeholder.container():
                                # 统计处理状态
                                total_files = len(file_details)
                                completed_files = sum(1 for info in file_details.values() if info.get('progress', 0) >= 1.0)
                                processing_files = sum(1 for info in file_details.values() if 0 < info.get('progress', 0) < 1.0)
                                waiting_files = total_files - completed_files - processing_files
                                
                                st.markdown(f"### 📋 文件处理详情 (共{total_files}个文件)")
                                
                                # 显示统计信息
                                stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                                with stat_col1:
                                    st.metric("✅ 已完成", completed_files)
                                with stat_col2:
                                    st.metric("⏳ 处理中", processing_files)
                                with stat_col3:
                                    st.metric("⏸️ 等待中", waiting_files)
                                with stat_col4:
                                    st.metric("📊 总进度", f"{int(progress * 100)}%")
                                
                                st.markdown("---")
                                
                                # 按类别分组显示
                                categories = {}
                                for file_key, info in file_details.items():
                                    category = info.get('category', 'unknown')
                                    if category not in categories:
                                        categories[category] = []
                                    categories[category].append((file_key, info))
                                
                                # 为每个类别显示文件
                                for category, files in sorted(categories.items()):
                                    category_name = {
                                        'ppt': '📊 PPT课件',
                                        'exam': '📝 试卷题目',
                                        'ebook': '📚 电子书'
                                    }.get(category, category)
                                    
                                    st.markdown(f"#### {category_name} ({len(files)} 个文件)")
                                    
                                    for file_key, info in sorted(files, key=lambda x: -x[1].get('progress', 0)):
                                        file_progress = info.get('progress', 0.0)
                                        file_name = info.get('name', '未知文件')
                                        file_status = info.get('status', '准备中...')
                                        
                                        # 文件卡片容器
                                        with st.container():
                                            # 文件名和百分比
                                            col1, col2 = st.columns([4, 1])
                                            with col1:
                                                if file_progress >= 1.0:
                                                    st.markdown(f"**✅ {file_name}**")
                                                elif file_progress > 0:
                                                    st.markdown(f"**⏳ {file_name}**")
                                                else:
                                                    st.markdown(f"**⏸️ {file_name}**")
                                            with col2:
                                                st.markdown(f"**{int(file_progress * 100)}%**")
                                            
                                            # 进度条
                                            st.progress(file_progress)
                                            
                                            # 详细状态信息（带背景色）
                                            if file_progress >= 1.0:
                                                st.success(f"✅ 处理完成")
                                            elif file_progress > 0:
                                                st.info(f"⏳ 正在处理：{file_status}")
                                            else:
                                                st.warning(f"⏸️ 等待处理队列中...")
                                            
                                            st.markdown("---")
                        except Exception:
                            # 在多线程环境中可能出现 Streamlit 上下文异常
                            # 静默处理，不影响文件处理流程
                            pass

                print("\n" + "="*80)
                print("🚀 开始处理和迁移文档...")
                print("="*80)

                # 处理并迁移文档到知识库，传递进度回调和并行线程数
                process_stats = doc_manager.process_and_migrate_documents(
                    progress_callback=kb_processing_callback,
                    max_workers=max_workers
                )

                kb_processing_progress.progress(1.0)

                if "error" in process_stats:
                    st.error(f"❌ {process_stats['error']}")
                    kb_processing_status.text(f"❌ {process_stats['error']}")
                else:
                    # 构建更详细的成功消息
                    skipped = process_stats.get('skipped_files', 0)
                    processed = process_stats.get('processed_files', 0)
                    failed = process_stats.get('failed_files', 0)
                    total = process_stats.get('total_files', 0)

                    if skipped > 0:
                        success_text = f"处理完成: 共{total}个文件，新增处理{processed}个，跳过{skipped}个已缓存文件"
                    else:
                        success_text = f"处理完成: 共{total}个文件，成功{processed}个"

                    st.success(f"✅ {success_text}")
                    kb_processing_status.text("✅ 文档处理并迁移完成")

                    # 显示统计信息
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("总文件数", process_stats.get('total_files', 0))
                    with col2:
                        st.metric("成功处理", process_stats.get('processed_files', 0))
                    with col3:
                        st.metric("跳过缓存", process_stats.get('skipped_files', 0))
                    with col4:
                        st.metric("处理失败", process_stats.get('failed_files', 0))

                    # 显示缓存统计
                    if process_stats.get('cache_stats'):
                        cache_stats = process_stats['cache_stats']
                        st.markdown("#### 📋 缓存统计")
                        cache_col1, cache_col2, cache_col3 = st.columns(3)
                        with cache_col1:
                            st.metric("🔄 累计已处理", cache_stats.get('total_processed', 0))
                        with cache_col2:
                            st.metric("❌ 累计失败", cache_stats.get('total_failed', 0))
                        with cache_col3:
                            cache_categories = cache_stats.get('categories', {})
                            cached_total = sum(cache_categories.values())
                            st.metric("📁 缓存总数", cached_total)

                    if process_stats.get('categories'):
                        st.markdown("#### 📊 分类统计")
                        for category, count in process_stats['categories'].items():
                            st.write(f"- {category}: {count}个文档")

                    print("\n✅ 文档处理完成")

            except Exception as e:
                st.error(f"❌ 处理失败: {str(e)}")
                if 'kb_processing_progress' in locals():
                    kb_processing_progress.progress(0.0)
                    kb_processing_status.text(f"❌ 处理失败: {str(e)}")
                print(f"\n❌ 处理失败: {str(e)}")
                import traceback
                traceback.print_exc()

    with tab5:
        st.subheader("📋 文档处理缓存管理")

        # 获取缓存统计信息
        cache_stats = doc_manager.processing_cache.get_cache_statistics()

        # 显示缓存概览
        st.markdown("### 📊 缓存概览")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("🔄 成功处理", cache_stats.get('successful', 0))
        with col2:
            st.metric("❌ 处理失败", cache_stats.get('failed', 0))
        with col3:
            st.metric("📁 总缓存文件", cache_stats.get('successful', 0) + cache_stats.get('failed', 0))
        with col4:
            st.metric("🕐 最后更新", cache_stats.get('last_updated', '未知')[:10])

        # 分类统计
        if cache_stats.get('categories'):
            st.markdown("### 📁 分类缓存统计")
            for category, count in cache_stats['categories'].items():
                category_name = {
                    'ppt': '📊 PPT课件',
                    'exam': '📝 试卷题目',
                    'ebook': '📚 电子书'
                }.get(category, category)
                st.write(f"- {category_name}: {count}个文件")

        # 缓存操作
        st.markdown("### 🛠️ 缓存操作")
        col1, col2 = st.columns(2)

        with col1:
            if st.button("🗑️ 清空缓存", type="secondary", help="清空所有文档处理缓存，下次将重新处理所有文件"):
                if st.session_state.get('confirm_clear_cache', False):
                    try:
                        doc_manager.processing_cache.clear_cache()
                        st.success("✅ 缓存已清空")
                        st.session_state.confirm_clear_cache = False
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ 清空缓存失败: {str(e)}")
                else:
                    st.session_state.confirm_clear_cache = True
                    st.warning("⚠️ 确认要清空所有缓存吗？请再次点击按钮确认。")

        with col2:
            if st.button("📊 导出缓存信息", help="导出缓存详细信息用于调试"):
                try:
                    cache_info = doc_manager.processing_cache.export_cache_info()
                    st.json(cache_info)
                except Exception as e:
                    st.error(f"❌ 导出缓存信息失败: {str(e)}")

        # 缓存详情
        if st.checkbox("📋 显示缓存详细信息", help="显示所有已缓存的文件详细信息"):
            st.markdown("### 📋 详细缓存信息")

            cache_data = doc_manager.processing_cache.cache_data
            processed_files = cache_data.get('processed_files', {})

            if processed_files:
                import pandas as pd
                df_data = []

                for file_key, info in processed_files.items():
                    df_data.append({
                        "文件路径": file_key,
                        "类别": info.get('category', 'unknown'),
                        "状态": "✅ 成功" if info.get('success', False) else "❌ 失败",
                        "处理时间": info.get('processed_at', 'unknown')[:19],
                        "处理项目数": info.get('num_items', 0),
                        "错误信息": info.get('error_message', '')
                    })

                df = pd.DataFrame(df_data)
                st.dataframe(df, use_container_width=True)
            else:
                st.info("📭 暂无缓存文件信息")

def main():
    """主函数"""
    initialize_session_state()
    sidebar()

    # 主导航
    page = st.selectbox(
        "选择功能",
        ["主页", "智能问答", "智能出题", "知识讲解", "知识库管理", "系统评估"],
        format_func=lambda x: {
            "主页": "🏠 主页",
            "智能问答": "🤖 智能问答",
            "智能出题": "📝 智能出题",
            "知识讲解": "📚 知识讲解",
            "知识库管理": "📚 知识库管理",
            "系统评估": "📊 系统评估"
        }[x]
    )

    if page == "主页":
        home_page()
    elif page == "智能问答":
        qa_page()
    elif page == "智能出题":
        question_page()
    elif page == "知识讲解":
        explain_page()
    elif page == "知识库管理":
        knowledge_base_page()
    elif page == "系统评估":
        evaluation_page()

if __name__ == "__main__":
    main()
