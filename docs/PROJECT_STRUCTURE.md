# 项目结构说明

## 目录结构

```
autorag/
├── src/                    # 源代码目录
│   ├── apps/              # 应用模块（智能问答、出题、知识讲解等）
│   ├── config.py          # 配置文件
│   ├── evaluation/        # 评估模块
│   ├── processors/        # 文档处理器（PPT、PDF、电子书等）
│   ├── rag/               # RAG相关模块
│   ├── store/             # 知识库存储模块
│   ├── utils/             # 工具函数
│   └── web/               # Web界面
│
├── tests/                 # 测试文件
│   ├── manual/           # 手动测试脚本
│   └── test_*.py         # 单元测试和集成测试
│
├── scripts/              # 脚本文件
│   ├── clean_processed_cache.py  # 清理缓存脚本
│   └── run_tests.sh      # 测试运行脚本
│
├── docs/                 # 文档目录
│   ├── proposal/         # 提案和设计文档
│   └── *.md              # 其他文档
│
├── data/                 # 数据目录
│   ├── raw/              # 原始数据
│   └── processed/        # 处理后的数据
│
├── store/                # 知识库存储
│   ├── documents/        # 文档文件
│   ├── embeddings/       # 向量嵌入
│   ├── metadata/         # 元数据
│   └── knowledge_base.json  # 知识库索引
│
├── examples/             # 示例文件
│
├── main.py               # 主入口文件
├── requirements.txt      # 依赖包列表
├── pytest.ini           # pytest配置
└── env.template         # 环境变量模板

```

## 临时文件和缓存（已添加到 .gitignore）

以下目录和文件会被 Git 忽略，不应提交到版本控制：

- `cache/` - LLM 缓存文件
- `logs/` - 日志文件
- `debug_logs/` - 调试日志
- `htmlcov/` - 测试覆盖率报告
- `temp_processed/` - 临时处理文件
- `exports/` - 导出文件
- `__pycache__/` - Python 缓存
- `*.pyc`, `*.pyo` - Python 编译文件

## 文件组织原则

1. **源代码**：所有源代码放在 `src/` 目录下，按功能模块组织
2. **测试文件**：所有测试文件放在 `tests/` 目录下
3. **脚本文件**：所有脚本文件放在 `scripts/` 目录下
4. **文档文件**：所有文档放在 `docs/` 目录下
5. **数据文件**：原始数据和处理后的数据分别放在 `data/raw/` 和 `data/processed/`
6. **配置文件**：配置文件放在项目根目录，如 `requirements.txt`, `pytest.ini` 等

## 使用说明

### 运行主程序
```bash
python main.py <command> [options]
```

### 运行测试
```bash
# 使用脚本
bash scripts/run_tests.sh

# 或直接使用 pytest
pytest tests/
```

### 清理缓存
```bash
python scripts/clean_processed_cache.py
```

