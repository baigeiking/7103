#!/bin/bash
# 测试运行脚本

echo "🧪 开始运行测试..."
echo ""

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 检查pytest是否安装
if ! command -v pytest &> /dev/null; then
    echo -e "${RED}❌ pytest未安装${NC}"
    echo "请运行: pip install pytest pytest-cov"
    exit 1
fi

# 运行测试的函数
run_tests() {
    local test_type=$1
    local test_path=$2
    
    echo -e "${YELLOW}📋 运行${test_type}测试...${NC}"
    pytest "$test_path" -v
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✅ ${test_type}测试通过${NC}"
        echo ""
        return 0
    else
        echo -e "${RED}❌ ${test_type}测试失败${NC}"
        echo ""
        return 1
    fi
}

# 主测试流程
main() {
    local failed=0
    
    # 1. 运行单元测试
    echo "=" | head -c 50
    echo ""
    run_tests "配置模块" "tests/test_config.py" || ((failed++))
    
    run_tests "工具函数" "tests/test_utils.py" || ((failed++))
    
    run_tests "知识库存储" "tests/test_store.py" || ((failed++))
    
    # 2. 生成覆盖率报告
    echo "=" | head -c 50
    echo ""
    echo -e "${YELLOW}📊 生成覆盖率报告...${NC}"
    pytest --cov=src --cov-report=html --cov-report=term-missing tests/
    
    if [ $? -eq 0 ]; then
        echo ""
        echo -e "${GREEN}✅ 覆盖率报告已生成${NC}"
        echo -e "${GREEN}📁 HTML报告位置: htmlcov/index.html${NC}"
        echo ""
        
        # 尝试打开报告
        if command -v open &> /dev/null; then
            echo "🌐 打开覆盖率报告..."
            open htmlcov/index.html
        elif command -v xdg-open &> /dev/null; then
            xdg-open htmlcov/index.html
        fi
    else
        echo -e "${RED}❌ 覆盖率报告生成失败${NC}"
        ((failed++))
    fi
    
    # 3. 总结
    echo ""
    echo "=" | head -c 50
    echo ""
    if [ $failed -eq 0 ]; then
        echo -e "${GREEN}🎉 所有测试通过！${NC}"
        exit 0
    else
        echo -e "${RED}❌ 有 $failed 个测试失败${NC}"
        exit 1
    fi
}

# 解析命令行参数
case "$1" in
    "quick")
        echo "🚀 快速测试模式（跳过慢速测试）"
        pytest tests/ -v -m "not slow"
        ;;
    "coverage")
        echo "📊 仅生成覆盖率报告"
        pytest --cov=src --cov-report=html --cov-report=term tests/
        ;;
    "unit")
        echo "🔬 仅运行单元测试"
        pytest tests/ -v -m "unit"
        ;;
    "integration")
        echo "🔗 仅运行集成测试"
        pytest tests/ -v -m "integration"
        ;;
    "")
        main
        ;;
    *)
        echo "用法: $0 [quick|coverage|unit|integration]"
        echo ""
        echo "选项:"
        echo "  quick       - 快速测试（跳过慢速测试）"
        echo "  coverage    - 仅生成覆盖率报告"
        echo "  unit        - 仅运行单元测试"
        echo "  integration - 仅运行集成测试"
        echo "  (无参数)    - 运行所有测试并生成报告"
        exit 1
        ;;
esac

