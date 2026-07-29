#  过滤警告信息
# 为什么要这么做？
#   在复杂的 AI 框架（如 LangChain、Transformers）中，底层依赖库经常会抛出大量的 DeprecationWarning（弃用警告）或 UserWarning（用户警告）。
#   这些警告通常不影响程序的实际运行，但会严重干扰控制台输出，影响开发者查看核心日志。因此，在工程化项目中通常会选择将其屏蔽
import warnings
warnings.filterwarnings("ignore")

# 导入基础工具类与自定义函数
# StructuredTool 类: 这是 LangChain 提供的用于将普通函数转换为结构化对象的工具类
# 为什么要这么做？:
#   结构化转换：普通的 Python 函数只有代码逻辑，大语言模型（LLM）看不懂。
#   StructuredTool 能够提取函数的名称、参数类型和注释，将其转化为 LLM 能理解的“函数签名（Function Signature）
from langchain.tools import StructuredTool
# 使用相对导入（. 表示当前包），从同目录下的 RagQATool.py 文件中导入 rag_qa 函数
from .RagQATool import rag_qa
# 同样从 ReportGenerationTool.py 文件中导入 generator 函数
from .ReportGenerationTool import generator

# 注册 RAG 问答工具
rag_qa_tool = StructuredTool.from_function(
    func=rag_qa, # 绑定的底层 Python 函数
    name="RagQA", # 暴露给大模型的工具名称（建议全英文，无空格）
    description="使用RAG检索知识进行问答" # 工具的功能描述
)

# 注册报告生成工具
report_generation_tool = StructuredTool.from_function(
    func=generator,
    name="ReportGeneration",
    description="从第三方系统查询信息，完成报告"
)
