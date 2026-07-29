# BaseModel: Pydantic 的核心基类，继承它可以自动获得数据验证、类型转换和序列化/反序列化功能
# Field: 用于为模型字段提供额外的元数据（如描述、默认值、校验规则等
from pydantic import BaseModel, Field
# typing 模块: 导入了 List（列表）、Optional（可选类型）、Dict（字典）、Any（任意类型），
# 用于严谨的类型提示。(注：代码中导入了 List，但在当前模型中并未实际使用)
from typing import List, Optional, Dict, Any


class Action(BaseModel):
    """
        用于 AI Agent（智能体）或工具调用（Tool Calling）的场景中，用来结构化地表示“要执行的动作”及其“参数”
    """
    """
    tool_name:
        类型：str（字符串，必填）
        作用：指定要调用的工具名称
        Field(description=...)：为字段添加了描述信息,这在结合大语言模型（LLM）时非常有用，LLM 可以通过读取这个 description 来准确理解该字段的含义并正确生成内容
    """
    tool_name: str = Field(description="The name of a tool")
    """
    args:
        类型：Optional[Dict[str, Any]]（可选的字典，键为字符串，值为任意类型）
        作用：存储传递给该工具的参数,因为是 Optional，所以如果不传参数，它的值可以是 None
    """
    args: Optional[Dict[str, Any]] = Field(description="Input args of a tool, containing names and values")

    def __str__(self):
        """
        重写了 Python 内置的 __str__ 魔法方法，决定了对 Action 实例使用 print() 或 str() 时的输出格式
        :return:
        """
        # 初始化字符串 rst，以 Action(tool_name=xxx 开头
        rst = f"Action(tool_name={self.tool_name}"
        # 检查 self.args 是否存在且非空。如果存在，遍历字典的键值对，以 , key=value 的格式拼接到字符串后面
        if self.args:
            for k, v in self.args.items():
                rst += f", {k}={v}"
        # 最后补上右括号 ) 并返回
        rst += ")"
        """
        效果示例：
            无参数时：Action(tool_name=search_web)
            有参数时：Action(tool_name=search_web, query=pydantic, max_results=5)
        """
        return rst
