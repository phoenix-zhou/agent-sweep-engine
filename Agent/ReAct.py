import os
import re
from typing import List, Optional, Tuple

import pandas as pd
# 导入 LangChain 的内存聊天历史，用于短期记忆
from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
from langchain_core.language_models.chat_models import BaseChatModel
# 导入输出解析器：Pydantic解析器、容错修复解析器、字符串解析器
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser,JsonOutputToolsParser
from langchain.schema.output_parser import StrOutputParser
# BaseTool: RAG报告生成
from langchain.tools.base import BaseTool
# 导入提示词模板和MessagesPlaceholder: 位置保持器
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# 用于将工具列表渲染为文本描述
from langchain_core.tools import render_text_description
from pydantic import ValidationError
from langchain_core.prompts import HumanMessagePromptTemplate

# 导入定义的 Action 数据结构
from Agent.Action import Action

class ReActAgent:
    """
    推理, 行动, 观察
    """
    # 1.两个静态基础方法
    # JSON提取：从RST文本中提取JSON代码块
    # 观察格式化：清理响应并追加动作和观察结果
    @staticmethod
    def extract_json_from_action_rst(text: str) -> str | None:
        """
        JSON提取：从RST文本中提取JSON代码块
        从RST(reStructuredText结构,其实就是大模型输出的结构)格式文本中提取JSON代码块内容,
        大模型有时会在 JSON 前后加上废话或 markdown 标记，此方法用于精准提取
        该函数使用正则表达式匹配文本中的json代码块，并返回最后一个匹配到的JSON字符串
        :param text: str, 包含RST格式的输入文本，可能包含代码块
        :return: str | None: 如果找到JSON代码块则返回其中的内容（不包括json和标记），
                       如果没有找到则返回None
        """
        # 使用正则表达式匹配json代码块
        # 使用正则表达式匹配 ```json ... ``` 代码块，re.DOTALL 允许匹配换行符
        pattern = re.compile(r'```json(.*?)```', flags=re.DOTALL)
        matches = pattern.findall(text)
        if matches:
            # 返回最后一个匹配到的 JSON 字符串，防止模型多次输出 JSON
            json_str = matches[-1]
            return json_str
        return None

    @staticmethod
    def format_observations(response: str, action: Action, observation: str) -> str:
        """
        观察格式化：清理响应并追加动作和观察结果
        格式化观察结果，去除响应中的JSON代码块，并将动作和观察结果追加到响应末尾
        也就是 将 LLM 的原始响应、执行的动作和工具返回的结果拼接起来

        为什么要这么做？
        ReAct 的核心是将“观察”作为下一轮“推理”的输入。清理掉 JSON 块可以节省 Token，
        并将动作和结果结构化，帮助 LLM 更好地理解上一轮发生了什么

        :param response: str,原始响应字符串，可能包含JSON代码块
        :param action: str, 执行的动作对象
        :param observation:  str,动作执行后的观察结果
        :return:  str, 格式化后的字符串，包含清理后的响应内容、动作信息和观察结果
        """
        # 去除原始响应中的 JSON 代码块，只保留推理过程
        rst = re.sub(r"```json(.*?)```", "", response, flags=re.DOTALL)
        # 拼接动作和观察结果
        rst += "\n" + str(action) + "\n返回结果为：\n" + observation
        return rst

    # 2.初始化流程
    # 存储LLM、工具列表和提示文件路径
    # 初始化提示模板（读取文件+工具信息格式化）
    # 构建处理链（提示→LLM→输出解析）
    def __init__(self, llm: BaseChatModel, tools: List[BaseTool], main_prompt_file_path: str):
        """
        初始化智能体构造器: 将 LLM、工具和提示词分离，遵循依赖注入原则，方便后续更换模型或动态添加工具
        参数:
            llm (BaseChatModel): 基础聊天模型实例
            tools (List[BaseTool]): 可用工具列表
            main_prompt_file_path (str): 主提示词文件路径
        """
        # 存储LLM
        self.llm = llm
        # 工具列表
        self.tools = tools
        # 1. 定义基于 Pydantic 的输出解析器，强制 LLM 输出符合 Action 结构的 JSON
        self.output_parser = PydanticOutputParser(pydantic_object=Action)
        # 2. 包装一层“容错解析器”，当 LLM 输出格式错误时，自动让 LLM 进行修复
        try:
            self.robust_parser = OutputFixingParser.from_llm(
                parser=self.output_parser,
                llm=llm
            )
        except Exception as e:
            print(f"不能修复的输出. 错误: {e}")
            print("请尝试提升提示词质量或者使用一个更加合适的大模型")
        # 提示文件路径
        self.main_prompt_file_path = main_prompt_file_path

        # 初始化提示模板（读取文件+工具信息格式化）
        self.__init_prompts()
        # 构建处理链（提示→LLM→输出解析）
        self.__init_chains()

    def __init_prompts(self):
        """
        初始化提示模板
        该方法从指定文件路径读取主提示内容，并构建聊天提示模板。
        模板包含聊天历史占位符和人类消息模板，同时将工具信息、工具名称列表
        和输出格式指令作为部分参数绑定到模板中。

        为什么要这么做？
        将提示词外置到文件中（解耦），并通过 partial 动态注入工具描述和格式要求，
        使得同一个提示词模板可以复用于不同的工具集
        """
        with open(os.path.join(os.getcwd(), self.main_prompt_file_path), 'r', encoding='utf-8') as f:
            self.prompt = ChatPromptTemplate.from_messages([
                # 占位符：用于注入历史对话
                MessagesPlaceholder(variable_name="chat_history"),
                # 占位符：用于注入用户当前任务
                HumanMessagePromptTemplate.from_template(f.read()), ]).partial(
                # 将工具列表渲染为 LLM 可读的文本描述
                tools=render_text_description(self.tools),
                # 提取所有工具名称，用逗号拼接
                tool_names=",".join([tool.name for tool in self.tools]),
                # get_format_instructions: 所有parser格式化操作里面都有这个方法
                # 自动获取 Pydantic 模型的 JSON 格式要求，注入到提示词中
                format_instructions=self.output_parser.get_format_instructions())

    def __init_chains(self):
        """
        初始化主链对象
        为什么要这么做？
        使用 LangChain 的 LCEL (LangChain Expression Language) 语法，
        以管道符 `|` 串联组件，代码简洁且易于扩展。这里先解析为字符串，后续再手动解析 JSON
        该方法创建一个由提示词、语言模型和字符串输出解析器组成的处理链，
        用于处理输入并生成相应的文本输出。
        """
        # LCEL语法
        self.main_chains = (self.prompt | self.llm | StrOutputParser())

    # 3.工具管理
    # 根据名称查找匹配的工具
    def confirm_tool(self, tool_name: str) -> Optional[BaseTool]:
        """
        工具管理: 根据工具名称查找并返回对应的工具对象(根据名称查找匹配的工具)

        为什么要这么做？
        LLM 可能会产生幻觉，输出一个不存在的工具名。此方法作为安全网关，
        找不到工具时返回 None，防止程序崩溃，并在后续生成错误提示反馈给 LLM

        参数:
            tool_name (str): 要查找的工具名称
        返回值:
            Optional[BaseTool]: 如果找到匹配的工具则返回该工具对象，否则返回None
        """
        # print(f'confirm_tool:{tool_name}')
        for tool in self.tools:
            if tool.name == tool_name:
                return tool
        return None

    # 4.核心执行流程
    # 单步执行：生成动作并解析响应
    # 动作执行：验证并调用工具，返回观察结果
    # 任务执行：循环执行“推理→动作→观察”直到完成
    def step_by_step(self, task, short_term_memory=None, chat_history=None, verbose=False) -> Tuple[Action, str]:
        """
        单步执行：生成动作并解析响应
        执行逐步任务处理，将任务分解为多个步骤并生成相应的动作和响应

        为什么要这么做？
        将“推理”和“动作解析”解耦。通过流式输出（stream）收集 LLM 的完整响应，
        然后提取 JSON 并使用容错解析器将其转换为 Action 对象

        参数:
            task (str): 需要处理的任务描述
            short_term_memory (list, optional): 短期记忆列表，包含之前的执行步骤
            chat_history (object, optional): 聊天历史对象，包含对话记录
            verbose (bool): 是否启用详细输出模式
        返回值:
            Tuple[Action, str]: 返回一个元组，包含解析后的动作对象和完整的响应字符串
        """
        inputs = {
            "input": task,
            # 将短期记忆（之前的推理和观察）拼接为字符串，放入 agent_scratchpad（草稿板）
            "agent_scratchpad": "\n".join(short_term_memory),
            "chat_history": chat_history.messages if chat_history else chat_history,
        }

        # 流式接收 LLM 的输出
        response = ""
        for s in self.main_chains.stream(inputs):
            response += s
        print(f'response:{response}')

        # 尝试从响应中提取 JSON
        action_rst_json = self.extract_json_from_action_rst(response)
        print(f'json_action:{action_rst_json}')

        # 使用容错解析器解析 Action 对象
        action = self.robust_parser.parse(
            action_rst_json if isinstance(action_rst_json, dict) else response
        )
        print(f'action:{action}')
        return action, response

    def exec_actions(self, action: Action) -> str:
        """
        动作执行：验证并调用工具，返回观察结果
        执行指定的动作并返回观察结果

        为什么要这么做？
        这是 Agent 与真实世界交互的桥梁。加入了异常捕获机制，
        无论是工具找不到、参数校验失败还是运行时错误，都会转化为字符串（Observation），
        让 LLM 在下一次循环中能够“看到”错误并尝试自我纠正

        参数:
            action (Action): 要执行的动作对象，包含工具名称和参数
        返回值:
            str: 动作执行后的观察结果或错误信息
        """
        # print(f'action in exec_actions:{action}, action tool_name in exec_actions:{action.tool_name}')
        tool = self.confirm_tool(action.tool_name)
        # print(f'tool in exec_actions:{tool}')
        if tool is None:
            observation = (
                f"Error:没找到待执行的工具或者指令 '{action.tool_name}'."
                f"请从提供的工具或者指令列表中选择，注意按对顶格式输出内容。"
            )
        else:
            try:
                print(f'tool 执行：{action.args}')
                # 调用 LangChain 工具
                raw_observation = tool.run(action.args)
                print(f'tool执行结果：{raw_observation}')
                # 确保  observation 总是一个字符串
                if isinstance(raw_observation, str):
                    observation = raw_observation
                else:
                    # 如果是字典、列表等其他类型，转换为 JSON 字符串
                    # 这样对 LLM 来说可读性更好
                    import json
                    observation = json.dumps(raw_observation, ensure_ascii=False)

            except ValidationError as e:
                # Pydantic 参数校验失败
                observation = (
                    f"执行动作时参数有非法错误 in exec_actions：{str(e)},args:{action.args}"
                )
                print(f'action in exec_actions:{action.args}')
            except Exception as e:
                # 其他运行时错误
                observation = f"Error in exec_actions:{str(e)},{type(e).__name__},args:{action.args}"
        return observation

    def execute(self, task: str, uuid: int, chat_history: ChatMessageHistory, verbose=False) -> str:
        """
        任务执行：循环执行“推理→动作→观察”直到完成
        执行任务的主要方法

        为什么要这么做？
        这是 Agent 的对外主入口。它串联了 step_by_step 和 exec_actions，
        并将结果格式化后存入短期记忆和长期聊天历史中。
        注意：当前代码只执行了【单轮】 ReAct 循环。如果要支持多轮复杂推理，
        需要在此处加一个 while 循环，直到 LLM 输出最终答案而非 Action

        参数:
            task (str): 需要执行的任务描述
            uuid (int): 任务的唯一标识符
            chat_history (ChatMessageHistory): 聊天历史记录对象
            verbose (bool): 是否启用详细输出模式，默认为False
        返回值:
            str: 执行任务后得到的答案
        """
        short_term_memory = []

        # 1. 推理并生成动作
        action, response = self.step_by_step(task=task, short_term_memory=short_term_memory,
                                             chat_history=chat_history, verbose=verbose)
        print(f'execute方法:action:{action},response:{response}')

        # 2. 执行动作并获取观察结果
        answer = self.exec_actions(action)
        print(f'answer:{answer}')

        # 3. 将本轮的推理、动作、观察格式化后存入短期记忆
        short_term_memory.append(self.format_observations(response, action, answer))

        # 4. 更新长期聊天历史
        chat_history.add_user_message(task)
        chat_history.add_ai_message(answer)
        return answer
