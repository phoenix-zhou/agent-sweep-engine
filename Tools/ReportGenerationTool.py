# 报告生成

# 1. 依赖导入与配置加载
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import PromptTemplate
import os
import sys
sys.path.append('../..')
sys.path.append('.')
sys.path.append('./')
sys.path.append(os.path.dirname(os.getcwd()))
# print(sys.path)
from Models.Factory import llm
from .ExtractInfo import extract_info
from .FetchFromOtherSys import fetch_data_from_external_systems
from Utils.FileReader import ConfigHandler

# ... 导入自定义模块和配置读取工具
# LCEL 组件准备：提前导入 LCEL 所需的组件，为后续构建标准化的大模型调用链做准备
config_reader = ConfigHandler()
model_conf = config_reader.read_yaml(os.path.join(os.getcwd(),"Configs/config.yml"))
# model_conf = config_reader.read_yaml("Configs/config.yml")

def generator(query,uuid=1001,verbose=False):
    try:
        prompt = []
        # print(model_conf.keys())
        # 2. 动态读取提示词模板
        # 根据配置文件中的路径，逐行读取外部的文本文件，并将其拼接成完整的提示词字符串
        """
        为什么要这么做：
            长文本管理：报告生成的 Prompt 通常非常长且包含复杂的排版要求。如果写在 Python 代码里，会导致代码极其臃肿且难以阅读。外部文件管理是工程上的最佳实践。
            多行文本保留：逐行读取可以完美保留原始文本中的换行符和排版格式，这对于大模型理解结构化指令非常重要
        """
        # reporter_prompt_path: 报告生成模版
        with open(model_conf['reporter_prompt_path'],'r',encoding='utf-8') as f:
            for line in f:
                prompt.append(line)

        # 3. 串联核心业务流（提取 -> 获取 -> 组装）
        # 调用前两个模块，先提取时间参数，再根据参数去第三方系统拉取数据。同时加入了严格的类型检查和空值检查
        """
        为什么要这么做：
            容错与短路机制：这是典型的防御性编程。如果大模型提取格式出错，或者第三方系统宕机，
            函数会立即返回错误提示或空字符串，避免将无效数据喂给大模型，从而节省 Token 消耗并防止大模型产生严重的幻觉
        """
        # 抽取时间(json数据)
        report_para = extract_info(query)
        if not isinstance(report_para,dict): # 返回格式不对
            return f"信息提取返回结果格式不对，请检查,返回信息为：{report_para}"
        print(f'report_para in generator:{report_para}')

        # 根据时间抽取 数据(uuid,时间,...)
        information = fetch_data_from_external_systems(uuid,report_para)
        if information is None:
            return ""
        print(f'inpormation in generator:{information}')

        # 4.提示词模板的动态渲染
        # 提示词模版构建, 把prompt和抽取的数据information一同组合嵌入提示词模版中
        # 将拉取到的真实业务数据（information）注入到提示词模板的 {INFORMATION} 占位符中，生成最终的完整 Prompt
        """
        为什么要这么做：
            数据与指令分离：大模型需要明确的指令（“你是一个报告生成器...”）和客观的事实（“这是用户的消费数据...”）。
            将数据动态填入模板，既保证了 Prompt 结构的稳定性，又实现了数据的动态更新
        """
        template = PromptTemplate(
            template="".join(prompt),
            input_variables=["INFORMATION"]
        )
        print(f'template in generator:{template}')

        # 构建格式化模版
        formatted_prompt = template.format(INFORMATION=information)
        print(f'formatted_prompt in generator:{formatted_prompt}')
        # 最终的模版
        final_template = PromptTemplate.from_template(formatted_prompt)
        print(f'final_template in generator:{final_template}')

        # 5. 构建 LCEL 链并生成报告
        # 使用 LangChain 的 | 语法构建了一条数据处理管道：接收原始 query -> 传入模板 -> 发送给 LLM -> 提取纯文本内容。最后调用 invoke 执行
        chain = {"query":RunnablePassthrough()} | final_template | llm | StrOutputParser()
        answer = chain.invoke(query)
        print(f'answer in generator:{answer}')

        return answer
    except Exception as e:
        print(e)
        return None
