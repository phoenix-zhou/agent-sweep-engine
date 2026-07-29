# 信息提取: 从query中进行信息提取

# 1. 依赖导入与重试机制
from Models.Factory import llm
import json
# 容错与高可用：调用大模型 API 或本地模型时，经常会遇到网络抖动、超时或服务端限流等偶发性错误。
# 使用 tenacity 可以自动处理这些瞬时故障，避免因为一次网络波动导致整个业务流程中断
from tenacity import retry,stop_after_attempt,wait_fixed
import re

# 引入了自定义的 llm 实例、JSON 处理库、正则表达式库，以及 tenacity 重试库。
# invoke_llm 函数被 @retry 装饰器包裹，设定了最多重试 3 次，每次失败后固定等待 2 秒

# 固定等待：wait_fixed(2) 避免了在模型服务过载时频繁发起请求造成“雪崩效应”，给服务端一定的恢复时间
@retry(stop=stop_after_attempt(3),wait=wait_fixed(2))
def invoke_llm(prompt):
    """
    调用用大模型进行回复
    :param prompt:
    :return:
    """
    return llm.invoke(prompt)

def extract_info(query):
    """
    提取信息
    :param query:
    :return:
    """

    # 2. Prompt 工程（核心提示词设计）
    """
    定义了系统级提示词，明确了 AI 的角色（信息提取专家）、任务目标（提取时间）、输出格式（严格的 JSON）
    以及兜底策略（没有则返回空 {}），并提供了 Few-Shot（少样本）示例
    
    为什么要这么做：
        约束输出格式：大模型天生喜欢“啰嗦”（例如回答：“好的，根据您提供的信息，提取结果如下...”）。
            通过明确指定 JSON 格式和提供示例，可以最大程度限制模型的自由发挥，确保输出可以直接被代码解析。
        处理边界情况：明确告诉模型“如果没有参数返回空”，防止模型在没有时间信息时产生幻觉（胡编乱造一个时间）或返回无法解析的文本
    """
    # 抽取时间信息的prompt
    system_prompt = """
    你是一个优秀的信息提取专家，你的任务是从输入文本中获取时间这个参数值。
    返回JSON格式：{"时间":"2026-01"}.
    如果输入文本中没有相关参数，则返回空。
    举例如下：
    输入文本：使用2026年1月份的
    返回结果：{"时间":"2026-01"}
    输入文本：根据我的扫地机器人的使用情况，生成一份使用报告
    返回结果：{}
    """
    data = {}

    # 3. 构建请求与调用模型
    human_prompt = f"输入文本：{query},请返回提取的json。"

    # 大模型的请求体
    # 将用户的原始输入拼接到 human_prompt 中，
    # 并按照标准的 Chat Completion 消息列表格式（包含 system 和 user 两个角色）发送给大模型
    prompt = [
        {
            "role":"system",
            "content":system_prompt
        },
        {
            "role":"user",
            "content":human_prompt
        }
    ]
    response = invoke_llm(prompt)

    # 4. 响应解析与正则清洗（关键防御性编程)
    # 获取模型的回复内容后，并没有直接 json.loads(content)，而是先用正则表达式 r'\{.*\}' 提取出内容中的 JSON 字符串，
    # 然后再进行反序列化。如果提取失败，则返回初始化的空字典 data = {}
    """
    为什么要这么做：
        应对模型的“不听话”：尽管在 Prompt 中极力约束，但大模型仍有概率在 JSON 前后添加 Markdown 标记（如 json ... ）或解释性文字。如果直接解析整个字符串，json.loads 会抛出异常。
            正则提取相当于做了一层数据清洗（Data Cleaning）。
        保证程序健壮性：即使模型彻底抽风返回了乱码，正则匹配不到 JSON，代码也不会崩溃，而是安全地返回一个空字典 {}，保证下游业务逻辑能够继续执行
    """
    if response:
        content = response.content # 获取回复的字段(响应体)
        match = re.search(r'\{.*\}', content)
        # print(f'match:{match}')
        print('----------------------------')
        if match:
            cleaned_json = match.group(0)
            print(f'cleaned_json:{cleaned_json},types:{type(cleaned_json)}')
            data = json.loads(cleaned_json)
        else:
            print("未找到有效的 JSON 数据！")
    return data


