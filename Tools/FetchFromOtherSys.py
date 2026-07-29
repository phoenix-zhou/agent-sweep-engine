# 第三方系统中获取数据: 从第三方系统中获取数据

import sys
sys.path.append('../..')
sys.path.append('.')
sys.path.append('./')
from Utils.FileReader import FileReader
import pandas as pd
from datetime import datetime

# 函数签名与文档字符串
def fetch_data_from_external_systems(uuid=1001,info_dict={}):
    """
    根据传入的信息，从第三方系统中获取返回值
    定义了函数入口，接收 uuid（用户ID）和 info_dict（包含时间等过滤条件的字典），
    并提供了详细的 Docstring 说明参数类型和返回值格式

    为什么要这么做：
        大模型工具调用的标准范式：在 AI Agent 架构中，大模型需要知道这个函数是干什么的、需要什么参数。清晰的 Docstring 是大模型正确生成函数调用指令（Function Calling）的关键。
        默认值设计：给 uuid 设置默认值 1001，方便在开发或测试阶段不传参也能跑通代码，快速验证逻辑

    Args:
        uuid (int): 用户ID，示例：{"uuid":"1001"}
        info_dict(json):从query中提取的时间，如：{"时间":"2025-01"}

    Returns:
        result: 查询到的信息，list格式，示例：result = [[1001, '蓝天科技', '戴尔OptiPlex 7080', '台式机', 6899, 5, 34495, '2023-01-05', '张伟', '银行转账'], [1002, '星辰网络', '华为MateStation B520', '台式机', 5299, 3, 15897, '2023-01-06', '李娜', '信用卡']]
    """
    # print(f'info_dict in fetch_data_from_external_systems():{info_dict}')

    # 数据获取与条件过滤（核心业务逻辑）
    """
    为什么要这么做：
        模拟真实API的按需查询：在真实的第三方接口调用中，传递的参数越多，查询越精准，消耗的带宽和服务器资源越少。这里通过 if-else 实现了动态查询条件的拼接。
        Pandas 向量化操作：使用 (data['用户ID']==uuid) & (data['时间']==time) 而不是写 for 循环遍历，这是 Pandas 的底层 C 语言优化特性，在处理海量数据时性能极高。
        防御性编程：外部数据源（无论是文件还是真实的API）都是不可靠的。try-except 确保了即使文件不存在或格式错误，程序也不会直接崩溃退出，而是优雅地返回 None，让上层调用者（如大模型）能够根据错误信息做出下一步决策
    """
    result = None
    try:
        reader = FileReader()
        # 1.读取 CSV 文件模拟第三方数据源
        data = reader.read_csvs('data\query_from_others\query_data.csv') # 从第三方获取数据(云端数据格式等)
        # 2.判断 info_dict 中是否包含 "时间" 键
        if "时间" in info_dict.keys():
            # 3.如果有时间，则使用 Pandas 的多条件布尔索引（&）进行精确过滤
            time = info_dict['时间']
            result = data[(data['用户ID']==uuid) & (data['时间']==time)]
        else:
            # 4. 如果没有时间，则仅按 用户ID 过滤
            result = data[data['用户ID']==uuid]
    except Exception as e:
        # 5. 用 try-except 包裹整个流程，捕获异常并打印
        print(f'从第三方系统获取信息出错:{e}')
    return result
