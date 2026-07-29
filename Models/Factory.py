# 导入 langchain_ollama：这是 LangChain 连接本地 Ollama 服务的专用库
from langchain_ollama import ChatOllama, OllamaEmbeddings
import os
import sys
# 调用Utils中的文件读取操作
from Utils.FileReader import ConfigHandler

# sys.path.append(...)：这是一个关键的路径操作。它把当前工作目录的父目录加入到 Python 的模块搜索路径中
# 为什么要这么做？
# 通常在项目开发中，代码可能分层级存放（如 Project/Agent/main.py）。
# 如果不添加路径，Python 可能找不到 Utils 文件夹下的工具类。这行代码确保了跨目录导入的可行性
sys.path.append(sys.path.append(os.path.dirname(os.getcwd())))


"""
ConfigHandler()：调用自定义的工具类来读取文件。
read_yaml(...)：读取 config.yml 文件。YAML 是一种非常流行的配置文件格式，比 JSON 更易读。
model_conf：读取后得到一个字典，结构如注释所示：{'model_name': '...', 'server_url': '...'}

为什么要这么做？
解耦：将“配置”与“代码”分离。如果你想把模型从 deepseek 换成 llama3，
只需要改 config.yml 文件，而不需要动这行 Python 代码，降低了维护成本
"""
# 初始化配置处理器实例
config_reader = ConfigHandler()
# 读取模型配置文件，解析YAML格式的配置内容
# os.path.join 用于拼接路径，确保在不同操作系统（Windows/Linux）下路径分隔符正确
model_conf = config_reader.read_yaml(os.path.join(os.getcwd(), "Configs/config.yml"))
"""
{   
    'model_name': 'deepseek-v3.1:671b-cloud', 
    'embedding_name': 'bge-m3:latest', 
    'server_url': 'http://127.0.0.1:11434', 
    'reporter_prompt_path': 'prompts/report_prompt.txt'
}
"""
# print(model_conf)

class ChatModelFactory: # 这里有一个继承BaseChatModel, 只是这里没有写而已
    """
    聊天模型工厂类，用于创建和管理聊天模型实例
    这是一个标准的工厂模式。它封装了 ChatOllama 的创建过程。
    __init__ 中预先读取了 base_url，这样创建模型时就不需要每次都传地址。
    get_model 方法返回一个可以直接调用的 LLM 对象。

    为什么要这么做？
        统一管理：如果未来需要给模型添加通用参数（如 temperature=0.7, timeout=60），
        只需要改这里，所有调用这个工厂的地方都会自动生效
    """
    def __init__(self) -> None:
        """
        初始化聊天模型工厂
        """
        self.base_url = model_conf['server_url']

    def get_model(self):
        """
        获取聊天模型实例
        可以使用ChatOllama, OpenAI, .chat.completion
        Returns:
            ChatOllama: 配置好的聊天模型实例
        """
        llm = ChatOllama(model=model_conf['model_name'], base_url=self.base_url)
        return llm


class EmbeddingModelFactory: # 这里有一个继承BaseEmbeddingModel, 只是这里没有写而已
    """
    嵌入模型工厂类，用于创建和管理嵌入模型实例
    """
    def __init__(self) -> None:
        """
        初始化嵌入模型工厂
        """
        self.base_url = model_conf['server_url']

    def get_model(self):
        """
        获取嵌入模型实例
        为什么要这么做？
            职责分离：聊天模型（生成文本）和嵌入模型（将文本转为向量）通常是两个不同的模型文件。
            分开管理可以避免混淆，也方便独立升级其中一个

        Returns:
            OllamaEmbeddings: 配置好的嵌入模型实例
        """
        embeddings = OllamaEmbeddings(model=model_conf['embedding_name'], base_url=self.base_url)
        return embeddings

llm = ChatModelFactory().get_model()
embed_model = EmbeddingModelFactory().get_model()
