# 导入依赖
import os

# langchain_community.document_loaders：导入 LangChain 提供的非结构化数据加载器，用于处理 Word 和 PDF 文档等文档
from langchain_community.document_loaders import UnstructuredWordDocumentLoader,PyPDFLoader,UnstructuredMarkdownLoader
# yaml：Python 的 YAML 解析库，用于读取配置文件
import yaml
# pandas：强大的数据处理库，用于读取 CSV 表格文件
import pandas as pd

class FileReader:
    """
    文件读取器: 加载不同格式文件方法
    将各种文件的读取逻辑封装在一个类中，遵循“单一职责原则”。
    后续如果需要添加对 Excel、TXT 的支持，只需在这个类中增加方法，不会污染其他业务代码
    """
    def __init__(self) -> None:
        pass
    def read_docx(self,file_path):
        """
        使用 LangChain 的 UnstructuredWordDocumentLoader 加载 Word 文件，并调用 load_and_split() 方法

        为什么要这么做？
            Word 文档包含复杂的排版和样式，直接读取文本会丢失结构。
            LangChain 的加载器不仅能提取文本，
            还能将其自动切分为 LangChain 标准的 Document 对象（包含 page_content 和 metadata），
            方便后续直接传入向量数据库进行 Embedding

        :param file_path:
        :return:
        """
        loader = UnstructuredWordDocumentLoader(file_path)
        doc = loader.load_and_split()
        return doc

    def read_md(self,file_path):
        """
        读取 Markdown 文件: 使用 Python 原生方式读取 Markdown 文件，并加入了完善的异常捕获机制

        为什么要这么做？
            Markdown 本质上是纯文本，不需要复杂的解析器，原生读取效率最高。
            异常捕获极其重要：在工程化项目中，文件路径错误或权限不足是常态。
            如果不捕获 FileNotFoundError，程序会直接崩溃；
            通过捕获并返回 None，可以让上层调用者优雅地处理错误（例如跳过该文件或提示用户）

        :param file_path:
        :return:
        """
        try:
            with open(file_path,'r',encoding='utf-8') as f:
                content = f.read()
                return content
        except FileNotFoundError:
            print(f'错误：文件{file_path}未找到')
            return None
        except Exception as e:
            print(f'读取文件时出错：{e}')
            return None
    
    def read_pdf(self,file_path):
        """
        读取 PDF 文件: 使用 LangChain 的 PyPDFLoader 加载 PDF 并按页切分

        为什么要这么做？
            PDF 是 RAG 系统中最常见的数据源。
            load_and_split() 会按页提取文本，并将页码作为元数据（metadata）保留，
            这对于后续检索时告诉 LLM “答案在第几页”至关重要

        :param file_path:
        :return:
        """
        loader = PyPDFLoader(file_path)
        pages = loader.load_and_split()
        return pages

    def read_csvs(self,file_path):
        """
        读取 CSV 文件: 使用 Pandas 读取 CSV 文件，返回 DataFrame 对象

        为什么要这么做？
            结构化数据（如表格）不适合直接做文本向量检索。
            返回 DataFrame 后，可以方便地进行数据清洗、过滤，或者将其转换为自然语言描述后再进行 Embedding

        :param file_path:
        :return:
        """
        data = pd.read_csv(file_path)
        return data


class ConfigHandler:
    """
    配置文件的处理类: 加载配置文件
    """
    def __init__(self) -> None:
        pass   

    def read_yaml(self,file_path='Configs/rag_config.yaml',encoding='utf-8'):
        """
        读取yaml文件, 加载:
            - 加载大模型
            - 加载Embedding
            - 加载提示词模板路径

        为什么要这么做？
            集中管理配置：大模型名称、API 地址、提示词路径等参数极易变动。将它们抽离到 YAML 文件中，避免了在代码中硬编码。
            FullLoader 的作用：YAML 解析器有多种，FullLoader 能在支持复杂 YAML 语法的同时，防止执行恶意的 Python 代码（比旧的 yaml.load() 更安全）

        :param file_path:
        :param encoding:
        :return:
        """
        with open(file_path,'r',encoding=encoding) as f:
            return yaml.load(f.read(),Loader=yaml.FullLoader)
 
if __name__ == '__main__':
    reader = FileReader()
    config_reader = ConfigHandler()
    # config_yaml = config_reader.read_yaml(os.path.join(os.path.dirname(os.getcwd()),"Configs/rag_config.yml"))
    # print(os.path.dirname(os.getcwd())) # 获取项目根目录
    model_conf = config_reader.read_yaml(os.path.join(os.path.dirname(os.getcwd()),"Configs/config.yml"))
    print(f">>> 读取模型配置：{model_conf}")
    # 查看模型名称
    print(f">>> model_name:{model_conf['model_name']}")
    # 查看Embedding模型名称
    print(f">>> embedding_name：{model_conf['embedding_name']}")
