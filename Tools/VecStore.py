# 1.导入依赖与环境配置
# RecursiveCharacterTextSplitter 是 LangChain 中最常用的递归文本切分器，它能按段落、句子等语义边界切分，保证上下文完整
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# 旧的导入方式
from langchain_community.vectorstores import Chroma

import os
import sys

# 将多个相对路径加入系统路径，确保跨目录导入不会报错
sys.path.append('../..')
sys.path.append('.')
sys.path.append('../')

# 导入自定义的文件读取器和模型工厂中的嵌入模型
# FileReader读取各类文件格式(pdf,ppt,md,...)
from Utils.FileReader import FileReader, ConfigHandler
from Models.Factory import embed_model

# 2. 读取配置文件
reader = FileReader()
config_reader = ConfigHandler()
config_yaml = config_reader.read_yaml(os.path.join(os.getcwd(), "Configs/rag_config.yml"))
# config_yaml = config_reader.read_yaml("Configs/rag_config.yml")

# 3. VecStore 类：核心向量库构建器
class VecStore:
    """
    离线向量数据库的构建
    """
    def __init__(self, dir=config_yaml['DATA_PATH'], save_dir=config_yaml['CHROMA_PATH']) -> None:
        self.dir = dir # 原始文档存放目录
        self.save_dir = save_dir # ChromaDB 向量库持久化目录

    # 3.1 核心流程：获取数据库
    def get_db(self):
        """
        获取向量数据库
        :return:
        """
        # 加载文档
        documents = self.load_documents()
        # 文档切分
        chunks = self.split_text(documents)
        # 构建 ChromaDB（内部自动完成向量化和存储）
        # Chroma.from_documents 是一个“一站式”方法，它会在底层遍历所有的 chunks，
        # 调用 embed_model 将其转化为向量，然后存入本地数据库,这极大地简化了开发流程
        chroma_db = Chroma.from_documents(documents=chunks,embedding=embed_model,persist_directory=self.save_dir)
        return chroma_db

    # 3.2 文档加载逻辑
    def load_documents(self):
        """
        通过不同后缀的文档,调用FileReader类不同方法来加载文档
        实现了多模态数据的统一接入, 无论文件夹里有什么格式的文件，都能自动识别并转换为 LangChain 的 Document 对象列表
        :return:
        """
        files = os.listdir(self.dir)
        docs = []
        for file in files:
            file_path = os.path.join(self.dir, file)
            # 根据文件后缀分发到不同的读取方法
            if file.endswith('.docx'):
                txts = reader.read_docx(file_path)
            elif file.endswith('.pdf'):
                txts = reader.read_pdf(file_path)
            elif file.endswith('.csv'):
                df = reader.read_csvs(file_path)
                txts = df.values.tolist() # 将DataFrame转为列表
            else:
                # else: txts = [] 是一种防御性编程，防止遇到未知格式（如 .jpg）时程序崩溃
                txts = []  # 遇到不支持的格式跳过
            docs.extend(txts)
        return docs

    # 3.3 文本切分策略
    def split_text(self, documents):
        """
        为什么要这么做？
            chunk_size=300：对于中文文档，300 字符通常是一个句子或几个段落的长度，这个大小既能保证语义相对完整，又不会因为太长导致向量检索精度下降。
            chunk_overlap=100：这是极其重要的参数,它就像“上集回顾”，能防止关键信息（如主语、谓语）被恰好切断在两个 chunk 之间，极大提升了检索的召回率。
            add_start_index=True：方便后续溯源,当大模型给出答案时，可以告诉用户“答案出自文档的第 X 个字符处”

        :param documents:
        :return:
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300, # 每个文本块的最大字符数
            chunk_overlap=100, # 相邻文本块的重叠字符数
            length_function=len, # 使用 Python 原生 len 计算长度
            add_start_index=True, # 在元数据中记录该块在原文中的起始位置
        )
        # print(f'documents:{documents}')
        chunks = text_splitter.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
        return chunks

    # 3.4 持久化与加载
    def save_to_chroma(self, db):
        """
        向量数据库的构建（尤其是 Embedding 过程）是非常耗时和消耗算力的。通过 persist() 保存到本地后，
        下次启动服务时直接用 load_chroma() 读取即可，无需重新处理文档
        :param db:
        :return:
        """
        # ✅ 新版 langchain-chroma 在传入 persist_directory 后会自动持久化
        #         # 无需再手动调用 db.persist()，直接打印成功提示即可
        db.persist()  # 旧版: 持久化(保存向量到本地磁盘), 在新版中已被废弃
        print(f"Saved chunks to {config_yaml['CHROMA_PATH']}.")

    def load_chroma(self):
        """
        加载向量数据库
        :return:
        """
        db = Chroma(persist_directory=self.save_dir, embedding_function=embed_model)
        return db

# 4. 主程序入口
# db = vec.get_db()
if __name__ == "__main__":
    vec = VecStore()
    db = vec.get_db()  # 执行加载、切分、向量化全流程
    vec.save_to_chroma(db)  # 将结果保存到本地磁盘
