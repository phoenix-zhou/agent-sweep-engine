# 1. 导入依赖与初始化数据源
# 导入 LangChain 核心的 RAG 链 RetrievalQA、大模型实例 llm 以及之前写好的向量库类 VecStore
from langchain.chains import RetrievalQA
from Models.Factory import llm
from Tools.VecStore import VecStore

# 检索操作

# 实例化 VecStore 并调用 load_chroma() 方法，从本地磁盘加载已经持久化好的 ChromaDB 数据库对象 db
# 获取向量数据库
vec = VecStore()
# 加载数据
db = vec.load_chroma()

# 2. 封装 RAG 问答函数
def rag_qa(query):
    """
    定义了接收用户提问（query）的函数
        RetrievalQA.from_chain_type：这是 LangChain 提供的高级封装，它自动完成了“将问题向量化 -> 在 ChromaDB 中搜索 -> 将搜索结果拼接 -> 塞入 Prompt -> 交给 LLM”这一整套繁琐的流程
        chain_type="stuff"：指定了文档合并策略
        db.as_retriever()：将向量数据库转换为 LangChain 标准的检索器接口
        qa.run(query)：执行整个 RAG 链路并返回结果

    为什么要这么做？
        chain_type 的选择至关重要：
            stuff（当前使用）：最简单、最常用。把所有检索到的文本块拼成一个长字符串，一次性塞给大模型。优点：只需调用一次 LLM，速度快；缺点：受限于大模型的上下文窗口（Token 限制），如果检索内容太多会报错。
        map_reduce：
            先让 LLM 分别总结每个检索到的文档块，最后再让 LLM 总结这些摘要。优点：能处理海量文档；缺点：需要多次调用 LLM，速度慢，且容易丢失细节。
        refine：
            逐个读取文档，不断迭代更新答案。优点：适合需要综合长篇大论的场景；缺点：极慢，且容易出现“遗忘”前面的内容。
        map_rerank：
            让 LLM 对每个文档打分，取最高分。优点：答案最精准；缺点：同样需要多次调用 LLM。
        封装为函数：
            将 rag_qa 封装后，它就可以作为一个标准的 Python 函数，被后续封装成 LangChain 的 StructuredTool，从而让 ReAct Agent 能够调用它进行知识问答

    :param query:
    :return:
    """
    qa = RetrievalQA.from_chain_type(
        llm=llm, # 加载大模型
        # map_reduce:单独发送给LLM，生成摘要；
        # refine:迭代处理文档；
        # map_rerank：让LLM对每个文档单独给出一个答案和置信度分数，重排，取置信度最高的文档
        # stuff:将检索到的文档都给LLM让他生成答案
        chain_type="stuff", # 链的类型
        retriever=db.as_retriever() # 使用.as_retriever检索器进行 数据库检索
    )
    response = qa.invoke(query)
    return response