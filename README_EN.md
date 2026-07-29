
# 🤖 Agent Sweep Engine

> **Agent Sweep Engine** is a consumer-facing (ToC) intelligent customer service system designed to provide full-lifecycle smart services for robotic vacuum cleaner users. Built on **Agentic RAG** (Agent-driven Retrieval-Augmented Generation) technology, it not only accurately answers pre-sales and after-sales questions but also generates personalized usage reports and optimization suggestions by deeply analyzing device data.

---

## 📖 Project Introduction

### 📌 Background and Vision
In the era of AI advancing towards "Embodied AI," robotic vacuums, as one of the most representative intelligent agents in the home, are facing a transformation from "smart tools" to "smart companions."

Currently, users have a strong need for instant communication throughout the entire product lifecycle (from pre-purchase function inquiries to post-purchase maintenance and optimization). Traditional customer service models are slow to respond and have fragmented knowledge, making it difficult to meet user expectations for one-stop, intelligent services.

**Agent Sweep Engine** is committed to building a new generation of embodied intelligent service hubs. It goes beyond the scope of traditional Q&A bots, using an advanced Agent architecture with multi-task collaboration capabilities at its core. It achieves a service upgrade from "passive response" to "proactive care," giving every physical intelligent agent that works hard in the physical world its own exclusive "voice" and "brain" in the digital world.

### 🚀 Core Features

#### 1. Intelligent Q&A Service
- **Pre-sales Consultation**: Handles purchase decision questions such as product functions, price comparisons, and cost-performance analysis.
- **After-sales Support**: Resolves usage issues like operation guidance, troubleshooting, and daily maintenance.
- **Technical Assurance**: Uses RAG technology to retrieve accurate information from the knowledge base, ensuring timely, reliable responses and reducing hallucinations.

#### 2. Usage Reports and Optimization Suggestions
- **Data Insights**: For purchased users, it automatically analyzes the robotic vacuum's usage data (e.g., cleaning frequency, consumable status, error logs).
- **Personalized Reports**: Generates customized reports summarizing usage conditions.
- **Optimization Suggestions**: Provides suggestions like cleaning schedule adjustments and part replacement reminders to help users maximize product value.

### 💡 Technical Highlights
- **Agentic RAG Architecture**: Combines retrieval and generation technologies to enhance answer accuracy, with autonomous decision-making and execution capabilities.
- **Multi-task Integration**: A single Agent handles both Q&A and report generation, reducing system complexity and improving efficiency.
- **User-Friendly Design**: Designed for C-end users, providing a simple interaction interface (text/voice) suitable for various scenarios.
- **Continuous Learning Mechanism**: Dynamically optimizes the knowledge base and model through user feedback to achieve service iteration and upgrades.

### 🌟 Application Value
- **Enhanced Experience**: Rapid response, one-stop solution for needs.
- **Cost Reduction**: Automated customer service processes, reducing manual workload.
- **Increased Stickiness**: Promotes long-term user loyalty through personalized value-added services.

---

## 🏗️ Project Architecture
```
agent-sweep-engine/
├── Agent/                  # [Core] Agent module (implemented based on ReAct pattern)
├── bert-base-chinese/      # [Model] BERT model files required for evaluation
├── Chroma/                 # [Data] Local storage path for the vector database (ChromaDB)
├── Configs/                # [Config] Project configuration files (e.g., model parameters, RAG settings)
├── data/                   # [Data] Raw dataset path (used for building the knowledge base)
├── Eval/                   # [Test] Validation dataset (used for evaluating model performance)
├── Models/                 # [Architecture] Model factory module (responsible for loading and managing LLMs and Embedding models)
├── prompts/                # [Prompts] Prompt module (stores System Prompts and various task Prompts)
├── Results/                # [Output] Path for saving run results
├── Tests/                  # [Test] Functional test scripts
├── Tools/                  # [Tools] Toolset module (includes RAG retrieval tools and report generation tools)
├── Utils/                  # [Utils] General utility function library
│
├── app.py                  # [Service] Flask server entry point (provides API interfaces)
├── app_test.py             # [Client] Flask client test script
├── app_web_gradio.py       # [UI] Gradio Web UI launch script
├── app_web_streamlit.py    # [UI] Streamlit Web UI launch script
├── evals.py                # [Eval] Project evaluation module (calculates metrics like accuracy, recall, etc.)
│
├── output.txt              # [Log] Temporary output or log file
├── README.md               # [Doc] Project documentation
├── requirements.txt        # [Dependency] Python project dependency list
└── stopwords.txt           # [Resource] Stopword list (used for text processing)
```

## 📂 Directory Structure Analysis

This project adopts a modular design with clear logical layers, facilitating secondary development and maintenance. The functions of the core directories are as follows:

### 🧠 Core Logic Layer
- **`Agent/` (Brain)**: The decision-making center of the project. It implements the **ReAct** (Reasoning + Acting) logic framework, responsible for understanding user intent, planning task paths, and deciding when to call external tools.
- **`Tools/` (Hands and Feet)**: The execution units of the project. It encapsulates specific atomic capabilities, mainly including:
    - **RAG Retrieval**: Accurately finds relevant knowledge from the vector database.
    - **Report Generation**: Analyzes device data and generates structured reports.
- **`Models/` (Model Factory)**: Designed with a factory pattern, decoupling the model calling logic. It supports flexibly switching between different base large models (e.g., Qwen, Llama) and vector embedding models without modifying business code.

### 💾 Data and Knowledge Layer
- **`data/`**: Raw knowledge base materials (raw materials).
- **`Chroma/`**: The storage path for vector indexes after Embedding processing (finished product), used to accelerate semantic retrieval.
- **`prompts/`**: Centrally manages prompt templates for large models. Separating Prompts from code makes it convenient to independently debug and optimize model instructions without changing the code logic.

### 🖥️ Application and Interaction Layer
The project provides multi-end adaptation interaction entry points to meet different scenario needs:
- **`app.py`**: A Flask-based backend API service, suitable for backend integration or Postman interface testing.
- **`app_web_gradio.py` / `app_web_streamlit.py`**: Web UIs built on Gradio and Streamlit respectively, suitable for quickly setting up front-end demo interfaces to intuitively display system effects.

### 📊 Evaluation and Testing Layer
- **`evals.py`**: Automated evaluation script.
- **`Eval/` & `bert-base-chinese/`**: Contains validation datasets and a dedicated BERT evaluation model. Used to quantitatively evaluate the answer quality of the RAG system (e.g., accuracy, relevance, recall, etc.), ensuring system effects are measurable.

---

## 🛠️ Environment Setup

### 1. Create Conda Virtual Environment
```
conda create -n agent_se python=3.10
conda activate agent_se
```

### 2. Install Project Dependencies
Please install dependencies in a Python >= 3.10.0 environment:
```
pip install -r requirements.txt
```

`requirements.txt` content:
```
chromadb==1.0.15
click==8.2.1
fastapi==0.135.1
Flask==3.1.1
GitPython==3.1.45
gradio==4.44.0
jieba==0.42.1
Jinja2==3.1.6
joblib==1.5.2
langchain==0.3.27
langchain-community==0.3.27
langchain-core==0.3.72
langchain-ollama==0.3.6
langchain-text-splitters==0.3.9
langsmith==0.4.8
Markdown==3.8.2
markdown-it-py==3.0.0
MarkupSafe==2.1.5
matplotlib==3.10.7
numpy==1.26.4
ollama==0.5.1
onnxruntime==1.22.1
pandas==2.3.1
pillow==10.4.0
protobuf==6.31.1
pydantic==2.11.7
pyparsing==3.2.5
pypdf==5.9.0
PyPika==0.48.9
PyYAML==6.0.2
requests==2.32.4
rich==14.1.0
rouge_score==0.1.2
safehttpx==0.1.7
safetensors==0.5.3
scikit-learn==1.7.2
scipy==1.15.3
sentencepiece==0.2.1
streamlit==1.51.0
tokenizers==0.21.2
torch==2.7.0
torchvision==0.22.0
tqdm==4.67.1
transformers==4.55.2
tzdata==2025.2
urllib3==2.5.0
uvicorn==0.35.0
```

### ⚙️ 3. Core Tech Stack and Configuration
**This project is primarily built on the LangChain framework and the Qwen (Tongyi Qianwen) large model.**

#### (1) LLM Management Tool: Ollama
**The project uses Ollama for local large model management and deployment.**
Reference Documentation:
- **[Chatbot Project] [4. Installation and Use of Ollama](https://blog.csdn.net/zhoupenghui168/article/details/157841824)**
- **[Chatbot Project] [5. Quickly Build ChatBot with ChatBox and Ollama](https://blog.csdn.net/zhoupenghui168/article/details/157843765)**
- **[Chatbot Project] [7. Implement ChatBot with Ollama and Streamlit](https://blog.csdn.net/zhoupenghui168/article/details/158036131#t7)**

#### (2) LLM Development Framework: LangChain
**Reference Documentation: [AI LLM Application Development] [Basics] [7. LangChain Basics Introduction](https://blog.csdn.net/zhoupenghui168/article/details/16224587)**

Basic Installation:
```
pip install openai langchain modelscope
```

#### (3) LLM Service: Alibaba Cloud Bailian
The project integrates with the Alibaba Cloud Bailian platform to obtain powerful model capabilities (e.g., Qwen series).
Platform Address: **[Alibaba Cloud Bailian Console](https://bailian.console.aliyun.com/#/home)**
Configuration Requirements: API Key and Secret Key must be applied for in advance.

#### (4) Core Technical Principles
**RAG (Retrieval-Augmented Generation): Solving knowledge timeliness and hallucination issues in large models.**
Reference Projects:
- **[AI LLM Application Development] [Project Practice] [13. RAG Smart Q&A Project - (1) Project Introduction & Architecture & Environment Configuration](https://blog.csdn.net/zhoupenghui168/article/details/162518685)**
- **[Logistics Industry Information Consultation RAG System](https://blog.csdn.net/zhoupenghui168/article/details/162247139)**
- **[Core Technology of Large Models: RAG Explanation](https://blog.csdn.net/zhoupenghui168/article/details/163173319)**

**ReAct & Agentic RAG:**
**[Empowering models with reasoning and acting capabilities.](https://blog.csdn.net/zhoupenghui168/article/details/163196149)**
Reference Articles:
- **Core Technology of Large Models: ReAct and Agentic RAG Explanation**

## Agent Sweep Engine Related Operation Blogs:
- **[Agent Sweep Engine Project](https://blog.csdn.net/zhoupenghui168/article/details/163142616)**
- **The download link for the bert-base-chinese model is: https://pan.baidu.com/s/1zjuhovIH3t-Qjt1PCZHXpg?pwd=zayz. The extraction code is: zayz**