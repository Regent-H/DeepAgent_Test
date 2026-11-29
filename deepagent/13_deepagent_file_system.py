import os

from dotenv import load_dotenv
from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from pathlib import Path
from deepagents.backends import FilesystemBackend, StateBackend, StoreBackend, CompositeBackend
from langchain_openai import ChatOpenAI

load_dotenv()

# 创建模型对象
llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")
)

# 1.创建工作区文件夹
agent_workspace_dir = Path("./agent_workspace").absolute()
if not agent_workspace_dir.exists():
    agent_workspace_dir.mkdir()

# 设置文件系统后端的Backend
file_backend = FilesystemBackend(root_dir="./agent_workspace", virtual_mode=True)



deep_agent = create_deep_agent(
    model=llm,
    tools=[],
    system_prompt="""
        你是一个智能助手，可以使用文件工具进行文件读写操作！但是只有在用户明确要求的情况下，你才可以创建文件!
    """,
    backend=file_backend,
)

result = deep_agent.invoke({
    "messages": [
        {"role": "user", "content": "帮我查询下python语言的介绍,并且帮我写到'python.txt'文件"}
    ]
})
print(f"最终结果: {result['messages'][-1].content}")

result2 = deep_agent.invoke({
    "messages": [
        {"role": "user", "content": "从文件中读取Python编程语言的详细介绍数据"}
    ]
})
print(f"最终结果2: {result2['messages'][-1].content}")