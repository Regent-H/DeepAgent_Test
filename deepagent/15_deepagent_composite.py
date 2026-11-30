from deepagents import create_deep_agent
from deepagents.backends import StoreBackend, FilesystemBackend, CompositeBackend
from langchain.chat_models import init_chat_model
from langgraph.store.memory import InMemoryStore
from dotenv import load_dotenv
import os
from pathlib import Path

from openai.types import ChatModel

load_dotenv()

llm = init_chat_model(
    model="qwen-plus",
    model_provider="openai",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")
)

# 准备用于内存存储的对象
store_backend= InMemoryStore()
# 准备用于混合后端存储的对象
composite_backend = CompositeBackend(
    # 默认用文件存储
    default=FilesystemBackend("./agent_workspace", virtual_mode=True),
    # 以下路由使用内存存储
    routes={
        "/store": StoreBackend(
            namespace= lambda runtime: ("composite_test", )
        )
    }
)
main_agent = create_deep_agent(
    model=llm,
    tools=[],
    system_prompt="""你是一个智能助手。
    - 普通文件：直接写入文件名（如 `report.txt`），保存到本地工作区。
    - 重要记忆：写入 `/store/` 目录（如 `/store/profile.txt`），保存到store指定的存储方式中。
    """,
    store=store_backend, # 配置内存存储
    backend=composite_backend # 配置混合后端存储
)

# 运行 Agent 测试
config = {"configurable": {"thread_id": "thread_composite"}}
config2 = {"configurable": {"thread_id": "thread_composite2"}}

result = main_agent.invoke({
    "messages": [{
        "role": "user",
        "content": """1. 创建本地文件 local.txt，内容'本地文件内容数据...'。
                      2. 创建文件 /store/memory，内容'重要记忆内容数据...'。"""
    }]
}, config=config)

print("Agent 回复:", result["messages"][-1].content)

# 读取混合存储中的内存存储数据
data = store_backend.search(("composite_test",))
for item in data:
    print(f"key={item.key},value={item.value}")

# 通过agent读取数据
result2 = main_agent.invoke({
    "messages": [{
        "role": "user",
        "content": "读取local.txt文件内容"
    }]
}, config=config2)

print("Agent 回复2: ", result2["messages"][-1].content)

result3 = main_agent.invoke({
    "messages": [{
        "role": "user",
        "content": "读取内存存储/store/memory的内容"
    }]
}, config=config2)

print("Agent 回复3: ", result3["messages"][-1].content)