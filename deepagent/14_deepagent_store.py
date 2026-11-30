import os

from deepagents import create_deep_agent
from deepagents.backends import StoreBackend
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.store.memory import InMemoryStore

load_dotenv(override=True)

# 创建模型对象
llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")
)

store = InMemoryStore()

# 创建深度代理对象
deep_agent = create_deep_agent(
    model=llm,
    tools = [],
    system_prompt="""
    你要把用户的重要信息保存到user_profile.txt文件中！
    获取用户信息可以读取user_profile.txt文件！
    """,
    subagents=[],
    store = store,
    backend = StoreBackend(
        namespace=lambda runtime: ("storebackend_test",)
    ),
)


# 3. 测试时多次执行agent,配置不同的thread_id,先保存, 后读取
# 如果能得到前面保存的,说明实现的跨会话的数据共享功能
config_a  = {
    "configurable":{
        "thread_id":"a"
    }
}
config_b  = {
    "configurable":{
        "thread_id":"b"
    }
}

#第一遍执行
result_a = deep_agent.invoke(
    {
        "messages":[
            {"role":"user","content":"我是大风哥，我今年19岁！"}
        ]
    },
    config=config_a
)

print(f"第1次回复结果：{result_a['messages'][-1].content}")

data = store.search(("storebackend_test"),)
print("*"*100)
for item in data:
    print(f"key:{item.key},value:{item.value}")

#第二遍执行 -》 读取一些重要信息

result_b = deep_agent.invoke(
    {
        "messages":[
            {"role":"user","content":"我叫啥和我的年龄！"}
        ]
    },
    config=config_b
)

print(f"第2次回复结果：{result_b['messages'][-1].content}")