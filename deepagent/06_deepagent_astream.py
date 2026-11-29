import asyncio
import os

from typing import Literal

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

load_dotenv(override=True)


# 创建TavilyClient对象
tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

# 定义一个联网搜索工具函数
def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """使用 Tavily 进行联网搜索"""
    return tavily_client.search(
        query=query,
        max_results=max_results,
        topic=topic,
        include_raw_content=include_raw_content,
    )

# 初始化一个LLM对象
llm = ChatOpenAI(
    model = "qwen-plus",
    api_key = os.getenv("DASHSCOPE_API_KEY"),
    base_url = os.getenv("DASHSCOPE_BASE_URL")
)

# 创建DeepAgent对象
deep_agent = create_deep_agent(
        model=llm,
        tools=[internet_search],
        system_prompt="""你是一个助手，需要使用网络搜索工具来获取信息。
            请使用中文回答问题。
            """,
        #subagents=[],
    )

async def query_astream(query: str):
    result = deep_agent.astream({
        'messages':[
            {
                "role":"user",
                "content":query
            }
        ]
    })

    async for chunk in result:
        for key, value in chunk.items():
            if not value or "messages" not in value:
                continue
            last_message = value["messages"][-1]
            if key == "model":
                if last_message.tool_calls:
                    for tool in last_message.tool_calls:
                        print(f"----模型决定调用工具:{tool['name']},参数：{tool['args']}")
                elif last_message.content:
                    print(f"----模型总结输出结果：{last_message.content}")
            elif key == "tools":
                print(f"----调用{last_message.name}工具输出结果：{last_message.content}")

async def test_async_one():
    """同步执行多个任务"""
    await query_astream("人工智能最新资讯")
    await query_astream("智能体最新资讯")
    await query_astream("大模型最新资讯")
    await query_astream("显卡最新资讯")

async def test_async_two():
    """异步执行多个任务,asyncio.gather()"""
    task1 = query_astream("人工智能最新资讯")
    task2 = query_astream("智能体最新资讯")
    task3 = query_astream("大模型最新资讯")
    task4 = query_astream("显卡最新资讯")
    await asyncio.gather(task1, task2, task3, task4)

if __name__ == '__main__':
    #asyncio.run(test_async_one())
    asyncio.run(test_async_two())
