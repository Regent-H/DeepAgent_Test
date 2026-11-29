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
@tool(description="获取指定城市的实时天气")
def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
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
        subagents=[],
    )

result = deep_agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content":"今天广州花都天气怎么样？"
            }
        ]
    }
)

#print(result)
print(result["messages"][-1].content)
