import os

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

load_dotenv()

tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

def internet_search(query: str):
    """使用tavily进行网络搜索"""
    return tavily_client.search(query)

# 初始化一个LLM对象
llm = ChatOpenAI(
    model = "qwen-plus",
    api_key = os.getenv("DASHSCOPE_API_KEY"),
    base_url = os.getenv("DASHSCOPE_BASE_URL")
)

# 创建子智能体
tavily_agent = {
    "name" : "weather_agent",
    "description": "你是一个网络搜索助手",
    "system_prompt": "通过internet_search工具搜索结果",
    "tools": [internet_search],
}

# 创建深度代理对象
deep_agent = create_deep_agent(
    model = llm,
    system_prompt="你是一个强大的管家，你不要亲自处理任务，将任务交给researcher子智能体处理",
    subagents = [tavily_agent]
)

result = deep_agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "广州天气怎么样？以json的格式返回数据",
            }
        ],
    }
)

print(result['messages'][-1].content)