import os

from deepagents import create_deep_agent, CompiledSubAgent
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

# 创建模型对象
llm = ChatOpenAI(
    model = "qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
)

# 创建查询天气信息的工具
def get_weather(city: str) -> str:
    """查询天气信息的工具"""
    return f"{city}的天气是晴转多云。"

# 创建langchain的单智能体
chain_agent = create_agent(
    model= llm,
    tools=[get_weather]
)

# 将agent通过CompileSubAgent转换为子智能体
weather_agent = CompiledSubAgent(
    name="sub_agent",
    description="子智能体调用工具查询天气",
    runnable=chain_agent
)

# 定义计算助手子agent
math_agent = {
    "name": "math_agent",
    "description": "一个用于处理数学计算的助手",
    "system_prompt": "你是一个严谨的数学助手，回答用户所有的数学计算问题",
}

# 定义翻译助手子agent
translate_agent = {
    "name": "translate_helper",
    "description": "一个中英相互翻译助手",
    "system_prompt": "你是一个中英想到翻译助手，如果是中文翻译为英文，反之翻译为中文",
}

# 创建深度代理对象
deep_agent = create_deep_agent(
    model = llm,
    system_prompt="你是一个强大的管家，将任务交给合适的子智能体处理",
    subagents = [weather_agent, math_agent, translate_agent],
)

result = deep_agent.invoke(
    {
        "messages":[
            {
                "role":"user",
                "content": "今天广州天气怎么样? 再计算123+234-99等于几？，同时将'好好学习，天天向上'翻译为英文"
            }
        ]
    }
)

#print(result)
print(result["messages"][-1].content)
