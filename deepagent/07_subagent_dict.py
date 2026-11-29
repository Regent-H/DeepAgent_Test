import os

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

# 创建模型对象
llm = ChatOpenAI(
    model = "qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),

)

# 定义天气助手子agent
weather_agent = {
    "name": "weather_agent",
    "description": "一个天气预报助手",
    "system_prompt": "你是一个天气预报助手，统一回复：今天天气晴，温度25度",
}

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
                "content": "今天武汉天气怎么样? 再计算123+234-99等于几？，同时将'好好学习，天天向上'翻译为英文"
            }
        ]
    }
)

print(result["messages"][-1].content)