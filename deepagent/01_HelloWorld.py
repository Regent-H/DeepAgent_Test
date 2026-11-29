import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

llm = ChatOpenAI(
    model = "qwen-plus",
    api_key = os.getenv("DASHSCOPE_API_KEY"),
    base_url = os.getenv("DASHSCOPE_BASE_URL")
)

result = llm.invoke(
    [
        {
            "role":"system",
            "content":"你是一个天气预报助手"
        },
        {
            "role":"user",
            "content":"今天广州花都天气怎么样?"
        }

    ]
)
print(result.content)