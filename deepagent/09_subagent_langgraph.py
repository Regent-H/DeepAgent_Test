import os

from deepagents import CompiledSubAgent, create_deep_agent
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from typing import TypedDict, Annotated, List

from langgraph.constants import START, END
from langgraph.graph import add_messages, StateGraph
from langgraph.graph.state import CompiledStateGraph

load_dotenv(override=True)

# 创建模型对象
llm = ChatOpenAI(
    model = "qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
)

# 创建状态
class MyState(TypedDict):
    messages: Annotated[list,add_messages]

# 创建节点
def process_node(state: MyState) -> MyState:
    print(f"----开始处理节点:{state}")

    return {
        "messages": [AIMessage(f"经过节点处理后的结果:原数据为:{state['messages'][-1].content}")],
    }

builder = StateGraph(MyState)

builder.add_node(process_node)

builder.add_edge(START,"process_node")
#builder.set_entry_point("process_node")
builder.add_edge("process_node",END)

graph = builder.compile()

# 将图对象转换为子智能体
weather_agent = CompiledSubAgent(
    name = "graph_agent",
    description = "子任务，可以调用天气工具，查询天气信息！!",
    runnable=graph
)

# 创建深度智能体
deep_agent = create_deep_agent(
    model = llm,
    system_prompt="你是一个智能助手，所有的业务动作，你不要亲自做，都使用subagent进行处理！",
    subagents = [weather_agent],
)

# 调用深度智能体对象
result = deep_agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "查询广州的天气！"
            }
        ],
    }
)

print(result)