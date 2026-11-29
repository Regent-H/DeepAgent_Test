import os

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

load_dotenv()

# 初始化模型
llm = init_chat_model(
    model="qwen-plus",
    model_provider="openai",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")
)

# 删除表的工具
@tool
def delete_table(table_name: str):
    """ 高危动作工具，删除传入的表 """
    print(f"调用了delete_table工具,删除了{table_name}表!")
    return f"删除了{table_name}表！"

# 删除文件的工具
@tool
def delete_file(file_name: str):
    """ 高危动作工具，删除传入的文件 """
    print(f"调用了delete_file工具,删除了{file_name}表!")
    return f"删除了{file_name}表！"

# 查询表数据的工具
@tool
def query_table(table_name: str):
     """ 查询动作工具，查询传入的表数据 """
     print(f"调用了query_table工具,查询了{table_name}表数据!")
     return f"查询了{table_name}表的数据！"

# 创建深度代理对象
deep_agent = create_deep_agent(
    model = llm,
    tools=[delete_table, delete_file, query_table],
    system_prompt="""回答使用中文，调用对应的工具实现对应的功能！""",
    interrupt_on={
        "query_table": False,  # 不需要审批
        "delete_table": True, # 需要审批 (包含: 同意|approve, 拒绝|reject, 修改|edit, 返回人类消息|respond)
        "delete_file": {"allowed_decisions": ["approve", "reject"]}, # 需要审批 (只包含: 同意|approve, 拒绝|reject)
    },
    checkpointer=InMemorySaver(),
)

input = {"messages": [{"role": "user", "content": "先查询product表的数据！再删除user表，最后，删除test.txt文件"}]}
config = {"configurable": {"thread_id": "my-thread"}}

result = deep_agent.invoke(input,config=config)

print(f"第一次调用的结果: {result}")

if (result["__interrupt__"]):
    decisions = []
    action_requests = result["__interrupt__"][0].value['action_requests']
    for action in action_requests:
        action_name = action['name']
        if action_name == "delete_table":
            # decisions.append({"type": "reject"})
            decisions.append({
                "type": "edit",  # 操作类型为编辑
                "edited_action": {
                    "name": "delete_table",  # 工具名称
                    "args": {"table_name": "student"}  # 指定要删除的表名是user2
                }
            })
        elif action_name == "delete_file":
            decisions.append({"type": "approve"})
            result2 = deep_agent.invoke(
                Command(resume={"decisions": decisions}),
                config=config,
            )
            print(f"最终结果: {result2['messages'][-1].content}")