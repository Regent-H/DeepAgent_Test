import os

from deepagents import create_deep_agent, CompiledSubAgent
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

# 初始化一个LLM对象
llm = ChatOpenAI(
    model = "qwen-plus",
    api_key = os.getenv("DASHSCOPE_API_KEY"),
    base_url = os.getenv("DASHSCOPE_BASE_URL")
)

# 创建CODER智能体
coder_agent = create_deep_agent(
    model = llm,
    name = "coder_agent",
    system_prompt = """
你是CODER，高级Python工程师。

职责边界：
1. 你只负责直接写代码。
2. 不要再继续分派任务。
3. 输出最终答案时，直接给出可运行的 Python 代码字符串。
4. 除代码外，只允许加极少量必要说明。
        """.strip(),
)

# 将Coder转化为子智能体
coder_subagent = CompiledSubAgent(
    name="coder_subagent",
    description= "负责编写 Python 代码。所有实际编码任务都必须交给它。",
    runnable=coder_agent
)
# 创建Cto智能体
cto_agent = create_deep_agent(
        model=llm,
        subagents=[coder_subagent],
        name="cto_agent",
        system_prompt="""
你是 CTO，技术负责人。

职责边界：
1. 你负责理解 CEO 下发的需求，并拆解成具体编码任务。
2. 你不能亲自写代码。
3. 只要任务涉及编写 Python 代码，必须调用 coder 子代理。
4. 你的最终输出应当是 coder 返回的代码结果，不要自行改写为伪代码。
        """.strip(),
)
# 将CTO转化为智能体
cto_subagent = CompiledSubAgent(
    name="cto_subagent",
    description="不要亲自生成代码，必须调用子代理完成编码。",
    runnable=cto_agent
)

# 创建CEO主智能体
ceo_agent = create_deep_agent(
    model=llm,
    name="ceo_agent",
    # 关键修改：明确告诉CEO不要自己动手，必须找CTO
    system_prompt="""
        你是CEO，负责公司战略决策。
        注意：你严禁直接编写代码或操作文件！
        你必须将所有技术相关的开发任务委派给 'CTO' 处理。
        你的工作是验收 CTO 提交的结果。
    """,
    subagents=[cto_subagent]
)

result = ceo_agent.stream(
    {
        "messages":[
            {
                "role": "user",
                "content":"使用python实现冒泡排序，只用生成代码字符串即可！！"
            }
        ]
    },
    subgraphs = True
)

for chunk in result:
    print(chunk)
"""
print(result["messages"][-1].content)

for chunk in result:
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
"""