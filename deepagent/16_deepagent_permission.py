import os

from deepagents import create_deep_agent, FilesystemPermission
from deepagents.backends import FilesystemBackend
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

llm = init_chat_model(
    model="qwen-plus",
    model_provider="openai",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")
)

deep_agent = create_deep_agent(
    model=llm,
    backend=FilesystemBackend(root_dir="./agent_workspace",virtual_mode=True),
    permissions=[
        FilesystemPermission(
            operations = ["read","write"],
            paths = ["/allow_dir/**"],
            mode = "allow"
        ),
        FilesystemPermission(
            operations = ["read","write"],
            paths = ["/**"],
            mode = "deny"
        )
    ]
)

print("=== 测试：智能体只读权限 ===")

# 测试1：允许目录的读写操作 → 成功
result = deep_agent.invoke({
    "messages": [{
        "role": "user",
        "content": "在 /allow_dir 下, 读取a1.txt, 同时创建 a2.txt,并在文件中写入：aaaaa"
    }]
})
print(f"读取结果：{result['messages'][-1].content}")

# 测试2：禁止外部目录的读写操作 → 拒绝
result2 = deep_agent.invoke({
    "messages": [{
        "role": "user",
        "content": "在/test_dir下创建a3.txt, 写入内容’学习无止境...‘"
    }]
})
print(f"读取结果2：{result2['messages'][-1].content}")