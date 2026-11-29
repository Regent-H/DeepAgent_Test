import os

from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

load_dotenv(override=True)

tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    return tavily_client.search(
        query=query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )
if __name__ == "__main__":
    print(internet_search("什么是langchain？"))