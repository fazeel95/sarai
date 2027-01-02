import asyncio
import sys

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from srv.agents.discovery.discover import State, read_limits, results, search_and_rank
from srv.config import get_settings

RULES = ("You are a product discovery assistant. "
         "For any product request, call search_store. "
         "For a greeting, reply briefly without calling it.")


# Search tool
def search_tool(question: str):

    @tool(return_direct = True)
    async def search_store(query: str) -> str:
        """To search the store and query only the product words without price or delivery keywords."""
        state = State(question = question, query = query, limits = read_limits(question))
        search_results = await search_and_rank(state)
        
        return results(search_results["products"])

    return search_store


async def run_agent(question: str) -> list:
    llm = ChatOllama(model = "qwen3:4b", base_url = get_settings().ollama_url, temperature = 0, reasoning = True, num_ctx = 8192)

    agent = create_agent(model = llm, tools = [search_tool(question)], system_prompt = RULES)

    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]}, {"recursion_limit": 6})
    
    return result["messages"]


async def main() -> None:
    messages = await run_agent(sys.argv[1])

    for message in messages:
        for call in getattr(message, "tool_calls", []):
            print(f"[tool] {call['name']} {call['args']}")

    print("\n" + messages[-1].content)


if __name__ == "__main__":
    asyncio.run(main())