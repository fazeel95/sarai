import asyncio
import sys

from langgraph.graph import END, START, StateGraph
from srv.agents.discovery.discover import State, search_and_rank, results, search_query

builder = StateGraph(State)
builder.add_node("search", search_query)
builder.add_node("results", search_and_rank)
builder.add_edge(START, "search")
builder.add_edge("search", "results")
builder.add_edge("results", END)
graph = builder.compile()

async def main() -> None:
    state = await graph.ainvoke({"question": sys.argv[1]})
    print(f"searched: {state['query']!r}\n")
    print(results(state["products"]))


if __name__ == "__main__":
    asyncio.run(main())