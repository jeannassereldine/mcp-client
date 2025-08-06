import asyncio
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

# connect to mcp server
client = MultiServerMCPClient(
    {
        "weather": {
            "command": "uv",
            "args": ["run", "weather.py"],
            "cwd": "/Users/jean/Desktop/mcp/mcp-server",
            "transport": "stdio",
        },
    }
)

tools = asyncio.run(client.get_tools())  # it will not work inside Jupyter notebook, put it inside async function

def call_model(state: MessagesState):
    response = model.bind_tools(tools).invoke(state["messages"])
    return {"messages": response}

def build_graph():
    builder = StateGraph(MessagesState)
    builder.add_node(call_model)
    builder.add_node(ToolNode(tools))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")
    graph = builder.compile()
    return graph
    

async def main(graph):
    messages = "what's the weather in san francisco?" 
    response = await graph.ainvoke({"messages": messages })
    print_result(messages,response)
 
 
def print_result(messages,response):
    print("messages: ", messages)
    last_message = response["messages"][-1]
    last_content = last_message.content
    print("Ai response: ", last_content)
       
def drawGraph(graph):
    with open("graph.png", "wb") as f:
        f.write(graph.get_graph().draw_mermaid_png())

if __name__ == "__main__":
    graph = build_graph()
    drawGraph(graph)
    asyncio.run(main(graph))