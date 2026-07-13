import streamlit as st
import asyncio
import traceback
from concurrent.futures import ThreadPoolExecutor
import os
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent as create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

st.set_page_config(page_title="Supply Chain Risk Assistant", layout="wide")
st.title("📦 Supply Chain Risk Assistant")

# Load environment variables from .env
load_dotenv()
api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    st.error("Anthropic API key not found in .env. Please add ANTHROPIC_API_KEY to your .env file.")
    st.stop()

# Ensure the Anthropic key is available in the process env
os.environ["ANTHROPIC_API_KEY"] = api_key

# Sidebar: allow selecting model name (override via env var or UI)
default_model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
model_name = st.sidebar.text_input("Anthropic Model", value=default_model)

# Initialize Conversation Memory
if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = MemorySaver()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "session_1"
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I am your Supply Chain Risk Assistant. Ask me about orders, inventory, or shipment delays."}]

# Render previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Async function to communicate with MCP Server and Agent
async def process_query(prompt: str, checkpointer, thread_id: str, model_name: str):
    # Setup MCP Server connection using standard I/O
    server_params = StdioServerParameters(
        command="python",
        args=["mcp_server.py"],
        env={**os.environ}
    )
    
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            
            # Load tools dynamically from the MCP Server
            tools = await load_mcp_tools(session)
            
            # Initialize LangChain model
            llm = ChatAnthropic(model=model_name, temperature=0)
            
            # Create LangGraph ReAct agent with Memory
            agent = create_react_agent(
                llm,
                tools=tools,
                checkpointer=checkpointer
            )
            
            # Execute Agent
            config = {"configurable": {"thread_id": thread_id}}
            inputs = {"messages": [HumanMessage(content=prompt)]}
            response = await agent.ainvoke(inputs, config=config)
            
            return response["messages"][-1].content

# Handle User Input
prompt = st.chat_input("E.g., Why is order ORD-205 delayed?")

if prompt:
    # Render user prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # Generate and render assistant response
    with st.chat_message("assistant"):
            with st.spinner("Analyzing supply chain tools..."):
                # Capture needed session state here and pass into background
                checkpointer = st.session_state.checkpointer
                thread_id = st.session_state.thread_id

                def _run_query(p, cp, tid, mname):
                    return asyncio.run(process_query(p, cp, tid, mname))

                with ThreadPoolExecutor(max_workers=1) as _ex:
                    future = _ex.submit(_run_query, prompt, checkpointer, thread_id, model_name)
                    try:
                        response_text = future.result()
                    except Exception as e:
                        # Attempt to show full traceback from the worker
                        exc = future.exception() if future is not None else e
                        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                        st.error("Error running agent — full traceback below:")
                        st.text(tb)
                        response_text = "Sorry, something went wrong while processing your request."
            st.markdown(response_text)
            st.session_state.messages.append({"role": "assistant", "content": response_text})
