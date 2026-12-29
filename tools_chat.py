from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio
import sys



my_model = ChatGroq(model= "openai/gpt-oss-120b",
                 temperature= 0.5,
                 )

#we do have an claculator we can get throught mcp
mcp_client = MultiServerMCPClient({
    "calculator": {
        "command": sys.executable,
        "args": ["-m", "mcp_server_calculator"],
        "transport": "stdio",
    }
})


def get_tools(enabled, config):
    """Return only the tools that are switched on."""
    tools = []
    if enabled.get("calc"):
        tools.extend(asyncio.run(mcp_client.get_tools()))

    if enabled.get("wiki"):
        #the reason why we i import the build in tools here is in my demo i supose
        #will use one tool a time so no need to import it ,antil we actully need it 
        from langchain_community.tools import WikipediaQueryRun
        from langchain_community.utilities import WikipediaAPIWrapper
        wrapper = WikipediaAPIWrapper(lang=config["wiki"]["lang"], top_k_results=1,
                                      doc_content_chars_max=1500)
        tools.append(WikipediaQueryRun(api_wrapper=wrapper))

    if enabled.get("web"):
        #same as befor 
        from langchain_tavily import TavilySearch
        tools.append(TavilySearch(max_results=config["web"]["results"]))
    return tools


def ask_with_tools(question, enabled, config):
    tools = get_tools(enabled, config)
    if not tools:
        return "Turn on a tool on the Tools page first."

    model = my_model.bind_tools(tools)          
    messages = [HumanMessage(content=question)]
    reply = model.invoke(messages)         
    if not reply.tool_calls:
        return reply.content

    by_name = {t.name: t for t in tools}
    #for mcp tools we use ainvoke ,not invoke
    results = [asyncio.run(by_name[call["name"]].ainvoke(call)) for call in reply.tool_calls]
    for r in results:
        r.content = str(r.text)                 
    final = model.invoke(messages + [reply] + results)   

    used = ", ".join(call["name"] for call in reply.tool_calls)
    answer = final.content or "\n\n".join(str(r.content) for r in results)
    return f"{answer}\n\n*Tool used: {used}*"