import asyncio
import json
import os
import re
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent

load_dotenv()
SYSTEM_PROMPT = """You are a dev assistant chatbot with access to filesystem, git, and other tools.
When the user asks about files, git status, git log, git diff, or git add without specifying a path,
ALWAYS assume they mean the current working directory (path: ".") — do not ask for clarification, just use "." as the path.
When the user asks about "my repos" or "my github repos" without specifying a username,
use the GitHub search tool with query "user:alizamuskan1054" to find their repositories, or use the authenticated-user tool if available.
Be concise and direct in your answers."""

def load_json(path):
    with open(path, "r") as f:
        content = f.read()

    def replace_env(match):
        return os.getenv(match.group(1), "")

    content = re.sub(r'\$\{(\w+)\}', replace_env, content)
    return json.loads(content)

async def load_tools_by_server(servers):
    tools_by_server = {}
    for name, config in servers.items():
        client = MultiServerMCPClient({name: config})
        tools = await client.get_tools()
        tools_by_server[name] = tools
    return tools_by_server

def classify_query(user_input, categories):
    text = user_input.lower()
    matched = set()

    keywords = {
        "files": ["file", "files", "folder", "directory", "readme", "content", "dikhao",
                   "show", "list", "edit", "write", "create", "delete"],
        "gitlocal": ["commit", "branch", "git status", "git log", "git diff", "stage", "staging",
              "checkout", "log", "logs", "history", "git add", "push", "pull"],
        "githubremote": ["github", "issue", "pull request", "repo on github"],
        "research": ["search", "find", "article", "paper", "fetch", "url", "website", "look up", "wikipedia", "arxiv"],
        "news": ["news", "hacker news", "trending", "latest", "update", "ai news", "story", "stories", "top"],
        "marketing": ["trend", "trending searches", "google trends", "marketing", "popularity", "interest over time"]
    }

    for category, words in keywords.items():
        if any(w in text for w in words):
            matched.add(category)

    if not matched:
        matched = {"files"}

    servers_needed = set()
    for cat in matched:
        servers_needed.update(categories.get(cat, []))

    return servers_needed

async def main():
    servers = load_json("config/servers.json")
    categories = load_json("config/categories.json")

    tools_by_server = await load_tools_by_server(servers)
    total_tools = sum(len(t) for t in tools_by_server.values())
    print(f"✅ Loaded {total_tools} tools from {len(servers)} servers\n")

    llm = ChatOpenAI(
        model="nvidia/nemotron-nano-9b-v2:free",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        max_retries=2,
        timeout=30
    )

    print("🤖 Chatbot ready. Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        needed_servers = classify_query(user_input, categories)

        filtered_tools = []
        for srv in needed_servers:
            filtered_tools.extend(tools_by_server.get(srv, []))

        filtered_tools = filtered_tools[:15]

        print(f"[Using {len(filtered_tools)} tools from servers: {needed_servers}]")

        agent = create_react_agent(llm, filtered_tools, prompt=SYSTEM_PROMPT)
        response = await agent.ainvoke({"messages": [("user", user_input)]})
        print("Bot:", response["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())