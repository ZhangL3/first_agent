import json
from openai import OpenAI
from ddgs import DDGS

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

# ============================================================
# 1. 定义工具函数（真正执行的逻辑）
# ============================================================

def get_weather(city: str) -> str:
    fake_data = {
        "北京": "晴天，12°C",
        "上海": "多云，18°C",
        "柏林": "小雨，8°C",
    }
    return fake_data.get(city, f"{city}：暂无数据")

def get_news(topic: str) -> str:
    fake_data = {
        "AI": "OpenAI 发布 GPT-5，性能大幅提升",
        "天气": "全国大部分地区本周将迎来降温",
    }
    return fake_data.get(topic, f"{topic}：暂无新闻")

def search_web(query: str) -> str:
    """真实的网络搜索"""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=3))
    if not results:
        return "没有找到相关结果"
    # 把搜索结果拼成文字返回给模型
    output = ""
    for r in results:
        output += f"标题：{r['title']}\n摘要：{r['body']}\n\n"
    return output

# ============================================================
# 2. 工具注册表 + 工具定义（告诉模型有哪些工具）
# ============================================================

available_tools = {
    "get_weather": get_weather,
    "get_news": get_news,
    "search_web": search_web,
}

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_news",
            "description": "获取指定话题的最新新闻",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "新闻话题"}
                },
                "required": ["topic"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "搜索互联网获取最新信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"}
                },
                "required": ["query"]
            }
        }
    },
]

# ============================================================
# 3. Agent Loop
# ============================================================

def run_agent(user_input: str):
    print(f"\n用户：{user_input}")
    print("-" * 40)

    # 对话历史，每轮都带上完整历史
    messages = [
        {"role": "user", "content": user_input}
    ]

    # 循环，直到模型不再调用工具为止
    while True:
        response = client.chat.completions.create(
            model="qwen2.5:7b",
            messages=messages,
            tools=tools,
        )

        message = response.choices[0].message

        # 没有工具调用 → 模型直接回答，结束循环
        if not message.tool_calls:
            print(f"助手：{message.content}")
            break

        # 有工具调用 → 执行工具，把结果加入对话历史
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            print(f"[调用工具] {name}({args})")

            # 动态派发
            result = available_tools[name](**args)
            print(f"[工具结果] {result}")

            # 把模型的决定加入历史
            messages.append(message)

            # 把工具结果加入历史
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

# ============================================================
# 4. 运行
# ============================================================

# run_agent("北京今天天气怎么样？")
# run_agent("AI 领域有什么最新新闻？")
run_agent("搜索一下 2026年人工智能最新进展")