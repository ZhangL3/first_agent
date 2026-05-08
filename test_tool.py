import json
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

# 1. 定义工具：告诉模型有哪些工具可以用
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如：北京、上海"
                    }
                },
                "required": ["city"]
            }
        }
    }
]

# 2. 真正执行工具的函数（这里先用假数据模拟）
def get_weather(city: str) -> str:
    fake_data = {
        "北京": "晴天，12°C",
        "上海": "多云，18°C",
        "柏林": "小雨，8°C",
    }
    return fake_data.get(city, f"{city}：暂无数据")

# 把所有工具注册到一个字典里
available_tools = {
    "get_weather": get_weather,
    # "get_news": get_news,       # 以后加的工具
    # "search_web": search_web,   # 以后加的工具
}


# 3. 发送请求，带上工具定义
response = client.chat.completions.create(
    model="qwen2.5:7b",
    messages=[
        {"role": "user", "content": "北京今天天气怎么样？"}
    ],
    tools=tools,
)

# 4. 查看模型的决定
message = response.choices[0].message
print("choices：", response.choices)
print("模型决定调用工具：", message.tool_calls)

# 5. 如果模型决定调用工具，执行它
if message.tool_calls:
    tool_call = message.tool_calls[0]
    tool_name = tool_call.function.name
    args = json.loads(tool_call.function.arguments)
    print("工具名称：", tool_name)
    print("传入参数：", args)

    # 真正执行函数
    
    result = available_tools[tool_name](**args)
    # args = {"city": "北京"}
    # get_weather(**args)
    # 等同于
    # get_weather(city="北京")
    print("执行结果：", result)