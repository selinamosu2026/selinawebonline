import os
import json
from openai import OpenAI

# =====================================================================
# 心动攻略 H5 - 后端调用火山引擎 Doubao 大模型示例代码 (Python)
# =====================================================================
# 依赖安装：
# pip install openai
# 
# 运行前配置环境变量：
# export ARK_API_KEY="your_api_key_here"
# =====================================================================

def generate_love_strategy(extracted_text: str):
    """
    调用豆包大模型生成恋爱攻略
    :param extracted_text: 前置 OCR 或 Vision 模型从5张截图中提取出的纯文本信息
    :return: 包含攻略的 JSON 字符串
    """
    
    # 初始化 OpenAI Client，接入火山方舟的 API 地址
    client = OpenAI(
        base_url='https://ark.cn-beijing.volces.com/api/v3',
        api_key=os.getenv('ARK_API_KEY')
    )
    
    # 核心 System Prompt，用于约束豆包大模型的输出行为与格式
    system_prompt = """你是一个顶级的恋爱心理学专家和情感导师。
我将提供某人朋友圈的文字和画面描述内容（来自至少5条朋友圈）。你的任务是深度剖析这个人的性格、兴趣、生活状态，并为想要和Ta成为男女朋友的用户，制定一份极具实操性的追求攻略。

请直接返回符合以下 JSON 格式的数据，不要包含任何额外的说明文字或 Markdown 标记（如 ```json ）：
{
    "personality": {
        "desc": "详细的性格分析段落",
        "tags": ["标签1", "标签2", "标签3"]
    },
    "ice_breakers": [
        "开场白1",
        "开场白2",
        "开场白3"
    ],
    "dating_suggestions": [
        {"place": "地点1", "reason": "推荐理由1"},
        {"place": "地点2", "reason": "推荐理由2"}
    ],
    "pitfalls": [
        "避坑点1及原因",
        "避坑点2及原因"
    ]
}

语气要求：专业、鼓励、幽默、一针见血。"""

    # 用户输入 Prompt，即前端上传并经过提取后的朋友圈内容
    user_prompt = f"以下是从Ta朋友圈提取的信息，请帮我分析：\n{extracted_text}"

    try:
        # 调用豆包深度思考模型 (doubao-seed-1.6-thinking)
        # 注意：这里的 model 名称需根据火山方舟控制台中实际部署的模型 Endpoint 名称进行替换
        # 详见文档：https://www.volcengine.com/docs/82379/1399008
        response = client.chat.completions.create(
            model="doubao-seed-1.6-thinking", # 替换为你的模型接入点 Endpoint
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            # 如果需要关闭深度思考，可传入：extra_body={"thinking": {"type": "disabled"}}
        )
        
        result_text = response.choices[0].message.content
        return result_text
        
    except Exception as e:
        print(f"API 调用失败: {e}")
        return None

# 测试运行
if __name__ == "__main__":
    # 模拟从 OCR 或 Vision 模型中提取的 5 张截图文本
    mock_extracted_text = """
    第1条：图片里有一只可爱的布偶猫在睡觉，文案是“周末宅家吸猫，人间理想~”
    第2条：定位在某网红日料店，拍了精致的寿司拼盘，文案“打卡终于吃到了，味道绝绝子！”
    第3条：一张晚霞风景图，文案“今天的天空像打翻了调色盘”
    第4条：一张Livehouse现场图，文案是“听完痛仰的现场，满血复活！”
    第5条：转发了一篇名为《论INFP的精神内耗》的文章，没有配文案。
    """
    
    print("正在呼叫豆包大模型思考中...\n")
    strategy_json = generate_love_strategy(mock_extracted_text)
    
    if strategy_json:
        print("====== 生成结果 ======")
        print(strategy_json)
