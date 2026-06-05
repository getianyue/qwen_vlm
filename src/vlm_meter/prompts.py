CANONICAL_PROMPT = (
    "读取图像中机械温湿度计的温度和湿度。\n"
    "只输出：温度：xx℃；湿度：yy%\n"
    "温度范围为 0-40，湿度范围为 0-90。"
)


def format_answer(temperature: int, humidity: int) -> str:
    return f"温度：{temperature}℃；湿度：{humidity}%"


def build_user_message(prompt: str = CANONICAL_PROMPT) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ],
    }


def build_train_messages(answer: str, prompt: str = CANONICAL_PROMPT) -> list[dict]:
    return [
        build_user_message(prompt),
        {
            "role": "assistant",
            "content": answer,
        },
    ]
