import time
from openai import OpenAI
from utils.db import log_request


def ask_llm(
    messages: list[dict],
    api_key: str,
    base_url: str,
    project: str,
    model: str,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    request_type: str = "chat",
) -> str:
    start_time = time.perf_counter()
    try:
        client = OpenAI(api_key=api_key or "dummy-key", base_url=base_url, project=project)
        response = client.chat.completions.create(
            model=f"gpt://{project}/{model}",
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency = time.perf_counter() - start_time
        answer = response.choices[0].message.content or ""

        usage = getattr(response, "usage", None)
        p_tokens = getattr(usage, "prompt_tokens", 0) if usage else len(str(messages)) // 4
        c_tokens = getattr(usage, "completion_tokens", 0) if usage else len(answer) // 4

        log_request(
            request_type=request_type,
            model=model,
            latency_sec=latency,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            status="success",
        )
        return answer

    except Exception as e:
        latency = time.perf_counter() - start_time
        log_request(
            request_type=request_type,
            model=model,
            latency_sec=latency,
            prompt_tokens=0,
            completion_tokens=0,
            status="error",
            error_message=str(e),
        )
        raise e
