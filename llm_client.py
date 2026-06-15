# llm_client.py — LLM API 封装
# ============================================================

import re
import json
import requests
from typing import Optional
from config import API_KEY, MODEL, BASE_URL, LLM_TEMPERATURE


def call_llm(
    prompt: str,
    max_tokens: int = 2000,
    timeout: int = 120,
) -> Optional[str]:
    """
    向 OpenAI 兼容接口发送请求，返回文本内容。
    失败时返回 None（已打印警告）。
    """
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": LLM_TEMPERATURE,
        "max_tokens": max_tokens,
    }

    try:
        resp = requests.post(BASE_URL, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if "choices" in data and data["choices"]:
            return data["choices"][0]["message"]["content"]
        print(f"  ⚠️  LLM 返回格式异常: {data}")
        return None
    except requests.exceptions.Timeout:
        print(f"  ⚠️  LLM 请求超时 ({timeout}s)")
        return None
    except Exception as exc:
        print(f"  ⚠️  LLM 请求失败: {exc}")
        return None


def clean_json_block(text: str) -> str:
    """
    去掉 LLM 输出中可能包裹 JSON 的 ```json ... ``` 代码块标记。
    """
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def parse_json_response(text: str) -> Optional[dict]:
    """解析 LLM 返回的 JSON，失败返回 None。"""
    try:
        cleaned = clean_json_block(text)
        # 修复 LLM 输出中的非法 JSON 转义（如 LaTeX 命令 \ourattack）
        cleaned = _fix_json_escapes(cleaned)
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        print(f"  ⚠️  JSON 解析失败: {exc}")
        print(f"       原始内容预览: {text[:300]}...")
        return None


def _fix_json_escapes(text: str) -> str:
    """将 JSON 字符串中 LLM 输出的 LaTeX 命令修复为合法 JSON 转义。

    LLM 常在 JSON 里输出 \\ourattack、\\uparrow、\\textbf 等 LaTeX 命令，
    其中的反斜杠在 JSON 中是非法转义。这里将它们转义为合法形式。

    策略：先保护已合法的 \\\\，再逐个修复各类 LaTeX 转义，
    最后恢复 \\\\。
    """
    # 保护合法的 \\ （已正确转义的反斜杠）
    PROTECT = '\x00BS\x00'
    text = text.replace('\\\\', PROTECT)

    # \\u 后不是 4 个 hex → LaTeX（如 \\uparrow、\\downarrow）
    text = re.sub(r'\\u(?![\da-fA-F]{4})', r'\\\\u', text)
    # \\b 后跟字母 → LaTeX（如 \\textbf、\\begin）
    text = re.sub(r'\\b(?=[a-zA-Z])', r'\\\\b', text)
    # \\f 后跟字母 → LaTeX（如 \\frac、\\footnote）
    text = re.sub(r'\\f(?=[a-zA-Z])', r'\\\\f', text)
    # 其余 \\ 后跟字母（排除 n r t 和已处理的 u b f）→ LaTeX
    text = re.sub(r'\\(?=[a-zA-Z])(?![nrtubf])', r'\\\\', text)

    # 恢复合法的 \\
    text = text.replace(PROTECT, '\\\\\\\\')
    return text
