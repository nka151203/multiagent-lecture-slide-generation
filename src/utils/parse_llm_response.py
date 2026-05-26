import json
import re
from typing import Any, Callable, Dict, List, Union


def clear_think(content: str) -> str:
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

def extract_json_block(content: str) -> str:
    content = content.strip()
    content = clear_think(content)

    if "```json" in content:
        parts = content.split("```json")
        if len(parts) > 1:
            content = parts[1].split("```")[0]
    elif "```" in content:
        parts = content.split("```")
        if len(parts) >= 3:
            content = parts[1]
    return content.strip()
    
def llm_fix_json(broken_json: str, error_message: str, model: str) -> str:
    fix_prompt = f"""The following JSON has a syntax error. Fix it and return ONLY the corrected JSON.

ERROR: {error_message}

BROKEN JSON:
{broken_json[:3000]}

COMMON ISSUES TO FIX:
1. Escape backslashes in LaTeX: \\frac, \\sin should be \\\\frac, \\\\sin in JSON strings
2. Escape special characters: newlines should be \\n
3. Close unclosed strings, braces, brackets
4. Remove trailing commas before closing braces/brackets

Return ONLY the fixed valid JSON, no explanations:

"""

    response = chat(model, [{"role": "user", "content": fix_prompt}], temperature=0)

    return extract_json_block(response)


class LLMJsonParser:
    """
    Parses JSON from LLM responses. When JSON is malformed, automatically
    calls the LLM again to fix it (up to 2 retries).

    Args:
        model: Model name
    """

    def __init__(self, model: str):
        self._model = model

    def parse(
        self,
        response_content: str,
        expect_list: bool = True,
        _retry_count: int = 0,
    ) -> Union[List[Dict], Dict]:
        """
        Parse JSON from an LLM response string.

        Args:
            response_content: Raw string content from LLM.
            expect_list: If True, always return a list; if False, return dict.
            _retry_count: Internal retry counter (do not set manually).
        """
        content = extract_json_block(response_content)

        try:
            result = json.loads(content)
            return result if not expect_list or isinstance(result, list) else [result]
        except json.JSONDecodeError:
            pass

        try:
            result = json.loads(content, strict=False)
            return result if not expect_list or isinstance(result, list) else [result]
        except json.JSONDecodeError as e:
            # If len(retry) >=2, fallback return empty list
            if _retry_count >= 2:
                if expect_list:
                    return []
                raise ValueError(
                    f"Failed to parse JSON after {_retry_count} retries: {str(e)[:200]}"
                ) from e
            # Else: Continue to retry by LLM fix
            fixed_content = llm_fix_json(content, str(e), self._model)
            return self.parse(fixed_content, expect_list, _retry_count + 1)
