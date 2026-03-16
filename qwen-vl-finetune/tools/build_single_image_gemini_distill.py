import argparse
import ast
import json
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_PROMPT = (
    "<image>\n"
    "请模仿 Gemini 的风格，只输出一个 JSON 对象，包含“衣服”和“姿势”两个字段。"
    "“衣服”需要详细描述人物穿搭、颜色、款式、下装、鞋子和配饰；"
    "“姿势”需要详细描述人物朝向、头部、手臂、双手、双腿和整体站姿。"
    "不要输出 markdown，不要输出额外解释。"
)


def normalize_gemini_prompt(value: Any) -> str:
    if not isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)

    text = value.strip()

    if text.startswith("```"):
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                continue
            lines.append(line)
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
        return json.dumps(parsed, ensure_ascii=False)
    except Exception:
        pass

    try:
        parsed = ast.literal_eval(text)
        return json.dumps(parsed, ensure_ascii=False)
    except Exception:
        return text


def convert_item(item: Dict[str, Any], prompt: str) -> Dict[str, Any]:
    image = item.get("target_image_tryon")
    if not image:
        raise ValueError("Missing required field: target_image_tryon")
    if "gemini_prompt" not in item:
        raise ValueError("Missing required field: gemini_prompt")

    return {
        "image": image,
        "conversations": [
            {
                "from": "human",
                "value": prompt,
            },
            {
                "from": "gpt",
                "value": normalize_gemini_prompt(item["gemini_prompt"]),
            },
        ],
    }


def load_input(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert raw target_image_tryon + gemini_prompt data into Qwen-VL single-image SFT format."
    )
    parser.add_argument("--input", required=True, help="Path to raw JSON/JSONL data.")
    parser.add_argument("--output", required=True, help="Path to converted JSON file.")
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Prompt template used for all training samples. Must contain exactly one <image> token.",
    )
    args = parser.parse_args()

    if args.prompt.count("<image>") != 1:
        raise ValueError("Prompt must contain exactly one <image> token.")

    input_path = Path(args.input)
    output_path = Path(args.output)

    records = load_input(input_path)
    converted = [convert_item(item, args.prompt) for item in records]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(converted, ensure_ascii=False, indent=2))
    print(f"Converted {len(converted)} samples to {output_path}")


if __name__ == "__main__":
    main()
