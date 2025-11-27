import sys
import json
from pathlib import Path
from typing import Any, Dict, List

try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment
    from openpyxl.utils import get_column_letter
except ImportError:
    print("缺少依赖 openpyxl，请先安装：pip install openpyxl")
    sys.exit(1)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    s = text.strip()
    if s.startswith("["):
        try:
            data = json.loads(s)
            if isinstance(data, list):
                for it in data:
                    if isinstance(it, dict):
                        rows.append(it)
            elif isinstance(data, dict):
                rows.append(data)
            return rows
        except Exception:
            pass
    for i, line in enumerate(s.splitlines(), 1):
        t = line.strip()
        if not t:
            continue
        try:
            obj = json.loads(t)
            if isinstance(obj, dict):
                rows.append(obj)
        except Exception as e:
            # 忽略本行错误，继续
            continue
    return rows


def to_list(v: Any) -> List[str]:
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return []
        if "\n" in s:
            return [x.strip() for x in s.splitlines() if x.strip()]
        return [s]
    return []


def main():
    root = Path(__file__).resolve().parent
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (root / "七年级data/grade7_27+28.txt")
    if not in_path.exists():
        print(f"未找到输入文件: {in_path}")
        sys.exit(1)

    out_xlsx = in_path.with_suffix(".xlsx")

    items = load_jsonl(in_path)

    headers = [
        "序号",
        "章节",
        "类型",
        "题干",
        "题干是否有图",
        "题干图片链接",
        "答案",
        "答案是否有图",
        "答案图片链接",
    ]

    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(headers)

    wrap_cols = {"题干", "答案", "题干图片链接", "答案图片链接"}

    missing_rows: List[List[Any]] = []

    for idx, it in enumerate(items, start=1):
        chapter = it.get("章节", "")
        type_ = it.get("类型", "")
        q_text = it.get("题干", "")
        a_text = it.get("答案", "")
        q_has_img = it.get("题干是否有图", "")
        a_has_img = it.get("答案是否有图", "")
        q_imgs = to_list(it.get("题干图片链接"))
        a_imgs = to_list(it.get("答案图片链接"))

        ws.append(
            [
                idx,
                chapter,
                type_,
                q_text,
                q_has_img,
                "\n".join(q_imgs),
                a_text,
                a_has_img,
                "\n".join(a_imgs),
            ]
        )

        a_text_clean = str(a_text).strip()
        if (not a_text_clean) and (len(a_imgs) == 0):
            missing_rows.append([idx, chapter, type_, q_text, "\n".join(q_imgs)])

    # 样式：自动换行 + 列宽
    for col_idx, h in enumerate(headers, start=1):
        col_letter = get_column_letter(col_idx)
        if h in wrap_cols:
            for cell in ws[col_letter]:
                cell.alignment = Alignment(wrap_text=True, vertical="top")

    width_map = {
        "序号": 6,
        "章节": 20,
        "类型": 12,
        "题干": 60,
        "题干是否有图": 12,
        "题干图片链接": 40,
        "答案": 60,
        "答案是否有图": 12,
        "答案图片链接": 40,
    }
    for col_idx, h in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = width_map.get(h, 18)

    ws_missing = wb.create_sheet("缺失答案")
    ws_missing.append(["序号", "章节", "类型", "题干", "题干图片链接"])
    for r in missing_rows:
        ws_missing.append(r)

    wb.save(str(out_xlsx))

    print(f"已生成: {out_xlsx}")
    print(f"缺失答案数量: {len(missing_rows)}")


if __name__ == "__main__":
    main()
