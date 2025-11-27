import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}


@dataclass
class LinkStats:
    total: int = 0
    removed: int = 0
    converted_http_to_local: int = 0

    def add(self, other: "LinkStats"):
        self.total += other.total
        self.removed += other.removed
        self.converted_http_to_local += other.converted_http_to_local
        return self


def is_http_url(s: str) -> bool:
    u = s.lower().strip()
    return u.startswith("http://") or u.startswith("https://")


def read_lines(path: Path, encoding: str) -> List[str]:
    return path.read_text(encoding=encoding).splitlines(True)


def write_lines(path: Path, lines: Iterable[str], encoding: str) -> None:
    text = "".join(lines)
    path.write_text(text, encoding=encoding)


def unify_to_list(v: Any) -> List[str]:
    if isinstance(v, list):
        return [str(x) for x in v if str(x).strip()]
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return []
        if "\n" in s:
            return [x.strip() for x in s.splitlines() if x.strip()]
        return [s]
    return []


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


@dataclass
class ImageIndexEntry:
    abs_path: Path
    rel_posix: str  # 'images/...' posix style


def build_image_index(images_root: Path) -> Dict[str, ImageIndexEntry]:
    idx: Dict[str, ImageIndexEntry] = {}
    if not images_root.exists():
        return idx
    for p in images_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        key = p.name.lower()
        rel = p.relative_to(images_root).as_posix()  # sub/path/file.jpg
        entry = ImageIndexEntry(abs_path=p, rel_posix=f"images/{rel}")
        if key not in idx:
            idx[key] = entry
    return idx


def resolve_local_link(
    raw: str, images_root: Path, idx: Dict[str, ImageIndexEntry]
) -> Tuple[Optional[str], bool, bool]:
    """
    Return: (new_link, exists, converted_from_http)
    - new_link: normalized 'images/...' posix or None if not found
    - exists: whether found in local FS
    - converted_from_http: True if the input was http(s) and mapped to local
    """
    s = raw.strip()
    if not s:
        return None, False, False

    # HTTP(S) -> use basename to map into images/ via index
    if is_http_url(s):
        basename = os.path.basename(urlparse(s).path).lower()
        ent = idx.get(basename)
        if ent and ent.abs_path.exists():
            return ent.rel_posix, True, True
        return None, False, True  # tried to convert but not found

    # Local link
    t = s.lstrip("/\\")
    # If already "images/..."
    if t.lower().startswith("images/"):
        sub = t[7:]
        cand = images_root / sub
        if cand.is_file():
            # normalize to posix
            sub_norm = sub.replace("\\", "/")
            return f"images/{sub_norm}".replace("//", "/"), True, False
        # fallback by basename
        ent = idx.get(os.path.basename(sub).lower())
        if ent and ent.abs_path.exists():
            return ent.rel_posix, True, False
        return None, False, False

    # Try as relative under images_root
    cand = images_root / t
    if cand.is_file():
        rel = cand.relative_to(images_root).as_posix()
        return f"images/{rel}", True, False

    # Fallback by basename in index
    ent = idx.get(os.path.basename(t).lower())
    if ent and ent.abs_path.exists():
        return ent.rel_posix, True, False

    return None, False, False


def process_links(links: List[str], images_root: Path, idx: Dict[str, ImageIndexEntry]) -> Tuple[List[str], LinkStats]:
    out: List[str] = []
    stats = LinkStats(total=len(links), removed=0, converted_http_to_local=0)
    for lk in links:
        new_link, exists, converted = resolve_local_link(lk, images_root, idx)
        if converted:
            stats.converted_http_to_local += 1
        if not exists:
            stats.removed += 1
            continue
        out.append(new_link or lk)
    out = dedupe_keep_order(out)
    return out, stats


def standardize_flag(has_list: List[str]) -> int:
    return 1 if len(has_list) > 0 else 0


def backup_file(src: Path) -> Path:
    # Prefer timestamped .bak to avoid overwrite
    base = src.name
    bak1 = src.with_suffix(src.suffix + ".bak")
    if not bak1.exists():
        shutil.copy2(src, bak1)
        return bak1
    from datetime import datetime

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak2 = src.with_name(f"{base}.{ts}.bak")
    shutil.copy2(src, bak2)
    return bak2


def process_file(fp: Path, images_root: Path, encoding: str, dry_run: bool) -> None:
    idx = build_image_index(images_root)

    src_lines = read_lines(fp, encoding)
    out_lines: List[str] = []

    file_stats_q = LinkStats()
    file_stats_a = LinkStats()

    chapter_missing: Dict[str, int] = defaultdict(int)
    chapter_converted: Dict[str, int] = defaultdict(int)

    changed_count = 0
    parse_errors = 0

    for raw_line in src_lines:
        s = raw_line.strip()
        if not s:
            out_lines.append(raw_line)
            continue
        try:
            obj = json.loads(s)
        except Exception:
            # keep original line if parse fails
            parse_errors += 1
            out_lines.append(raw_line)
            continue

        chapter = str(obj.get("章节", "")).strip()

        q_links = unify_to_list(obj.get("题干图片链接"))
        a_links = unify_to_list(obj.get("答案图片链接"))

        new_q_links, q_stats = process_links(q_links, images_root, idx)
        new_a_links, a_stats = process_links(a_links, images_root, idx)

        file_stats_q.add(q_stats)
        file_stats_a.add(a_stats)
        if q_stats.removed:
            chapter_missing[chapter] += q_stats.removed
        if a_stats.removed:
            chapter_missing[chapter] += a_stats.removed
        if q_stats.converted_http_to_local:
            chapter_converted[chapter] += q_stats.converted_http_to_local
        if a_stats.converted_http_to_local:
            chapter_converted[chapter] += a_stats.converted_http_to_local

        # Update object if changed
        changed = False
        if new_q_links != q_links:
            obj["题干图片链接"] = new_q_links
            changed = True
        if new_a_links != a_links:
            obj["答案图片链接"] = new_a_links
            changed = True

        # Update flags
        new_q_flag = standardize_flag(new_q_links)
        new_a_flag = standardize_flag(new_a_links)
        if obj.get("题干是否有图") != new_q_flag:
            obj["题干是否有图"] = new_q_flag
            changed = True
        if obj.get("答案是否有图") != new_a_flag:
            obj["答案是否有图"] = new_a_flag
            changed = True

        if changed:
            changed_count += 1

        # Re-serialize compact json
        out_lines.append(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Reporting
    print(f"文件: {fp}")
    if parse_errors:
        print(f"  解析失败行数: {parse_errors}")
    print(
        f"  题干图片: 总数={file_stats_q.total}, 删除无效={file_stats_q.removed}, 网络转本地={file_stats_q.converted_http_to_local}"
    )
    print(
        f"  答案图片: 总数={file_stats_a.total}, 删除无效={file_stats_a.removed}, 网络转本地={file_stats_a.converted_http_to_local}"
    )
    print(f"  修改了 {changed_count} 条记录")

    if chapter_missing:
        print("  按章节统计-无效引用(被删除)：")
        for chap, cnt in sorted(chapter_missing.items(), key=lambda x: x[0] or ""):
            chap_display = chap if chap else "(无章节)"
            print(f"    {chap_display}: {cnt}")
    if chapter_converted:
        print("  按章节统计-网络转本地：")
        for chap, cnt in sorted(chapter_converted.items(), key=lambda x: x[0] or ""):
            chap_display = chap if chap else "(无章节)"
            print(f"    {chap_display}: {cnt}")

    if dry_run:
        print("  [dry-run] 未写入文件")
        return

    # Backup and write
    backup_path = backup_file(fp)
    print(f"  已备份到: {backup_path}")
    write_lines(fp, out_lines, encoding)
    print("  已写回清理后的内容\n")


def find_grade7_files(data_dir: Path, pattern: str = "grade7_*.txt") -> List[Path]:
    return sorted([p for p in data_dir.glob(pattern) if p.is_file()])


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="清理七年级 JSONL 文件中的无效图片引用并规范为本地 images/ 链接")
    parser.add_argument(
        "--dir",
        dest="data_dir",
        default=str(Path(__file__).resolve().parent / "七年级data"),
        help="七年级数据目录，默认是脚本同级的七年级data",
    )
    parser.add_argument("--images", dest="images_root", default=None, help="图片根目录，默认是 <数据目录>/images")
    parser.add_argument("--pattern", dest="pattern", default="grade7_*.txt", help="匹配的文件名模式，默认 grade7_*.txt")
    parser.add_argument("--encoding", dest="encoding", default="utf-8", help="文件编码，默认 utf-8")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true", help="仅检查与汇报，不实际写回文件")

    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).resolve()
    images_root = Path(args.images_root).resolve() if args.images_root else (data_dir / "images")

    if not data_dir.exists():
        print(f"数据目录不存在: {data_dir}")
        return 1
    if not images_root.exists():
        print(f"图片根目录不存在: {images_root}")
        return 1

    files = find_grade7_files(data_dir, args.pattern)
    if not files:
        print(f"未找到匹配文件: {data_dir} / {args.pattern}")
        return 0

    print(f"数据目录: {data_dir}")
    print(f"图片目录: {images_root}")
    print(f"共 {len(files)} 个文件\n")

    for fp in files:
        try:
            process_file(fp, images_root, args.encoding, args.dry_run)
        except Exception as e:
            print(f"处理文件失败: {fp} -> {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
