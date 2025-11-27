import json
from tqdm import tqdm
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.models import VectorParams, Distance


# ========================
# 配置
# ========================

OPENAI_URL = "https://api.openai-proxy.org/v1"
OPENAI_API_KEY = "sk-2Xdw4asI0MvUTlrPxracJ41xZe2l0fUazvV04lyPk2dGNZDY"
QDRANT_URL = "http://localhost:6333"

DATA_PATH = "七年级data/all_problems.json"
COLLECTION_NAME = "grade7_math_problems"

EMBED_MODEL = "text-embedding-3-large"  # 3072 维


# ========================
# 初始化客户端
# ========================

client = OpenAI(base_url=OPENAI_URL, api_key=OPENAI_API_KEY)
qdrant = QdrantClient(url=QDRANT_URL)


# ========================
# 创建 Qdrant Collection
# ========================


def create_collection():
    print("[INFO] 创建 collection: grade7_math_problems")

    print("[INFO] 正在创建新的 collection（如已存在会自动报错，我们捕获即可）...")
    try:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
        )
        print("[OK] collection 创建成功")
    except Exception as e:
        print("[WARN] collection 已存在，跳过创建:", e)


# ========================
# 加载题库数据
# ========================


def load_dataset():
    print(f"[INFO] 读取题库文件: {DATA_PATH}")
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[OK] 一共 {len(data)} 道题\n")
    return data


# ========================
# 构造嵌入文本
# ========================


def build_text_for_embedding(item):
    """
    将一个题目的多个字段组合成一个 embedding 输入。
    这样能让检索效果最好。
    """
    chapter = item["chapter"]["raw"]
    type_ = item["metadata"]["type"]
    problem_text = item["problem"]["text"].strip()
    solution_text = item["solution"]["text"].strip()

    full_text = f"章节: {chapter}\n" f"题目类型: {type_}\n" f"题目: {problem_text}\n" f"解析: {solution_text}"
    return full_text


# ========================
# 批量写入 Qdrant
# ========================


def insert_all(data, batch_size=50):
    print("[INFO] 开始批量向量化并写入 Qdrant ...\n")

    total = len(data)
    for start_idx in tqdm(range(0, total, batch_size)):
        batch = data[start_idx : start_idx + batch_size]
        points = []

        for item in batch:
            pid = item["id"]
            text = build_text_for_embedding(item)

            # 调用 OpenAI embedding
            embedding = client.embeddings.create(model=EMBED_MODEL, input=text).data[0].embedding

            # 准备写入的数据
            payload = {
                "id": pid,
                "chapter": item["chapter"]["raw"],
                "type": item["metadata"]["type"],
                "problem_text": item["problem"]["text"],
                "solution_text": item["solution"]["text"],
            }

            points.append(models.PointStruct(id=int(pid), vector=embedding, payload=payload))

        # 批量写入 Qdrant
        qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

    print("\n[OK] 所有题目已成功写入 Qdrant！ 🚀")


# ========================
# 主流程
# ========================


def main():
    create_collection()
    data = load_dataset()
    insert_all(data)


if __name__ == "__main__":
    main()
