import os
from openai import OpenAI, api_key, base_url
from qdrant_client import QdrantClient
from qdrant_client.http import models

# ========================
# 配置
# ========================

OPENAI_URL = "https://api.openai-proxy.org/v1"
OPENAI_API_KEY = "sk-2Xdw4asI0MvUTlrPxracJ41xZe2l0fUazvV04lyPk2dGNZDY"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "grade7_math_problems"
EMBED_MODEL = "text-embedding-3-large"
TOP_K = 3  # 返回前 3 条最相似题目

# ========================
# 初始化客户端
# ========================

if not OPENAI_API_KEY:
    raise RuntimeError("未检测到 OPENAI_API_KEY 环境变量，请先配置后再运行。")
client = OpenAI(base_url=OPENAI_URL, api_key=OPENAI_API_KEY)
doubao_client = OpenAI(
    base_url="https://ark.cn-beijing.volces.com/api/v3", api_key="3bdc14b0-b267-40a2-9b09-6bfffe4f29a3"
)
qdrant = QdrantClient(url=QDRANT_URL)

# ========================
# 查询函数
# ========================


def semantic_search(query_text, top_k=TOP_K):
    # 1️⃣ 生成查询向量
    embedding = client.embeddings.create(model=EMBED_MODEL, input=query_text).data[0].embedding

    # 2️⃣ 在 Qdrant 搜索 top_k 相似向量
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME, query=embedding, limit=top_k, with_payload=True
    ).points

    # 3️⃣ 打印结果
    print(f"\n=== 查询: {query_text} ===\n")
    for i, r in enumerate(results, 1):
        payload = r.payload
        print(f"[{i}] 题目ID: {payload['id']}, 章节: {payload['chapter']}, 类型: {payload['type']}")
        print(f"题目: {payload['problem_text']}")
        print(f"解析: {payload['solution_text']}\n")
        print("-" * 50)


def retrieve_examples(query_text, top_k=TOP_K):
    embedding = client.embeddings.create(model=EMBED_MODEL, input=query_text).data[0].embedding
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME, query=embedding, limit=top_k, with_payload=True
    ).points
    examples = []
    for r in results:
        p = r.payload
        examples.append(
            {
                "id": p.get("id"),
                "chapter": p.get("chapter"),
                "type": p.get("type"),
                "problem_text": p.get("problem_text"),
                "solution_text": p.get("solution_text"),
                "score": getattr(r, "score", None),
            }
        )
    return examples


def format_retrieved_examples(examples):
    blocks = []
    for i, ex in enumerate(examples, 1):
        block = (
            f"【例题{i}】\n"
            f"题目ID: {ex.get('id')}\n"
            f"章节: {ex.get('chapter')}\n"
            f"类型: {ex.get('type')}\n"
            f"题目: {ex.get('problem_text')}\n"
            f"解析: {ex.get('solution_text')}"
        )
        blocks.append(block)
    return "\n\n".join(blocks)


def build_s_cot_prompt(user_question, retrieved_examples_text):
    template = "你是一个数学解题专家。 你的任务是： 1. 阅读用户的数学题目。 2. 阅读检索系统提供的相关例题信息。 3. 从例题中提取可借鉴的解题模板（结构、关键技巧、方程构造方式）。 4. 依据例题方法，但不要直接照搬，生成新的解析。 5. 输出规范的结构化解析（S-CoT），包含 step1～step5 和 pitfalls。 请严格遵守以下规则： - 例题只用于“启发”，不得复制例题的解答内容。 - 每一个 step 必须有“段落目标”与“小结”。 - 所有公式用 LaTeX。 - 推导需可由数学软件验证（符号清晰）。 - 最终结论必须准确，若不确定要说明理由。 ---------------------------------- 【用户题目】 {user_question} ---------------------------------- 【检索到的参考例题】 （以下内容由 RAG 提供） {retrieved_examples} ---------------------------------- 请按如下结构输出： 【概要】 【step1：分析题意】 【step2：建立数学表达式】 【step3：逐步推导】 【step4：计算与化简】 【step5：最终结论】 【pitfalls：易错点】"
    return template.format(user_question=user_question, retrieved_examples=retrieved_examples_text)


def generate_s_cot(user_question, top_k=TOP_K, model="doubao-seed-1-6-251015", temperature=0.2):
    examples = retrieve_examples(user_question, top_k=top_k)
    retrieved_text = format_retrieved_examples(examples)
    prompt = build_s_cot_prompt(user_question, retrieved_text)
    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的数学解题专家，擅长生成结构化 S-CoT 解析。请严格遵守用户提供的输出结构与规则。",
        },
        {"role": "user", "content": prompt},
    ]
    resp = doubao_client.chat.completions.create(model=model, messages=messages, temperature=temperature)
    return resp.choices[0].message.content, examples


# ========================
# 主程序
# ========================

if __name__ == "__main__":
    # 示例查询
    query = "有一个关于  $x$  的三次多项式.  $x$  分别取0、1、-1、2时，这个多项式的值分别为2、2、0、6.求这个多项式"
    semantic_search(query)
    result_text, _ = generate_s_cot(query, top_k=TOP_K)
    print("\n=== S-CoT 生成结果 ===\n")
    print(result_text)
