import json
from openai import OpenAI

# 注意：你必须把 OPENAI_API_KEY 加到环境变量中
# Windows (PowerShell):
#    $env:OPENAI_API_KEY="sk-xxxx"
# Linux/macOS:
#    export OPENAI_API_KEY="sk-xxxx"

client = OpenAI(
    base_url="https://api.openai-proxy.org/v1", api_key="sk-2Xdw4asI0MvUTlrPxracJ41xZe2l0fUazvV04lyPk2dGNZDY"
)

# ========== 你要测试的题目 ==========
sample_item = {
    "id": "00001",
    "chapter": {"raw": "第1讲 有理数的加减"},
    "metadata": {"type": "例题1"},
    "problem": {
        "text": "计算：\n(1) $\\left(-\\frac{1}{3}\\right) + \\left(-\\frac{2}{3}\\right)$ ;\n(2) $(-10.8) + (+10.7)$ ;\n(3) $(-6) + 0$\n（4） $52\\frac{4}{7} + \\left(-52\\frac{4}{7}\\right)$",
        "has_image": False,
        "images": [],
    },
    "solution": {
        "text": "解（1） $\\left(-\\frac{1}{3}\\right) + \\left(-\\frac{2}{3}\\right)$ （同号相加）\n$= -\\left(\\frac{1}{3} + \\frac{2}{3}\\right)$ （取相同的符号，并把绝对值相加）\n\n$= - 1.\n$\n\n(2) $(-10.8) + (+10.7)$ （异号相加）\n\n$= -\\left(10.8 - 10.7\\right)$ （取绝对值大的数的符号，并用较大的绝对值减去较小的绝对值）\n\n$= - 0. 1.\n$\n\n(3) $(-6) + 0$ （0与任何数相加，仍得这个数）\n\n$= - 6.\n$\n\n（4） $52\\frac{4}{7} + \\left(-52\\frac{4}{7}\\right)$ （互为相反数的两数相加，和为0）\n\n$= 0.\n$\n\n说明对有理数进行加法运算时，应当先判断这两个数是同号还是异号，然后判断结果是正号还是负号，最后判断是算绝对值的和还是绝对值的差.",
        "has_image": False,
        "images": [],
    },
}

# 你可以自由选择要向量化 question / answer / question+answer
text_to_embed = sample_item["problem"]["text"]
print("[INFO] 要向量化的文本长度（字符数）：", len(text_to_embed))
print("[INFO] 开始调用 OpenAI embedding API ...")

# ========== 调用 OpenAI embedding API ==========
try:
    response = client.embeddings.create(model="text-embedding-3-large", input=text_to_embed)
except Exception as e:
    print("[ERROR] API 调用失败：", e)
    exit()

embedding = response.data[0].embedding

# ========== 输出结果 ==========
print("\n======================= 结果 =======================")
print("文本内容：", text_to_embed)
print("向量维度：", len(embedding))
print("向量前10个元素：", embedding[:10])
print("====================================================\n")

print("[OK] 测试成功！如果你能看到上面的向量维度（一般是 1536），说明 embedding 正常工作。")
