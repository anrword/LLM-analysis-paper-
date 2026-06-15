# config.py — 全局配置
# ============================================================

API_KEY  = "sk-VX87G7N4TRQ6kwPb179a2a8b66B24d9b9fEfF8609fB65d17"
MODEL    = "DeepSeek-V3.2"
BASE_URL = "https://api.edgefn.net/v1/chat/completions"

DB_PATH  = "papers.db"          # SQLite 数据库路径

# 向量化模型（需要 sentence-transformers）
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# LLM 超时 / token 设置
LLM_TIMEOUT_EXTRACT  = 720      # 提取卡片时的超时（秒）
LLM_TIMEOUT_COMPARE  = 120      # 对比时的超时（秒）
LLM_MAX_TOKENS_EXTRACT = 40000
LLM_MAX_TOKENS_COMPARE = 2000
LLM_TEMPERATURE      = 0.1
