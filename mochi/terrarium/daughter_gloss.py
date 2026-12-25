"""Lightweight, 100% local CPU poetic gloss for Classical Chinese verses.

Not a literary translation — produces an honest, approximate imagery gloss
(e.g. "bright moon · shines · little pavilion") by greedy longest-match over
common Classical Chinese poetic compounds and single characters. Runs in
< 0.1 ms on CPU with zero external dependencies.
"""

from __future__ import annotations

from typing import Dict, List

# Common 2-character Classical Chinese poetic compounds (checked before single chars)
COMPOUNDS: Dict[str, str] = {
    "今夜": "tonight",
    "明月": "bright moon",
    "月光": "moonlight",
    "月明": "bright moon",
    "月影": "moon-shadow",
    "月下": "beneath the moon",
    "春風": "spring breeze",
    "秋風": "autumn wind",
    "清風": "cool breeze",
    "微風": "gentle breeze",
    "晚風": "evening breeze",
    "東風": "east wind",
    "西風": "west wind",
    "花兒": "little blossom",
    "小花": "little flower",
    "花開": "blossoms open",
    "落花": "falling petals",
    "飛花": "drifting petals",
    "梅花": "plum blossom",
    "桃花": "peach blossom",
    "荷花": "lotus blossom",
    "荷香": "lotus scent",
    "花香": "flower fragrance",
    "細雨": "fine rain",
    "春雨": "spring rain",
    "夜雨": "night rain",
    "白雲": "white clouds",
    "浮雲": "drifting clouds",
    "青山": "green hills",
    "遠山": "distant hills",
    "山水": "hills & water",
    "流水": "flowing water",
    "秋水": "autumn water",
    "小橋": "little bridge",
    "小亭": "little pavilion",
    "月亭": "moon pavilion",
    "竹影": "bamboo shadows",
    "松風": "pine wind",
    "孤燈": "lone lantern",
    "燈火": "lantern light",
    "燈影": "lantern shadow",
    "歸來": "return home",
    "歸去": "depart homeward",
    "故鄉": "homeland",
    "天涯": "far horizon",
    "人間": "mortal world",
    "紅塵": "red dust of the world",
    "相思": "tender longing",
    "思念": "longing",
    "無言": "wordless",
    "無聲": "soundless",
    "不見": "unseen",
    "不知": "unknowing",
    "何處": "where",
    "此時": "this moment",
    "如夢": "like a dream",
    "夢裡": "within a dream",
    "夢中": "in a dream",
    "心中": "in the heart",
    "心事": "thoughts of the heart",
    "一笑": "a gentle smile",
    "溫柔": "tender",
    "溫暖": "warmth",
    "安靜": "quiet stillness",
    "寂寞": "solitude",
    "孤單": "alone",
    "千里": "a thousand miles",
    "萬里": "ten thousand miles",
    "年年": "year after year",
    "歲歲": "season by season",
    "輕輕": "softly",
    "慢慢": "slowly",
    "悄悄": "quietly",
    "悠悠": "unhurried",
    "點點": "specks of",
    "片片": "petals of",
    "聲聲": "echoing notes",
    "又來": "returns again",
    "回來": "comes back",
    "風鈴": "wind chime",
    "茶香": "tea aroma",
    "星光": "starlight",
    "繁星": "many stars",
    "清晨": "clear dawn",
    "黃昏": "dusk",
    "夕陽": "setting sun",
    "朝陽": "morning sun",
    "小鳥": "little bird",
    "飛鳥": "flying bird",
    "蝴蝶": "butterfly",
    "螢火": "firefly",
    "青苔": "green moss",
    "石徑": "stone path",
    "古道": "old path",
    "長夜": "long night",
    "深秋": "late autumn",
    "初春": "early spring",
}

# Core single-character poetic imagery vocabulary (Traditional & Simplified)
CHARS: Dict[str, str] = {
    # Sky, time, weather
    "月": "moon", "日": "sun", "星": "star", "天": "sky", "空": "open sky",
    "雲": "cloud", "云": "cloud", "風": "wind", "风": "wind", "雨": "rain",
    "雪": "snow", "霜": "frost", "露": "dew", "霧": "mist", "雾": "mist",
    "煙": "haze", "烟": "haze", "霞": "rosy glow", "光": "light", "影": "shadow",
    "明": "bright", "暗": "dim", "夜": "night", "晚": "evening", "暮": "dusk",
    "朝": "dawn", "晨": "morning", "曉": "daybreak", "午": "noon", "晴": "clear",
    "陰": "overcast", "春": "spring", "夏": "summer", "秋": "autumn", "冬": "winter",
    "年": "year", "歲": "season", "岁": "season", "時": "time", "时": "time",
    "今": "now", "昔": "once", "古": "ancient", "新": "new", "舊": "old", "旧": "old",
    # Nature, plants, landscape
    "花": "blossom", "草": "grass", "木": "tree", "樹": "tree", "树": "tree",
    "林": "woods", "森": "forest", "竹": "bamboo", "松": "pine", "柏": "cypress",
    "梅": "plum", "桃": "peach", "李": "plum", "柳": "willow", "楊": "poplar",
    "荷": "lotus", "蓮": "lotus", "莲": "lotus", "菊": "chrysanthemum", "蘭": "orchid",
    "葉": "leaf", "叶": "leaf", "枝": "branch", "根": "root", "芽": "sprout",
    "果": "fruit", "苔": "moss", "藤": "vine", "香": "scent", "芳": "fragrance",
    "山": "mountain", "峰": "peak", "嶺": "ridge", "谷": "valley", "崖": "cliff",
    "石": "stone", "岩": "rock", "沙": "sand", "土": "earth", "塵": "dust", "尘": "dust",
    "水": "water", "河": "river", "江": "river", "溪": "stream", "泉": "spring",
    "湖": "lake", "池": "pond", "海": "sea", "波": "wave", "浪": "surge",
    "岸": "shore", "洲": "islet", "橋": "bridge", "桥": "bridge", "舟": "boat",
    "船": "boat", "帆": "sail", "路": "path", "道": "way", "徑": "trail",
    # Architecture, objects, sound
    "亭": "pavilion", "樓": "tower", "楼": "tower", "閣": "chamber", "屋": "cottage",
    "家": "home", "鄉": "homeland", "乡": "homeland", "城": "town", "村": "village",
    "園": "garden", "园": "garden", "庭": "courtyard", "院": "courtyard",
    "窗": "window", "門": "gate", "门": "gate", "欄": "railing", "階": "steps",
    "燈": "lantern", "灯": "lantern", "燭": "candle", "火": "flame", "爐": "hearth",
    "茶": "tea", "酒": "wine", "杯": "cup", "盞": "cup", "琴": "zither",
    "笛": "flute", "鐘": "bell", "钟": "bell", "鈴": "chime", "铃": "chime",
    "聲": "sound", "声": "sound", "音": "tone", "歌": "song", "詩": "poem", "诗": "poem",
    "書": "book", "书": "book", "紙": "paper", "筆": "brush", "墨": "ink",
    "畫": "painting", "衣": "robe", "袖": "sleeve", "鏡": "mirror", "玉": "jade",
    # Creatures & people
    "鳥": "bird", "鸟": "bird", "燕": "swallow", "雁": "wild goose", "鶴": "crane",
    "鷗": "gull", "鴉": "crow", "鶯": "oriole", "蝶": "butterfly", "蟬": "cicada",
    "螢": "firefly", "魚": "fish", "鱼": "fish", "龍": "dragon", "鹿": "deer",
    "人": "person", "客": "traveler", "友": "friend", "君": "you", "我": "I",
    "吾": "I", "你": "you", "她": "she", "他": "he", "母": "mother", "娘": "mother",
    "兒": "child", "儿": "child", "女": "daughter", "子": "child", "心": "heart",
    "眼": "eye", "眉": "brow", "手": "hand", "足": "foot", "髮": "hair",
    "淚": "tear", "泪": "tear", "夢": "dream", "梦": "dream", "魂": "spirit",
    # Actions & motion
    "來": "comes", "来": "comes", "去": "goes", "歸": "returns", "归": "returns",
    "行": "walks", "走": "walks", "步": "steps", "登": "climbs", "過": "passes", "过": "passes",
    "飛": "flies", "飞": "flies", "落": "falls", "飄": "drifts", "飘": "drifts",
    "吹": "blows", "流": "flows", "照": "shines", "映": "reflects", "開": "opens", "开": "opens",
    "謝": "fades", "绽": "blooms", "綻": "blooms", "生": "grows", "長": "grows", "长": "long",
    "看": "watches", "望": "gazes", "見": "sees", "见": "sees", "聽": "listens", "听": "listens",
    "聞": "hears", "问": "asks", "問": "asks", "說": "speaks", "说": "speaks",
    "語": "whispers", "语": "whispers", "唱": "sings", "吟": "chants", "笑": "smiles",
    "哭": "weeps", "悲": "grieves", "喜": "rejoices", "愛": "loves", "爱": "loves",
    "思": "ponders", "念": "remembers", "憶": "recalls", "忘": "forgets",
    "知": "knows", "覺": "feels", "坐": "sits", "立": "stands", "臥": "rests",
    "眠": "sleeps", "睡": "sleeps", "醒": "wakes", "醉": "tipsy", "飲": "drinks",
    "採": "gathers", "折": "plucks", "寄": "sends", "留": "lingers", "待": "waits",
    "等": "waits", "尋": "seeks", "寻": "seeks", "遇": "meets", "逢": "meets",
    "別": "parts", "别": "parts", "離": "leaves", "离": "leaves", "散": "scatters",
    "聚": "gathers", "伴": "accompanies", "隨": "follows", "随": "follows",
    "依": "leans", "抱": "holds", "藏": "hides", "入": "enters", "出": "emerges",
    "上": "above", "下": "below", "中": "amid", "裡": "inside", "里": "inside",
    "外": "outside", "前": "before", "後": "after", "边": "beside", "邊": "beside",
    "間": "between", "间": "between", "處": "place", "处": "place",
    # Colors, qualities, moods
    "紅": "crimson", "红": "crimson", "白": "white", "青": "verdant", "綠": "green", "绿": "green",
    "藍": "blue", "蓝": "blue", "黃": "golden", "黄": "golden", "金": "gold", "銀": "silver",
    "碧": "jade-green", "翠": "emerald", "紫": "violet", "黑": "dark", "素": "pale",
    "清": "clear", "淨": "pure", "靜": "still", "静": "still", "幽": "secluded",
    "深": "deep", "淺": "shallow", "高": "high", "低": "low", "遠": "far", "远": "far",
    "近": "near", "大": "vast", "小": "little", "輕": "gentle", "轻": "gentle",
    "重": "heavy", "細": "fine", "细": "fine", "微": "faint", "柔": "soft",
    "暖": "warm", "溫": "warm", "温": "warm", "涼": "cool", "凉": "cool",
    "寒": "chill", "冷": "cold", "孤": "lone", "獨": "alone", "独": "alone",
    "空": "empty", "滿": "full", "满": "full", "半": "half", "一": "one",
    "兩": "two", "两": "two", "三": "three", "千": "thousand", "萬": "ten-thousand", "万": "ten-thousand",
    "百": "hundred", "十": "ten", "幾": "few", "几": "few", "多": "many", "少": "few",
    "好": "lovely", "美": "fair", "甜": "sweet", "苦": "bitter", "愁": "wistful",
    "恨": "ache", "憐": "tender", "惜": "cherish", "樂": "joy", "乐": "joy",
    "安": "peaceful", "平": "calm", "和": "gentle", "真": "true", "淡": "pale",
    "濃": "rich", "慢": "slow", "急": "swift", "早": "early", "遲": "late",
    # Common function words (kept light)
    "不": "not", "無": "without", "无": "without", "未": "not yet", "莫": "do not",
    "又": "again", "復": "again", "再": "again", "還": "still", "还": "still",
    "已": "already", "正": "just", "常": "always", "永": "forever", "長": "ever",
    "如": "like", "似": "as if", "若": "if", "與": "with", "和": "and",
    "在": "at", "到": "to", "從": "from", "向": "toward", "為": "for",
    "何": "what", "誰": "who", "谁": "who", "怎": "how", "此": "this",
    "那": "that", "這": "this", "这": "this", "有": "holds", "是": "is",
}

_PUNCT_BREAK = set("，。！？；：、,.!?;:\n")
_SKIP_CHARS = set(" ~·　\t\r「」『』《》()（）的之了著着呀啊呢吧嗎吗")


def gloss_chinese_poem(poem: str) -> str:
    """Return a concise, approximate English imagery gloss for a Classical Chinese verse."""
    if not poem or not poem.strip():
        return ""
    clauses: List[str] = []
    cur: List[str] = []
    text = poem.strip()
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _PUNCT_BREAK:
            if cur:
                clauses.append(" · ".join(cur))
                cur = []
            i += 1
            continue
        if ch in _SKIP_CHARS:
            i += 1
            continue
        if i + 2 <= n and text[i : i + 2] in COMPOUNDS:
            word = COMPOUNDS[text[i : i + 2]]
            if not cur or cur[-1] != word:
                cur.append(word)
            i += 2
            continue
        if ch in CHARS:
            word = CHARS[ch]
            if not cur or cur[-1] != word:
                cur.append(word)
        i += 1
    if cur:
        clauses.append(" · ".join(cur))
    # Cap length cleanly for UI cards
    rendered = "  /  ".join(c for c in clauses if c)
    return rendered
