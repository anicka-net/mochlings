"""Player-facing names; never consume a controller or world RNG stream."""
import hashlib
import unicodedata

# Curated cozy woodland, botanical, mineral, and gentle pet names (all pure
# alphabetic, capitalized, 3-11 chars). Large enough that 100+ consecutive seeds
# produce distinct, memorable names without falling back to nonsense syllables.
COZY_NAMES: tuple[str, ...] = (
    "Acorn", "Agate", "Alder", "Almond", "Amber", "Anise", "Apricot", "Arlo",
    "Aspen", "Aster", "Badger", "Barley", "Basil", "Beech", "Berry", "Beryl",
    "Bibi", "Birch", "Biscuit", "Blossom", "Boba", "Borage", "Bracken", "Bram",
    "Bramble", "Brioche", "Brook", "Bumble", "Burrow", "Cacao", "Cedar", "Chai",
    "Chalk", "Cider", "Cinder", "Clara", "Cleo", "Clove", "Clover", "Cocoa",
    "Cora", "Cricket", "Crocus", "Crumpet", "Currant", "Dahlia", "Daisy", "Dango",
    "Dapple", "Dewdrop", "Dill", "Echo", "Elm", "Esme", "Fawn", "Faye",
    "Fennel", "Fern", "Fig", "Finch", "Finn", "Flint", "Flora", "Freckle",
    "Freesia", "Freja", "Fudge", "Ginger", "Glimmer", "Gorse", "Grove", "Hana",
    "Haru", "Hazel", "Heather", "Helmi", "Holly", "Honey", "Hoshi", "Hugo",
    "Iris", "Ivy", "Jasmine", "Jasper", "Jude", "Juniper", "Juno", "Kaede",
    "Kai", "Kaze", "Kelo", "Kestrel", "Kettu", "Kiku", "Kiri", "Kivi",
    "Kiwi", "Kohaku", "Koko", "Kuma", "Lark", "Latte", "Laurel", "Lichen",
    "Lily", "Linden", "Linnet", "Lotus", "Lulu", "Lumi", "Luna", "Mabel",
    "Maeve", "Mallow", "Mango", "Maple", "Margot", "Matcha", "Meadow", "Mei",
    "Melon", "Meri", "Midori", "Milo", "Mimi", "Mint", "Miso", "Mochi",
    "Momo", "Morel", "Mori", "Mossy", "Moth", "Muffin", "Myrtle", "Naava",
    "Nalle", "Nana", "Nectar", "Nell", "Nettle", "Nibble", "Nils", "Noodle",
    "Nook", "Nora", "Nori", "Nougat", "Nova", "Nutmeg", "Oak", "Oat",
    "Ochre", "Olive", "Olli", "Onni", "Opal", "Orava", "Otis", "Otter",
    "Pansy", "Pea", "Peach", "Pebble", "Pecan", "Peony", "Pepper", "Petal",
    "Phoebe", "Pihla", "Pilvi", "Pine", "Pip", "Pipit", "Pippin", "Pixie",
    "Plum", "Pochi", "Poko", "Pollen", "Pomelo", "Poppy", "Posy", "Praline",
    "Pretzel", "Prim", "Puck", "Puddle", "Puff", "Quince", "Ramen", "Reed",
    "Ren", "Riku", "Robin", "Rory", "Rowan", "Rustle", "Rye", "Sable",
    "Saffron", "Sage", "Saku", "Sakura", "Sammal", "Sango", "Scone", "Sedge",
    "Sesame", "Shale", "Siili", "Silas", "Sisu", "Sloe", "Soba", "Sora",
    "Soren", "Sorrel", "Sparrow", "Speckle", "Sprite", "Sprout", "Spruce", "Suki",
    "Sumire", "Sunbeam", "Sylvie", "Taffy", "Taika", "Tama", "Tansy", "Taro",
    "Theo", "Thistle", "Thorn", "Thyme", "Tilda", "Tilly", "Toby", "Toffee",
    "Tofu", "Topaz", "Tora", "Tove", "Truffle", "Tsuki", "Tulip", "Tumble",
    "Tuuli", "Twig", "Udon", "Umber", "Vanilla", "Varpu", "Vesper", "Waffle",
    "Walnut", "Whisper", "Willa", "Willow", "Wisp", "Wren", "Yarrow", "Yew",
    "Yuki", "Yuzu", "Zinnia",
)

# Coprime stride for bijective seed indexing across COZY_NAMES (len = 259 -> gcd(73, 259) == 1).
_NAME_STRIDE = 73


def validate_name(name: str) -> str:
    if (not isinstance(name, str) or not 1 <= len(name) <= 24
            or name != name.strip()
            or not any(c.isalpha() for c in name)
            or any(unicodedata.category(c)[0] not in 'LM' and c not in " '-’" for c in name)):
        raise ValueError("Use 1–24 letters, spaces, apostrophes or hyphens for a name")
    return name


def generated_name(seed: int, actor_id: str, used=()) -> str:
    """Seeded cozy name, deterministic for (seed, actor_id) and unique among active names."""
    occupied = {name.casefold() for name in used}
    n = len(COZY_NAMES)
    actor_digest = hashlib.sha256(f'mochling-name-v2:{actor_id}'.encode()).digest()
    actor_offset = int.from_bytes(actor_digest[:4], 'big') % n
    start = (int(seed) * _NAME_STRIDE + actor_offset) % n
    for step in range(n):
        cand = COZY_NAMES[(start + step * 17) % n]
        if cand.casefold() not in occupied:
            return cand
    # Fallback only if every curated name is simultaneously active in one world
    idx = 0
    while True:
        digest = hashlib.sha256(f'mochling-name-v2-ext:{seed}:{actor_id}:{idx}'.encode()).digest()
        a = COZY_NAMES[int.from_bytes(digest[:2], 'big') % n]
        b = COZY_NAMES[int.from_bytes(digest[2:4], 'big') % n]
        cand = (a[:4] + b[:4].lower()).capitalize()
        if cand.casefold() not in occupied and cand.isalpha():
            return cand
        idx += 1
