"""Player-facing names; never consume a controller or world RNG stream."""
import hashlib
import random
import unicodedata


def validate_name(name: str) -> str:
    if (not isinstance(name, str) or not 1 <= len(name) <= 24
            or name != name.strip()
            or not any(c.isalpha() for c in name)
            or any(unicodedata.category(c)[0] not in 'LM' and c not in " '-’" for c in name)):
        raise ValueError("Use 1–24 letters, spaces, apostrophes or hyphens for a name")
    return name


def generated_name(seed: int, actor_id: str, used=()) -> str:
    """Seeded nonsense syllables, unique among the supplied active names."""
    digest = hashlib.sha256(f'mochling-name-v1:{seed}:{actor_id}'.encode()).digest()
    rng = random.Random(int.from_bytes(digest, 'big'))
    occupied = {name.casefold() for name in used}
    while True:
        name = ''.join(rng.choice(('m', 'n', 'l', 'r', 'v', 's', 'sh', 'th', 'k', 'z'))
                       + rng.choice(('a', 'e', 'i', 'o', 'u', 'ae', 'oi'))
                       for _ in range(rng.choice((2, 3)))).capitalize()
        if name.casefold() not in occupied:
            return name
