import random

def balanced_schedule(
    groups: dict[str, list[int]], steps: int, batch_size: int, seed: int
) -> list[list[int]]:
    if not isinstance(groups, dict) or not groups:
        raise ValueError("groups must be a non-empty dictionary")
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    seen_indices: set[int] = set()
    for name, indices in groups.items():
        if not isinstance(indices, list) or len(indices) == 0:
            raise ValueError(f"group '{name}' must contain a non-empty list of indices")
        for idx in indices:
            if type(idx) is not int or idx < 0:
                raise ValueError("indices must be non-negative integers")
            if idx in seen_indices:
                raise ValueError(f"duplicate index {idx} found within or across groups")
            seen_indices.add(idx)

    rng = random.Random(seed)
    group_names = list(groups.keys())
    num_groups = len(group_names)

    batches: list[list[int]] = []
    for _ in range(steps):
        shuffled_groups = list(group_names)
        rng.shuffle(shuffled_groups)
        batch: list[int] = []
        for i in range(batch_size):
            group = shuffled_groups[i % num_groups]
            batch.append(rng.choice(groups[group]))
        batches.append(batch)

    return batches
