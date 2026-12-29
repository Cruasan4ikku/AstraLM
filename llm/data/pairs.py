def parse_pairs_from_file(path):
    pairs = []
    with open(path, 'r', encoding='utf-8', errors='replace') as input_file:
        for raw_line in input_file:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split('\t', 1)
            if len(parts) != 2:
                continue
            prompt, answer = (part.strip() for part in parts)
            if prompt and answer:
                pairs.append((prompt, answer))
    return pairs
