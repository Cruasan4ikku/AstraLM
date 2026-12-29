import argparse
import torch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('path', nargs='?', default='data/Tokens/tokenized.shard0.pt')
    args = parser.parse_args()
    path = args.path
    try:
        x = torch.load(path, map_location='cpu')
    except Exception as error:
        print('ERROR loading shard:', error)
        raise SystemExit(2)

    print('shard keys:', list(x.keys()))
    chunks = x.get('chunks', [])
    print('num_chunks:', len(chunks))
    if not chunks:
        return

    sample = chunks[0]
    print('sample keys:', list(sample.keys()))
    labels = sample.get('labels')
    if labels is None:
        print('no labels found')
        return

    print('labels length:', len(labels))
    print('labels[:200]:')
    print(labels[:200])

    non_masked = [i for i, v in enumerate(labels) if v != -100]
    print('first non-masked indices (20):', non_masked[:20])


if __name__ == '__main__':
    main()
