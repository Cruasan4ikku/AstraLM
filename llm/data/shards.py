import os
import glob
import random
import torch
from torch.utils.data import Dataset, Sampler


class ShardedPtDataset(Dataset):
    """Dataset over .shardN.pt files produced by prepare_corpus.py.

    Supports lazy loading of shard files to avoid keeping all shards in memory.
    Each shard is expected to be a dict {'chunks': [ { 'input_ids': [...], 'labels': [...], 'attention_mask': [...] }, ... ]}
    """
    def __init__(self, path, seq_len=192):
        self.seq_len = seq_len
        if os.path.isdir(path):
            pattern = os.path.join(path, '*.pt')
            files = sorted(glob.glob(pattern))
        else:
            files = sorted(glob.glob(path))
            if not files and os.path.exists(path):
                files = [path]
        self.shard_paths = [p for p in files if p.endswith('.pt')]
        self.shard_counts = []
        self.offsets = [0]
        for shard_idx, p in enumerate(self.shard_paths, start=1):
            print(f'Indexing shard {shard_idx}/{len(self.shard_paths)}: {p}', flush=True)
            try:
                obj = torch.load(p, map_location='cpu')
                chunks = obj.get('chunks', [])
                if isinstance(chunks, dict):
                    cnt = len(chunks['input_ids'])
                else:
                    cnt = len(chunks)
            except Exception as e:
                raise RuntimeError(f'Failed to index shard {p}') from e
            self.shard_counts.append(cnt)
            self.offsets.append(self.offsets[-1] + cnt)
        self.length = self.offsets[-1]
        self._cache_idx = None
        self._cache_data = None

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if idx < 0:
            idx = self.length + idx
        if idx < 0 or idx >= self.length:
            raise IndexError
        import bisect
        shard_idx = bisect.bisect_right(self.offsets, idx) - 1
        if shard_idx < 0 or shard_idx >= len(self.shard_counts):
            raise IndexError
        inner = idx - self.offsets[shard_idx]

        if self._cache_idx != shard_idx:
            try:
                obj = torch.load(self.shard_paths[shard_idx], map_location='cpu')
                self._cache_data = obj.get('chunks', [])
                self._cache_idx = shard_idx
            except Exception as e:
                raise RuntimeError(f'Failed to load shard {self.shard_paths[shard_idx]}') from e

        if isinstance(self._cache_data, dict):
            chunk = {key: value[inner] for key, value in self._cache_data.items()}
        else:
            chunk = self._cache_data[inner]
        return chunk


class ShardAwareBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, block_size=512):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        if block_size < 1:
            raise ValueError('block_size must be positive')
        self.dataset = dataset
        self.batch_size = batch_size
        self.block_size = block_size

    def __iter__(self):
        blocks = []
        for shard_idx, count in enumerate(self.dataset.shard_counts):
            start = self.dataset.offsets[shard_idx]
            for block_start in range(start, start + count, self.block_size):
                block_stop = min(block_start + self.block_size, start + count)
                indices = list(range(block_start, block_stop))
                random.shuffle(indices)
                blocks.append(indices)

        random.shuffle(blocks)
        for indices in blocks:
            for batch_start in range(0, len(indices), self.batch_size):
                yield indices[batch_start:batch_start + self.batch_size]

    def __len__(self):
        total = 0
        for count in self.dataset.shard_counts:
            for block_start in range(0, count, self.block_size):
                block_count = min(self.block_size, count - block_start)
                total += (block_count + self.batch_size - 1) // self.batch_size
        return total


def collate_shards(batch):
    import torch
    input_ids = torch.stack([torch.as_tensor(b['input_ids'], dtype=torch.long) for b in batch])
    labels = torch.stack([torch.as_tensor(b['labels'], dtype=torch.long) for b in batch])
    attention_mask = torch.stack([torch.as_tensor(b['attention_mask'], dtype=torch.long) for b in batch])
    return {'input_ids': input_ids, 'labels': labels, 'attention_mask': attention_mask}
