from torch.utils.data import DataLoader

from llm.data.shards import ShardedPtDataset, ShardAwareBatchSampler, collate_shards


def iter_mixed_batches(primary_loader, replay_loader=None, replay_every=4):
    if replay_loader is not None and replay_every < 2:
        raise ValueError('replay_every must be at least 2 when replay data is enabled')

    def cycle(loader):
        while True:
            yielded = False
            for batch in loader:
                yielded = True
                yield batch
            if not yielded:
                raise ValueError('Cannot cycle an empty data loader')

    primary_batches = cycle(primary_loader)
    if replay_loader is None:
        yield from primary_batches
        return

    replay_batches = cycle(replay_loader)
    batch_index = 0
    while True:
        batch_index += 1
        if batch_index % replay_every == 0:
            yield next(replay_batches)
        else:
            yield next(primary_batches)


def load_sharded_dataset(path, seq_len, role):
    dataset = ShardedPtDataset(path, seq_len=seq_len)
    if len(dataset) == 0:
        raise ValueError(f'No {role} chunks found in {path}')
    return dataset


def build_shard_dataloader(dataset, batch_size, num_workers, pin_memory):
    return DataLoader(
        dataset,
        batch_sampler=ShardAwareBatchSampler(dataset, batch_size),
        collate_fn=collate_shards,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
