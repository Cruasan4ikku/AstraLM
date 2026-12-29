import argparse
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from llm.data.shards import ShardedPtDataset, collate_shards
from llm.core.inference import load_model_and_tokenizer


def evaluate(model, dataset, device, batch_size=1):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_shards)
    total_loss = 0.0
    total_tokens = 0
    model.eval()

    with torch.inference_mode():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'][:, 1:].to(device)
            attention_mask = batch['attention_mask'][:, :-1].to(device)
            logits = model(input_ids[:, :-1], attention_mask=attention_mask)
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
                reduction='sum',
            )
            target_tokens = int((labels != -100).sum().item())
            total_loss += float(loss_sum.item())
            total_tokens += target_tokens

    if total_tokens == 0:
        raise ValueError('Validation data contains no unmasked assistant tokens')
    mean_loss = total_loss / total_tokens
    perplexity = math.exp(mean_loss) if mean_loss < 700 else float('inf')
    return mean_loss, perplexity, total_tokens


def main():
    parser = argparse.ArgumentParser(description='Evaluate assistant-token loss on a held-out shard dataset.')
    parser.add_argument('--data', required=True, help='Directory or glob containing validation .pt shards')
    parser.add_argument('--tokenizer', default='data/Tokens/tokenizer.model')
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')

    device = torch.device(args.device)
    model, _, _ = load_model_and_tokenizer(args.tokenizer, args.ckpt, args.config, device)
    dataset = ShardedPtDataset(args.data)
    if len(dataset) == 0:
        raise ValueError(f'No validation chunks found in {args.data}')

    loss, perplexity, token_count = evaluate(model, dataset, device, args.batch_size)
    print(f'validation_loss={loss:.4f} validation_perplexity={perplexity:.2f} target_tokens={token_count}')


if __name__ == '__main__':
    main()
