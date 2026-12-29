import argparse
import gzip
import hashlib
import json
import os


def _belongs_to_validation(tree_id, validation_percent):
    digest = hashlib.sha256(tree_id.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') % 100 < validation_percent


def convert_messages(messages, validation_percent=5):
    if not 0 <= validation_percent < 100:
        raise ValueError('validation_percent must be between 0 and 99')

    accepted = {}
    for row in messages:
        if row.get('lang') != 'en' or row.get('deleted', False) or row.get('review_result') is False:
            continue
        message_id = row.get('message_id')
        text = row.get('text')
        if not message_id or not isinstance(text, str) or not text.strip():
            continue
        if row.get('role') not in ('prompter', 'assistant'):
            continue
        if message_id in accepted:
            raise ValueError(f'Duplicate OASST message_id: {message_id}')
        accepted[message_id] = row

    examples = {'train': [], 'validation': []}
    for message_id in sorted(accepted):
        target = accepted[message_id]
        if target['role'] != 'assistant':
            continue

        path = []
        seen = set()
        current = target
        while current is not None:
            current_id = current['message_id']
            if current_id in seen:
                path = []
                break
            seen.add(current_id)
            path.append(current)
            parent_id = current.get('parent_id')
            current = accepted.get(parent_id) if parent_id else None
            if parent_id and current is None:
                path = []
                break

        if not path:
            continue
        path.reverse()
        if path[0]['role'] != 'prompter' or path[-1]['role'] != 'assistant':
            continue
        if any(path[i]['role'] == path[i - 1]['role'] for i in range(1, len(path))):
            continue

        tree_id = target.get('message_tree_id') or path[0]['message_id']
        if any((row.get('message_tree_id') or tree_id) != tree_id for row in path):
            continue
        split = 'validation' if _belongs_to_validation(tree_id, validation_percent) else 'train'
        text = ''.join(
            f"<|{'user' if row['role'] == 'prompter' else 'assistant'}|> {row['text'].strip()}\n"
            for row in path
        ) + '<|endofdialog|>'
        examples[split].append({'text': text})

    return examples


def read_messages(path):
    with gzip.open(path, 'rt', encoding='utf-8') as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f'Invalid JSON in {path} at line {line_number}') from error


def write_jsonl(path, rows):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Convert OASST1 messages into English dialogue examples.')
    parser.add_argument('--input', default=r'data\OASST1\2023-04-12_oasst_ready.messages.jsonl.gz')
    parser.add_argument('--out-dir', default=r'data\OASST1\prepared')
    parser.add_argument('--validation-percent', type=int, default=5)
    args = parser.parse_args()

    examples = convert_messages(read_messages(args.input), args.validation_percent)
    for split, rows in examples.items():
        path = os.path.join(args.out_dir, f'{split}.jsonl')
        write_jsonl(path, rows)
        print(f'{split}: {len(rows)} assistant examples -> {path}', flush=True)


if __name__ == '__main__':
    main()
