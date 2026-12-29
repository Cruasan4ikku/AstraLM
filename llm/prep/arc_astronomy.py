import argparse
import io
import json
import os
import re
import urllib.request

import pyarrow.parquet as pq


DATASET = 'allenai/ai2_arc'
CONFIG = 'ARC-Easy'
LICENSE = 'CC-BY-SA-4.0'
DATASET_CARD = 'https://huggingface.co/datasets/allenai/ai2_arc'
PARQUET_API = 'https://huggingface.co/api/datasets/allenai/ai2_arc/parquet/ARC-Easy/{split}/0.parquet'
ASTRONOMY_TERMS = re.compile(
    r'\b('
    r'astronom\w*|planet\w*|solar system|exoplanet\w*|galax\w*|orbit\w*|'
    r'black hole\w*|moon\b|lunar\b|comet\w*|telescope\w*|universe\b|nebula\w*|'
    r'satellite\w*|eclipse\w*|constellation\w*|milky way|supernova\w*|'
    r'light[- ]year\w*|mars\b|jupiter\b|saturn\b|venus\b|mercury\b|'
    r'neptune\b|uranus\b|asteroid\w*|sun\b|star\w*'
    r')\b',
    re.IGNORECASE,
)
OFF_TOPIC_TERMS = re.compile(
    r'\b('
    r'plant\w*|photosynthesis|water cycle|glacier\w*|fence\w*|circuit\w*|'
    r'compass\w*|chew\w*|starch\w*|mold\w*|fung\w*|organism\w*|bacter\w*|'
    r'microorganism\w*|digest\w*|heart\b|muscle\w*|weather\w*|rainbow\w*|'
    r'ocean\w*|evaporat\w*|helium balloon|periodic table|cat jumps|'
    r'automobile\w*|soil\b|seeds?\b'
    r')\b',
    re.IGNORECASE,
)


def load_split(split):
    if split not in ('train', 'validation'):
        raise ValueError(f'Unsupported split: {split}')
    request = urllib.request.Request(
        PARQUET_API.format(split=split),
        headers={'User-Agent': 'LLM-astronomy-data-prep/1.0'},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        table = pq.read_table(io.BytesIO(response.read()))
    return table.to_pylist()


def convert_rows(rows):
    examples = []
    seen_ids = set()
    matched = 0
    for row in rows:
        question = row.get('question')
        if not isinstance(question, str) or not ASTRONOMY_TERMS.search(question):
            continue
        matched += 1
        if OFF_TOPIC_TERMS.search(question):
            continue

        source_id = row.get('id')
        if not source_id or source_id in seen_ids:
            raise ValueError(f'Missing or duplicate ARC row id: {source_id!r}')
        seen_ids.add(source_id)

        choices = row.get('choices') or {}
        labels = choices.get('label') or []
        texts = choices.get('text') or []
        answer_key = row.get('answerKey')
        if len(labels) != len(texts) or answer_key not in labels:
            raise ValueError(f'Invalid choices or answer key for ARC row {source_id}')
        answer = texts[labels.index(answer_key)]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f'Empty correct answer for ARC row {source_id}')

        options = '\n'.join(f'{label}. {text}' for label, text in zip(labels, texts))
        prompt = f'{question.strip()}\nChoose the best answer:\n{options}'
        text = f'<|user|> {prompt}\n<|assistant|> {answer.strip()}\n<|endofdialog|>'
        examples.append({
            'text': text,
            'source_id': source_id,
            'source_dataset': DATASET,
            'source_license': LICENSE,
        })
    return examples, matched - len(examples)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(
        description='Prepare astronomy-related ARC-Easy questions as conversational examples.'
    )
    parser.add_argument('--out-dir', default=r'data\Astronomy\arc_easy')
    args = parser.parse_args()

    splits = {}
    excluded = {}
    for split in ('train', 'validation'):
        examples, excluded_count = convert_rows(load_split(split))
        if not examples:
            raise ValueError(f'No astronomy examples matched ARC-Easy {split}')
        splits[split] = examples
        excluded[split] = excluded_count
        path = os.path.join(args.out_dir, f'{split}.jsonl')
        write_jsonl(path, examples)
        print(
            f'{split}: {len(examples)} astronomy examples '
            f'({excluded_count} off-topic keyword matches excluded) -> {path}',
            flush=True,
        )

    metadata = {
        'dataset': DATASET,
        'config': CONFIG,
        'license': LICENSE,
        'dataset_card': DATASET_CARD,
        'filter': ASTRONOMY_TERMS.pattern,
        'off_topic_filter': OFF_TOPIC_TERMS.pattern,
        'splits': {name: len(rows) for name, rows in splits.items()},
        'excluded_keyword_matches': excluded,
        'excluded_splits': ['test'],
    }
    metadata_path = os.path.join(args.out_dir, 'source_metadata.json')
    with open(metadata_path, 'w', encoding='utf-8', newline='\n') as output:
        json.dump(metadata, output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(f'Source metadata -> {metadata_path}', flush=True)


if __name__ == '__main__':
    main()
