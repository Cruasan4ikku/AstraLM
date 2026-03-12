import argparse
import torch
from generate import load_model_and_tokenizer, decode_generated


def run_chat(model, sp, device, max_new_tokens=64, temperature=0.8, top_k=50):
    print("Interactive chat. Type 'exit' to quit. Include style tags like [Friendly].")
    while True:
        try:
            prompt = input('> ')
        except EOFError:
            break
        if not prompt:
            continue
        if prompt.strip().lower() in ('exit', 'quit'):
            break

        # detect optional style tag at start
        import re
        m = re.match(r"^\s*(\[[^\]]+\])\s*(.*)$", prompt)
        style = None
        body = prompt
        if m:
            style = m.group(1)
            body = m.group(2)

        # simple greeting handling: short greetings get canned, logical replies
        def is_greeting(s: str) -> bool:
            s2 = s.strip().lower()
            s2 = re.sub(r"[^a-z0-9\s]", '', s2)
            return s2 in ('hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening')

        canned = {
            '[Friendly]': 'Hi, how can I help you?',
            '[Formal]': 'Hello, how may I assist you?',
            '[Humorous]': 'Hey there! What can I help you with today?',
            '[Teacher]': 'Hello — how can I help you learn today?',
            '[Assistant]': 'Hi, how can I assist you today?'
        }

        if is_greeting(body):
            key = style if style in canned else '[Friendly]'
            print('\n' + canned.get(key, canned['[Friendly]']) + '\n')
            continue

        ids = sp.encode(prompt, out_type=int)

        ids = [i + 1 for i in ids]
        input_ids = torch.tensor([ids], dtype=torch.long).to(device)
        with torch.no_grad():
            out_ids = model.generate(input_ids, max_new_tokens=max_new_tokens,
                                     temperature=temperature, top_k=top_k, greedy=True)
        text = decode_generated(out_ids[0].tolist(), sp)
        print('\n' + text + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tokenizer', default='tokenizer.model')
    p.add_argument('--ckpt', default='checkpoints/final.pt')
    p.add_argument('--device', default='cpu')
    p.add_argument('--max-new-tokens', type=int, default=40)
    p.add_argument('--temperature', type=float, default=0.2)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--greedy', action='store_true', default=True, help='Use greedy decoding (recommended for coherent replies)')
    args = p.parse_args()

    model, sp, cfg = load_model_and_tokenizer(args.tokenizer, args.ckpt, cfg_path='config.yaml', device=args.device)
    # If user asked for greedy, pass through; otherwise default behavior: try greedy fallback in generate
    run_chat(model, sp, torch.device(args.device), max_new_tokens=args.max_new_tokens,
             temperature=args.temperature, top_k=args.top_k,)
