import argparse
import torch
from llm.core.inference import (
    decode_assistant_response,
    encode_stop_sequence,
    format_chat_prompt,
    load_model_and_tokenizer,
)


def run_chat(model, sp, device, max_new_tokens=64, temperature=0.8, top_k=50):
    print("Interactive chat. Type 'exit' to quit.")
    history = []
    while True:
        try:
            prompt = input('> ')
        except EOFError:
            break
        if not prompt:
            continue
        if prompt.strip().lower() in ('exit', 'quit'):
            break

        formatted_prompt = format_chat_prompt(prompt, history)
        ids = sp.encode(formatted_prompt, out_type=int)
        input_ids = torch.tensor([ids], dtype=torch.long).to(device)
        stop_sequences = [encode_stop_sequence('<|endoftext|>', sp)]
        with torch.no_grad():
            out_ids = model.generate(input_ids, max_new_tokens=max_new_tokens,
                                     temperature=temperature, top_k=top_k, greedy=True,
                                     stop_sequences=stop_sequences)
        text = decode_assistant_response(out_ids[0, input_ids.size(1):].tolist(), sp)
        history.append(('<|user|>', prompt.strip()))
        history.append(('<|assistant|>', text))
        print('\n' + text + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--tokenizer', default='tokenizer.model')
    p.add_argument('--ckpt', default='checkpoints/final.pt')
    p.add_argument('--device', default='cpu')
    p.add_argument('--max-new-tokens', type=int, default=40)
    p.add_argument('--temperature', type=float, default=0.2)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--greedy', action='store_true', default=True, help='Use greedy decoding (recommended for coherent replies)')
    args = p.parse_args()

    model, sp, cfg = load_model_and_tokenizer(
        args.tokenizer,
        args.ckpt,
        cfg_path=args.config,
        device=args.device,
    )
    run_chat(model, sp, torch.device(args.device), max_new_tokens=args.max_new_tokens,
             temperature=args.temperature, top_k=args.top_k,)
