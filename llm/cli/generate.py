import argparse
import torch
from llm.core.inference import (
    clean_text,
    decode_assistant_response,
    decode_generated,
    decode_raw_continuation,
    encode_stop_sequence,
    format_chat_prompt,
    is_gibberish,
    load_model_and_tokenizer,
)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--tokenizer', default='tokenizer.model')
    p.add_argument('--ckpt', default='checkpoints/final.pt')
    p.add_argument('--prompt', default='Hello! How are you?')
    p.add_argument('--raw-prompt', action='store_true', help='Continue raw text without chat markers')
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--top-p', type=float, default=0.9, help='Nucleus sampling probability (0 = disabled)')
    p.add_argument('--repetition-penalty', type=float, default=1.2)
    p.add_argument('--greedy', action='store_true', help='Use greedy decoding')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()

    model, sp, cfg = load_model_and_tokenizer(args.tokenizer, args.ckpt, cfg_path=args.config, device=args.device)

    prompt = args.prompt if args.raw_prompt else format_chat_prompt(args.prompt)
    ids = sp.encode(prompt, out_type=int)
    input_ids = torch.tensor([ids], dtype=torch.long).to(args.device)
    stop_sequences = [encode_stop_sequence('<|endoftext|>', sp)]

    with torch.no_grad():
        out_ids = model.generate(input_ids, max_new_tokens=args.max_new_tokens,
                                 temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                                 greedy=args.greedy, repetition_penalty=args.repetition_penalty,
                                 stop_sequences=stop_sequences)

    decode_output = decode_raw_continuation if args.raw_prompt else decode_assistant_response
    text = decode_output(out_ids[0, input_ids.size(1):].tolist(), sp)
    text = clean_text(text)

    if is_gibberish(text) and not args.greedy:
        with torch.no_grad():
            out_ids = model.generate(input_ids, max_new_tokens=args.max_new_tokens, greedy=True,
                                     stop_sequences=stop_sequences)
        text = decode_output(out_ids[0, input_ids.size(1):].tolist(), sp)
        text = clean_text(text)

    print('=== Prompt ===')
    print(args.prompt)
    print('\n=== Generation ===')
    print(text)
