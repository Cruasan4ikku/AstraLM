import argparse
import sentencepiece as spm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', nargs='?', default='tokenizer.model')
    args = parser.parse_args()
    model = args.model
    try:
        sp = spm.SentencePieceProcessor()
        sp.load(model)
    except Exception as error:
        print('ERROR loading model:', model, error)
        raise SystemExit(2)

    markers = ['<|user|>', '<|assistant|>', '<|endoftext|>', '<|endofdialog|>']
    for marker in markers:
        try:
            ids = sp.encode(marker, out_type=int)
            pieces = [sp.id_to_piece(i) for i in ids]
            print(marker, '-> ids=', ids, 'len=', len(ids), 'pieces=', pieces)
        except Exception as error:
            print('ERROR encoding', marker, error)


if __name__ == '__main__':
    main()
