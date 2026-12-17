"""Stage 0: train the WordPiece tokenizer and MLM-pretrain AraMiniBERT on unlabeled text (run once, ~40 min on 2 CPUs).
The notebook loads these artifacts if they exist (and calls the same functions if they don't)."""
import json, sys, torch
sys.path.insert(0, '.')
from afc.data import load_arastance, load_ans, load_astd
from afc.nn import ArabicWordPiece, MiniBERT, set_seed, count_params
from afc.pretrain import build_mlm_sequences, pretrain_mlm

def unlabeled_texts(c, a, stance, claim, astd):
    # unlabeled text only: all news articles (no stance labels used), opinion tweets, ANS *train* sentences, train claims
    return (list(a.text) + list(astd.text) + list(stance['train'].s1) + list(stance['train'].s2)
            + list(claim['train'].claim_s) + list(c[c.split == 'train'].claim))

if __name__ == '__main__':
    set_seed(42)
    c, a, p = load_arastance('data/raw/arastance'); stance, claim = load_ans('data/raw/ans'); astd = load_astd('data/raw/astd_tweets.txt')
    texts = unlabeled_texts(c, a, stance, claim, astd)
    tok = ArabicWordPiece.train(texts, vocab_size=16000); tok.save('artifacts/wordpiece.json')
    seqs = build_mlm_sequences(tok, texts, 128)
    enc = MiniBERT(tok.vocab_size, d=256, layers=4, heads=4, ff=1024)
    print('sequences', len(seqs), 'params', count_params(enc), flush=True)
    hist, head = pretrain_mlm(enc, tok, seqs, epochs=5, bs=32, lr=1e-3, log=lambda s: print(s, flush=True))
    torch.save({'cfg': enc.cfg, 'state': enc.state_dict(), 'mlm_head': {k: v for k, v in head.state_dict().items() if not k.startswith('enc.')}}, 'artifacts/aramini_bert_mlm.pt')
    json.dump(hist, open('artifacts/mlm_history.json', 'w'))
    print('saved', flush=True)
