"""Teach a lesion type the models never trained on: words and a few examples vs an ordinary classifier.

One lesion type (--hide) is removed from training entirely: every episode that asked for it, and
every episode in which the tip saw it in its own tube (bead_colour), is dropped from the training
split, so neither model learns to answer "no" to it. (A hidden lesion glimpsed from a parent tube
in some other episode can't be traced from the labels and may remain as an unlabelled background;
it is never a positive.)

Both models then meet the hidden type on test frames (test-split episodes that asked for it):

    Qwen, LoRA-tuned on the two known types (training prompts carry the lesion's name, half of them
    also a one-line description, in a few wordings, so the model learns to read descriptions):
        name        the bare question with the new lesion's name
        correct     plus a correct one-line description
        wrong       plus a wrong description (another lesion's look)
        examples    the bare question after --k labelled frames of the new type
        both        description and examples
    the same five with the off-the-shelf Qwen (base_*), unless --skip-base
    CNN trained on the two known types:
        cnn_k<k>    logistic regression on the CNN's features of the same k examples (and larger k
                    from --cnn-k, to show how many examples it needs). A name or description means
                    nothing to it.

The few examples come from validation episodes, never test. Cutoffs are fitted on validation frames
of the KNOWN types only (no labelled frame of the new type is used except the k examples), and
AUROC, which needs no cutoff, is reported next to balanced accuracy. The key comparison is
correct vs wrong description: if they score the same, the words are not doing the work.

    pip install peft
    for h in narrowing bump rough; do
      python -m hybnetic_sim.vlm_holdout --hide $h --frames data/frames_lesion data/frames_narrowing
    done
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .vlm_eval import TARGET_TEXT
from .vlm_lora import Qwen, add_data_args, pick_eval, report, setup, train_sampler

CTX = ('This image is from a small camera at the tip of a catheter moving inside a tube phantom '
       'that mimics a blood vessel. ')
DEFS = {
    'bump': ['a smooth raised dome sticking out of the tube wall, the same colour as the wall',
             'a rounded lump that bulges into the lumen from one side',
             'a single smooth swelling on the wall, like a small hill'],
    'rough': ['a small patch of many tiny nodules on the tube wall, the same colour as the wall',
              'a cluster of little bumps that makes one area of the wall look grainy',
              'an uneven, pebbled spot on the wall made of many small beads'],
    'narrowing': ['a ring where the tube suddenly becomes narrower, the same colour as the wall',
                  'a band around the whole tube that makes the opening smaller',
                  'a circular constriction: the lumen ahead shrinks to a smaller hole'],
}
WRONG = {'bump': 'narrowing', 'rough': 'bump', 'narrowing': 'rough'}     # describe it as another type


def prompt(t, desc=None):
    q = f'Is there {TARGET_TEXT[t]} visible in this image? Answer Yes or No.'
    return CTX + (f'{TARGET_TEXT[t].capitalize()} looks like this: {desc}. ' if desc else '') + q


def cond_turns(d, i, cond, hide, examples):
    desc = {'correct': DEFS[hide][0], 'both': DEFS[hide][0], 'wrong': DEFS[WRONG[hide]][0]}.get(cond)
    turns = []
    if cond in ('examples', 'both') and examples:
        for j, y in examples:
            turns.append((d['images'][j], prompt(hide, desc), 'Yes' if y else 'No'))
    turns.append((d['images'][i], prompt(hide, desc), None))
    return turns


def pick_examples(d, lab, val_h, k, rng):
    """k labelled frames of the hidden type (half positive), from different episodes where possible."""
    ex = []
    for y in (1, 0):
        c = val_h[lab[val_h] == y]
        rng.shuffle(c)
        seen = set()
        for j in c:
            if len([e for e in ex if e[1] == y]) >= k // 2:
                break
            if d['episode'][j] in seen and len(seen) < len(np.unique(d['episode'][c])):
                continue
            seen.add(d['episode'][j])
            ex.append((int(j), y))
    rng.shuffle(ex)
    return ex


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap, None)
    ap.add_argument('--hide', choices=tuple(TARGET_TEXT), required=True)
    ap.add_argument('--k', type=int, default=4, help='labelled examples of the new type')
    ap.add_argument('--cnn-k', default='4,16,64', help='example counts for the CNN probe')
    ap.add_argument('--cnn-arch', choices=('small', 'resnet18'), default='small')
    ap.add_argument('--cnn-steps', type=int, default=4000)
    ap.add_argument('--steps', type=int, default=3000, help='LoRA training frames')
    ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--qwen-k', default='4,16', help='in-context example counts for Qwen')
    ap.add_argument('--adapt-k', default='16,64',
                    help='after the main run, briefly fine-tune the LoRA on this many labelled frames of the new type')
    ap.add_argument('--n-test-hidden', type=int, default=300)
    ap.add_argument('--skip-base', action='store_true')
    ap.add_argument('--skip-qwen', action='store_true', help='CNN only (quick)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    out = Path(a.out or f'runs/vlm_holdout_{a.hide}')
    H = a.hide

    d, lab, hard, split, in_dom, val_idx, test_idx, rng = setup(a, verbose=False)
    t = d['target'].astype(str)
    seen_h = (t == H) | (d['bead_colour'].astype(str) == H)
    hidden_eps = np.unique(d['episode'][seen_h])
    hid = np.isin(d['episode'], hidden_eps)
    known_split = split.copy()
    known_split[hid & (split == 'train')] = 'skip'          # nothing of H in training
    known_split[hid & (split == 'val')] = 'skip'            # val (cutoffs) = known types only
    val_known = pick_eval(known_split, lab, hard, 'val', a.n_val, rng)
    h_split = np.where(t == H, split, 'skip')
    h_split[lab < 0] = 'skip'
    test_h = pick_eval(h_split, lab, hard, 'test', a.n_test_hidden, rng)
    examples = pick_examples(d, lab, np.flatnonzero(h_split == 'val'), a.k, rng)
    draw = train_sampler(d, lab, hard, known_split, a, rng)

    n_tr = (known_split == 'train').sum()
    print(f'hidden: {H}. train {n_tr} frames of {", ".join(k for k in TARGET_TEXT if k != H)} '
          f'({len(hidden_eps)} episodes with {H} removed); val (known) {len(val_known)}; '
          f'test {H}: {len(test_h)} frames ({int((lab[test_h] == 1).sum())} positive, {int(hard[test_h].sum())} hard '
          f'negatives); {len(examples)} examples from val episodes')
    s = [draw() for _ in range(2000)]
    assert not (t[s] == H).any(), 'hidden type leaked into training'
    if a.dry_run:
        print('train draw targets:', {k: float((t[s] == k).mean()) for k in TARGET_TEXT})
        return
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    rep = lambda name, sv, st: report(name, sv, lab[val_known], st, d, lab, hard, test_h, in_dom, rng, a.boot)

    # ---------------- CNN
    from .cnn_baseline import Trainer
    print('CNN on known types:')
    tr = Trainer(a.cnn_arch, a.device)
    t_fit = time.time()
    tr.fit(d, lab, draw, a.cnn_steps, 64, 2e-3 if a.cnn_arch == 'small' else 3e-4, log_every=1000)
    res['timing'] = {'cnn_train_known_s': round(time.time() - t_fit, 1)}
    torch = tr.torch
    val_h = np.flatnonzero(h_split == 'val')
    for k in [int(x) for x in a.cnn_k.split(',')]:
        ex = examples if k == a.k else pick_examples(d, lab, val_h, k, np.random.default_rng(a.seed + k))
        if len(ex) < 2 or len({y for _, y in ex}) < 2:
            continue
        j = np.array([e[0] for e in ex])
        t_adapt = time.time()
        X = torch.as_tensor(tr.features(d, j))
        mu, sd = X.mean(0), X.std(0) + 1e-6
        y = torch.as_tensor([float(e[1]) for e in ex])
        w = torch.zeros(X.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200)

        def closure():
            opt.zero_grad()
            z = ((X - mu) / sd) @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + 1e-2 * (w * w).sum()
            loss.backward()
            return loss
        opt.step(closure)
        adapt_s = time.time() - t_adapt
        t_ans = time.time()
        with torch.no_grad():
            p = torch.sigmoid(((torch.as_tensor(tr.features(d, test_h)) - mu) / sd) @ w + b).numpy()
        per_frame = (time.time() - t_ans) / len(test_h)
        # Cutoff: the probe is trained on H itself, so 0.5 is its natural cut; no known-type val needed.
        res[f'cnn_k{len(ex)}'] = report(f'cnn_k{len(ex)}', None, None, p, d, lab, hard, test_h, in_dom,
                                        rng, a.boot, cut=0.5)
        res[f'cnn_k{len(ex)}'].update(k=len(ex), adapt_s=round(adapt_s, 3), sec_per_frame=round(per_frame, 5))
    del tr
    torch.cuda.empty_cache()

    if not a.skip_qwen:
        qk = [int(x) for x in a.qwen_k.split(',') if x]
        ex_k = {k: (examples if k == a.k else pick_examples(d, lab, val_h, k, np.random.default_rng(a.seed + k)))
                for k in qk}

        def run_conditions(vlm, tag):
            # Known-type val frames, bare question with their own name: fits the cutoff.
            sv = np.array([vlm.score([(d['images'][i], prompt(t[i]), None)]) for i in val_known])
            runs = [('name', 'name', []), ('correct', 'correct', []), ('wrong', 'wrong', [])]
            runs += [(f'examples_k{k}', 'examples', ex_k[k]) for k in qk]
            runs += [(f'both_k{qk[0]}', 'both', ex_k[qk[0]])]
            for name, c, ex in runs:
                t1 = time.time()
                st = np.array([vlm.score(cond_turns(d, i, c, H, ex)) for i in test_h])
                res[f'{tag}_{name}'] = rep(f'{tag}_{name}', sv, st)
                res[f'{tag}_{name}'].update(k=len(ex), adapt_s=0.0,
                                            sec_per_frame=round((time.time() - t1) / len(test_h), 4))
            return sv

        if not a.skip_base:
            print('Off-the-shelf Qwen:')
            base = Qwen(a.model, a.upscale)
            run_conditions(base, 'base')
            del base
            torch.cuda.empty_cache()

        print('LoRA on known types (names, half with a description):')
        vlm = Qwen(a.model, a.upscale, lora={'r': a.rank})
        opt = torch.optim.AdamW([p for p in vlm.model.parameters() if p.requires_grad], lr=a.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda k: min(1.0, (k + 1) / 20) * max(0.05, 1 - k / max(1, a.steps // a.accum)))
        vlm.model.train()
        t0, losses = time.time(), []
        for step in range(a.steps):
            i = draw()
            desc = DEFS[t[i]][rng.integers(3)] if rng.random() < 0.5 else None
            m = vlm.margin([(d['images'][i], prompt(t[i], desc), None)])
            y = torch.tensor(float(lab[i]), device=vlm.model.device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m, y) / a.accum
            loss.backward()
            losses.append(float(loss.detach()) * a.accum)
            if (step + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in vlm.model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if (step + 1) % 500 == 0:
                print(f'  step {step + 1}/{a.steps}  loss {np.mean(losses[-500:]):.3f}  '
                      f'{(time.time() - t0) / 60:.1f} min', flush=True)
        vlm.model.eval()
        vlm.model.save_pretrained(out / 'adapter')
        res['timing']['lora_train_known_s'] = round(time.time() - t0, 1)
        sv = run_conditions(vlm, 'lora')

        # Response to a changed task: a short LoRA update on k labelled frames of the new type,
        # timed, then the bare question. Each k starts from the known-type adapter.
        state = {n: p.detach().clone() for n, p in vlm.model.named_parameters() if p.requires_grad}
        for k in [int(x) for x in a.adapt_k.split(',') if x]:
            ex = pick_examples(d, lab, val_h, k, np.random.default_rng(a.seed + 100 + k))
            if len({y for _, y in ex}) < 2:
                continue
            with torch.no_grad():
                for n, p in vlm.model.named_parameters():
                    if n in state:
                        p.copy_(state[n])
            opt = torch.optim.AdamW([p for p in vlm.model.parameters() if p.requires_grad], lr=a.lr)
            n_steps = min(200, 6 * len(ex))
            vlm.model.train()
            t1 = time.time()
            for step in range(n_steps):
                j, y = ex[step % len(ex)]
                desc = DEFS[H][rng.integers(3)] if rng.random() < 0.5 else None
                m = vlm.margin([(d['images'][j], prompt(H, desc), None)])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    m, torch.tensor(float(y), device=vlm.model.device)) / 4
                loss.backward()
                if (step + 1) % 4 == 0:
                    opt.step()
                    opt.zero_grad()
            adapt_s = time.time() - t1
            vlm.model.eval()
            t1 = time.time()
            st = np.array([vlm.score(cond_turns(d, i, 'name', H, [])) for i in test_h])
            name = f'lora_update_k{len(ex)}'
            res[name] = rep(name, sv, st)
            res[name].update(k=len(ex), adapt_s=round(adapt_s, 1),
                             sec_per_frame=round((time.time() - t1) / len(test_h), 4))

    res['config'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(a).items()}
    res['examples'] = [[int(j), int(y)] for j, y in examples]
    (out / 'summary.json').write_text(json.dumps(res, indent=2))
    print(f'\nhidden type: {H}   (AUROC needs no cutoff; bal_acc uses a cutoff from known-type val frames)')
    print(f'{"":18s} {"k":>3s} {"auroc":>6s} {"bal_acc [95% CI]":>20s} {"recall":>6s} {"hardFP":>6s} '
          f'{"adapt s":>8s} {"s/frame":>8s}')
    for k, v in res.items():
        if isinstance(v, dict) and 'all' in v:
            m = v['all']
            b = m['balanced_accuracy']
            print(f'{k:18s} {v.get("k", 0):3d} {m["auroc"][0]:6.2f}  {b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]   '
                  f'{m["recall"][0]:6.2f} {m["hard_negative_fpr"][0]:6.2f} {v.get("adapt_s", 0):8.1f} '
                  f'{v.get("sec_per_frame", 0):8.4f}')
    print('timing:', res.get('timing'))
    print('wrote', out / 'summary.json')


if __name__ == '__main__':
    main()
