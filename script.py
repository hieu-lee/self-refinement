# plots_for_paper.py
# Usage: python plots_for_paper.py --results /path/to/results.json

import json, argparse, math, textwrap
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter

def topic_of(i):
    # 0-7: A, 8-15: C, 16-23: G, 24-30: N (31 problems total)
    if 0 <= i <= 7:   return 'A'
    if 8 <= i <= 15:  return 'C'
    if 16 <= i <= 23: return 'G'
    if 24 <= i <= 30: return 'N'
    return 'UNK'

def load(results_path):
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def models_in_order(summary):
    # Prefer a stable, nice order if present, and include only real model entries
    preferred = ['x_prime', 'x_prime_gpt5', 'gpt5_mini', 'gpt5']
    available = [
        m for m, row in summary.items()
        if isinstance(row, dict) and 'accuracy' in row
    ]
    ordered = [m for m in preferred if m in available]
    ordered += [m for m in available if m not in ordered]
    return ordered

def extract_per_problem_correct(data, model_key):
    # returns list[bool or None]
    R = data['results'].get(model_key, {})
    n = len(data['problems'])
    out = []
    for i in range(n):
        rec = R.get(str(i))
        out.append(None if rec is None else rec.get('judge', None))
    return out

def per_topic_accuracy(data, model_key):
    corr = extract_per_problem_correct(data, model_key)
    buckets = defaultdict(lambda: [0,0])  # topic -> [correct,total]
    for i, ok in enumerate(corr):
        if ok is None: continue
        t = topic_of(i)
        buckets[t][1] += 1
        if ok: buckets[t][0] += 1
    acc = {t: (c/tot if tot>0 else 0.0) for t,(c,tot) in buckets.items()}
    return acc

def difficulty_curves(data, model_key):
    # For each topic, return list of accuracy for indices 1..8 (N has only 7)
    corr = extract_per_problem_correct(data, model_key)
    res = {}
    for t in ['A','C','G','N']:
        # gather 8 (or 7) problems
        idxs = [i for i in range(len(corr)) if topic_of(i)==t]
        idxs.sort()
        vals = []
        for k, i in enumerate(idxs):
            v = corr[i]
            vals.append(1.0 if v is True else 0.0 if v is False else np.nan)
        res[t] = vals
    return res

def summary_table(data):
    # returns list of (model, accuracy, cost, latency_s, solved, total)
    out = []
    S = data['summary']
    for m, row in S.items():
        if not isinstance(row, dict) or 'accuracy' not in row: 
            continue
        out.append((m, row['accuracy'], row.get('estimated_cost_usd', None),
                    row.get('latency_s', None), row.get('solved', None), row.get('total', None),
                    row.get('input_tokens', None), row.get('output_tokens', None)))
    return out

def plot_pareto_accuracy_cost(data, save='pareto_accuracy_vs_cost.png'):
    tbl = summary_table(data)
    xs = [t[2] for t in tbl]  # cost
    ys = [t[1] for t in tbl]  # accuracy
    labs = [t[0] for t in tbl]
    plt.figure(figsize=(6,4))
    plt.scatter(xs, ys)
    for x,y,l in zip(xs,ys,labs):
        plt.annotate(l, (x,y), xytext=(5,5), textcoords='offset points', fontsize=8)
    plt.xlabel('Estimated cost (USD)')
    plt.ylabel('Accuracy')
    plt.title('Pareto: Accuracy vs Cost')
    plt.tight_layout()
    plt.savefig(save, dpi=180)
    plt.close()

def plot_accuracy_latency(data, save='accuracy_vs_latency.png'):
    tbl = summary_table(data)
    xs = [t[3] for t in tbl]  # latency
    ys = [t[1] for t in tbl]  # accuracy
    labs = [t[0] for t in tbl]
    plt.figure(figsize=(6,4))
    plt.scatter(xs, ys)
    for x,y,l in zip(xs,ys,labs):
        plt.annotate(l, (x,y), xytext=(5,5), textcoords='offset points', fontsize=8)
    plt.xlabel('Cumulative latency (s)')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs Latency')
    plt.tight_layout()
    plt.savefig(save, dpi=180)
    plt.close()

def plot_cost_per_correct(data, save='cost_per_correct.png'):
    tbl = summary_table(data)
    labs = [t[0] for t in tbl]
    vals = []
    for m, acc, cost, lat, solved, total, *_ in tbl:
        if cost is None or not solved or solved==0:
            vals.append(np.nan)
        else:
            vals.append(cost/solved)
    plt.figure(figsize=(6,4))
    plt.bar(labs, vals)
    plt.ylabel('USD per correct')
    plt.title('Cost per Correct Solution')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(save, dpi=180)
    plt.close()

def plot_token_breakdown(data, save='token_breakdown.png'):
    tbl = summary_table(data)
    labs = [t[0] for t in tbl]
    inputs = [t[6] or 0 for t in tbl]
    outputs = [t[7] or 0 for t in tbl]
    x = np.arange(len(labs))
    plt.figure(figsize=(7,4))
    plt.bar(x, inputs, label='input tokens')
    plt.bar(x, outputs, bottom=inputs, label='output tokens')
    plt.xticks(x, labs, rotation=15)
    plt.ylabel('Tokens')
    plt.title('Token Breakdown')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save, dpi=180)
    plt.close()

def plot_topic_bars(data, save='per_topic_accuracy.png'):
    models = models_in_order(data['summary'])
    topics = ['A','C','G','N']
    accs = {m: per_topic_accuracy(data, m) for m in models}
    x = np.arange(len(topics))
    w = 0.12 if len(models)>0 else 0.2
    plt.figure(figsize=(7,4))
    for j,m in enumerate(models):
        y = [accs[m].get(t, np.nan) for t in topics]
        plt.bar(x + (j - len(models)/2)*w + w/2, y, width=w, label=m)
    plt.xticks(x, topics)
    plt.ylim(0,1)
    plt.ylabel('Accuracy')
    plt.title('Per-topic Accuracy (A/C/G/N)')
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(save, dpi=180)
    plt.close()

def plot_difficulty_curves(data, save_prefix='difficulty_'):
    models = models_in_order(data['summary'])
    for t in ['A','C','G','N']:
        plt.figure(figsize=(6,4))
        for m in models:
            curves = difficulty_curves(data, m)
            y = curves[t]
            xs = list(range(1, len(y)+1))
            plt.plot(xs, y, marker='o', label=m)
        plt.xticks(xs)
        plt.ylim(0,1)
        plt.xlabel(f'{t} difficulty index')
        plt.ylabel('Accuracy')
        ttl = {'A':'Algebra','C':'Combinatorics','G':'Geometry','N':'Number Theory'}[t]
        plt.title(f'{ttl}: Accuracy vs. Difficulty')
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(f'{save_prefix}{t}.png', dpi=180)
        plt.close()

def plot_pairwise_winloss(data, save='pairwise_winloss.png'):
    models = models_in_order(data['summary'])
    n = len(models)
    corr = {m: extract_per_problem_correct(data, m) for m in models}
    mat = np.zeros((n,n), dtype=int)
    P = len(data['problems'])
    for i,a in enumerate(models):
        for j,b in enumerate(models):
            if i==j: continue
            wins = 0
            for k in range(P):
                va, vb = corr[a][k], corr[b][k]
                if va is True and vb is False: wins += 1
            mat[i,j] = wins
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(mat)
    ax.set_xticks(np.arange(n)); ax.set_yticks(np.arange(n))
    ax.set_xticklabels(models, rotation=15); ax.set_yticklabels(models)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(mat[i,j]), ha='center', va='center', fontsize=9)
    ax.set_title('Pairwise Win–Loss (A correct & B wrong)')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save, dpi=180)
    plt.close()

def plot_overhead_split(data, save='overhead_split.png'):
    # solver cost = total_cost - judge_cost
    S = data['summary']
    judge = S.get('judge_usage', {})
    judge_cost = judge.get('estimated_cost_usd', 0.0)
    judge_tokens = (judge.get('input_tokens',0) or 0) + (judge.get('output_tokens',0) or 0)
    models = [m for m in S.keys() if isinstance(S[m], dict) and 'accuracy' in S[m]]
    models = models_in_order(S)
    solver_cost = []
    solver_tokens = []
    for m in models:
        total_cost = S[m].get('estimated_cost_usd', 0.0) or 0.0
        total_tok = (S[m].get('input_tokens',0) or 0) + (S[m].get('output_tokens',0) or 0)
        # Judge usage in your schema is global; for per-model split, this shows *overall* overhead vs overall solver.
        solver_cost.append(max(total_cost - judge_cost, 0.0))
        solver_tokens.append(max(total_tok - judge_tokens, 0))
    x = np.arange(len(models))
    plt.figure(figsize=(7,4))
    plt.bar(x, solver_cost, label='solver (est.)')
    plt.bar(x, [judge_cost]*len(models), bottom=solver_cost, label='judge (global)')
    plt.xticks(x, models, rotation=15)
    plt.ylabel('Estimated cost (USD)')
    plt.title('Where the money goes: solver vs judge')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save, dpi=180)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    args = ap.parse_args()
    data = load(args.results)

    plot_pareto_accuracy_cost(data)
    plot_cost_per_correct(data)
    plot_token_breakdown(data)
    plot_topic_bars(data)
    plot_difficulty_curves(data)
    plot_pairwise_winloss(data)
    # Removed wall clock and judge usage plots

if __name__ == '__main__':
    main()
