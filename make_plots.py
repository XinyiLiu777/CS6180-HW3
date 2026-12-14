"""Produce figures from actual score and timing files only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path('results')
out = root / 'plots'
out.mkdir(parents=True, exist_ok=True)
scores = json.loads((root / 'quality/scores.json').read_text())
sweep = [r for r in scores if r['run'].startswith('t')]
x = [float(r['run'][1:]) for r in sweep]
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.errorbar(x, [r['pass@1'] for r in sweep], yerr=[r['pass1_se'] for r in sweep], marker='o', capsize=4, label='pass@1 ± 1 SE')
ax.plot(x[1:], [r['pass@5'] for r in sweep[1:]], 's-', label='pass@5')
ax.set(xlabel='Temperature', ylabel='Pass rate', ylim=(0, 1))
ax.legend()
fig.tight_layout()
fig.savefig(out / 'temperature.png', dpi=180)
plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 3.5))
for label in ['baseline', 'ngram', 'baseline_repeat']:
    data = json.loads((root / label / 'p4_p5.json').read_text())['results']
    ax.plot([r['concurrency'] for r in data], [r['aggregate_otps'] for r in data], 'o-', label=label)
ax.set(xlabel='Concurrent requests', ylabel='Aggregate output tokens/s', xticks=[1, 2, 4, 8, 16])
ax.legend()
fig.tight_layout()
fig.savefig(out / 'throughput.png', dpi=180)
plt.close(fig)
