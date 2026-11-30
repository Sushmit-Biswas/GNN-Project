"""Build the offline HTML deck and its Matplotlib figures from the project runs.

Run with Python after placing the upstream Amazon Computers NPZ and WikiCS
data.json in data/ as amazon_electronics_computers.npz and wikics_data.json.
Roman-empire uses the existing raw PyG dataset cache under data/.
"""

import base64
import csv
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
TABLES = RESULTS / 'tables'
CHARTS = HERE / 'html_charts'
INK = '#142b3b'
MUTED = '#405663'
PAPER = '#fbfaf6'
GRID = '#d9e1e0'
GREEN = '#087461'
PURPLE = '#9b3572'
MODELS = ['Polynormer', 'GraphSAGE', 'GATv2', 'GATv2 residual', 'MLP', 'Random']
TUNED = ['GATv2', 'GraphSAGE', 'Polynormer', 'MLP']
COLORS = dict(zip(MODELS, [PURPLE, GREEN, '#2a5d98', '#526c99', '#a05328', '#65717c']))
DATASETS = {
    'amazon-computers': {
        'name': 'Amazon Computers', 'description': 'Products linked by co-purchases. The task is to predict the product category from review features and graph context.',
        'features': '767 review word indicators', 'split': '8,251 train · 2,750 val · 2,751 test',
        'protocol': 'Stratified 60/20/20 split',
        'imbalance': 'Stratification keeps the class proportions similar across splits. Training uses unweighted loss, and Macro-F1 gives every class equal weight in evaluation.',
        'illustration': 'gen_amazon_graph_1790170521984.png', 'winner': 'Polynormer',
        'search_note': 'Polynormer peaks at 92.87%, while its median trial reaches 37.49%, about the largest class’s share. Its strong test result depends on finding a setting that trains well.',
        'result': 'All GNNs beat the feature-only MLP, consistent with the high share of same-category co-purchases. Polynormer leads GraphSAGE by 0.85 percentage points in accuracy.',
    },
    'wikics': {
        'name': 'WikiCS', 'description': 'Computer-science articles linked by hyperlinks. The task is to classify the article’s field from its text embedding and links.',
        'features': '300 text embedding features', 'split': '580 train · 1,769 val · 5,847 test',
        'protocol': 'Official split 0 · 3,505 outside these masks',
        'imbalance': 'We keep the official split and use unweighted loss. The rarest topic has just 14 training examples, so we report Macro-F1 to give it equal weight in evaluation.',
        'illustration': 'gen_wikics_graph_1790170492963.png', 'winner': 'GraphSAGE',
        'search_note': 'GraphSAGE has the best validation score and a narrow spread. Polynormer reaches a similar peak, while several settings fall near the largest class’s share of 22.84%.',
        'result': 'GraphSAGE leads Polynormer by 0.19 points in accuracy and 0.99 points in Macro-F1. Averaging hyperlink neighbors works well here, and the accuracy margin is smaller than the variation across runs.',
    },
    'roman-empire': {
        'name': 'Roman-empire', 'description': 'Word occurrences linked by adjacency or syntactic dependencies. The task is to predict each word’s syntactic role.',
        'features': '300 fastText features', 'split': '11,331 train · 5,665 val · 5,666 test',
        'protocol': 'Official split 0',
        'imbalance': 'The benchmark uses unweighted loss and reports Macro-F1. In the separate label-scarcity study, we retain at least one training example per class.',
        'illustration': 'gen_roman_graph_1790170551194.png', 'winner': 'Polynormer',
        'search_note': 'Polynormer peaks at 87.63% validation accuracy. GraphSAGE peaks at 78.69% and has a tighter spread, so its score depends less on the chosen setting in this search.',
        'result': 'Polynormer leads GraphSAGE by 10.18 points in accuracy and 14.05 points in Macro-F1. Graph-wide context may help where immediate neighbors usually have different roles.',
    },
}


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return f'{float(value):.2%}'


def number(value):
    return f'{int(value):,}'


def load_graph(key):
    if key == 'amazon-computers':
        with np.load(DATA / 'amazon_electronics_computers.npz') as raw:
            labels = raw['labels']
            sources = np.repeat(np.arange(len(labels)), np.diff(raw['adj_indptr']))
            targets = raw['adj_indices']
            edges = np.column_stack((sources, targets))
            edges = edges[sources != targets]
    elif key == 'wikics':
        raw = json.loads((DATA / 'wikics_data.json').read_text(encoding='utf-8'))
        labels = np.asarray(raw['labels'])
        edges = np.asarray([(i, j) for i, links in enumerate(raw['links']) for j in links])
    else:
        with np.load(DATA / 'HeterophilousGraph/roman_empire/raw/roman_empire.npz') as raw:
            labels, edges = raw['node_labels'], raw['edges']
    # Match the loaders' undirected COO representation and deduplicate ordered pairs.
    edges = np.unique(np.vstack((edges, edges[:, ::-1])), axis=0)
    return labels, edges


def chart_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10.5, 'figure.facecolor': PAPER,
        'axes.facecolor': PAPER, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED,
        'xtick.color': MUTED, 'ytick.color': INK, 'text.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
    })


def save_chart(fig, filename):
    path = CHARTS / filename
    fig.savefig(path, dpi=190, facecolor=PAPER)
    plt.close(fig)
    return path


def class_plot(key, counts):
    fig, ax = plt.subplots(figsize=(6.8, 3.4), layout='constrained')
    values = counts / counts.sum()
    colors = ['#719890'] * len(counts)
    colors[int(np.argmax(counts))] = GREEN
    colors[int(np.argmin(counts))] = '#bd672a'
    bars = ax.bar(np.arange(len(counts)), values, color=colors, width=.72)
    extremes = {int(np.argmax(counts)), int(np.argmin(counts))}
    ax.bar_label(bars, labels=[f'{v:.1%}' if i in extremes else '' for i, v in enumerate(values)],
                 padding=4, fontsize=10, color=INK)
    ax.set_ylim(0, max(values) * 1.21)
    ax.set_xticks(range(len(counts)))
    ax.set_xlabel('Class ID')
    ax.set_ylabel('Share of all nodes')
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis='y', color=GRID)
    return save_chart(fig, f'{key}-classes.png')


def neighborhood_plot(key, labels, edges, homophily):
    src, dst = edges[edges[:, 0] != edges[:, 1]].T
    degree = np.bincount(src, minlength=len(labels))
    same = np.bincount(src, weights=labels[src] == labels[dst], minlength=len(labels))
    candidates = np.flatnonzero((degree >= 7) & (degree <= 12))
    central = candidates[np.argmin(abs(same[candidates] / degree[candidates] - homophily))]
    neighbors = dst[src == central]
    fig, ax = plt.subplots(figsize=(5, 3.4), layout='constrained')
    angles = np.linspace(np.pi / 2, 5 * np.pi / 2, len(neighbors), endpoint=False)
    positions = dict(zip(neighbors, zip(np.cos(angles), np.sin(angles))))
    local_edges = edges[np.isin(edges[:, 0], neighbors) & np.isin(edges[:, 1], neighbors)]
    for a, b in local_edges[local_edges[:, 0] < local_edges[:, 1]]:
        ax.plot(*zip(positions[a], positions[b]), color='#ced9da', lw=.9, zorder=1)
    for node, (x, y) in positions.items():
        is_same = labels[node] == labels[central]
        ax.plot([0, x], [0, y], color='#a6b5ba', lw=1.05, zorder=2)
        ax.scatter(x, y, c=GREEN if is_same else '#d39459', marker='o' if is_same else 's',
                   s=105, edgecolors=PAPER, linewidths=1.1, zorder=3)
    ax.scatter(0, 0, c=INK, s=290, edgecolors=PAPER, linewidths=1.5, zorder=4)
    ax.set(xlim=(-1.24, 1.24), ylim=(-1.17, 1.17), aspect='equal')
    ax.axis('off')
    return save_chart(fig, f'{key}-neighborhood.png'), int(central), int(same[central]), len(neighbors)


def tune_plot(key, grouped):
    fig, ax = plt.subplots(figsize=(6.7, 3.45), layout='constrained')
    for index, model in enumerate(TUNED):
        scores = np.array([float(row['val_accuracy']) for row in grouped[model]])
        jitter = np.random.default_rng(index).uniform(-.16, .16, len(scores))
        ax.scatter(scores, index + jitter, s=25, alpha=.45, color=COLORS[model], linewidths=0)
        ax.scatter(max(scores), index, s=85, marker='D', color=COLORS[model], edgecolors=PAPER, linewidths=1)
    ax.set_yticks(range(len(TUNED)), TUNED)
    ax.set_ylim(3.55, -.55)
    ax.set_xlim(.15, 1)
    ax.set_xticks([.2, .4, .6, .8, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('Validation accuracy')
    ax.grid(axis='x', color=GRID)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    return save_chart(fig, f'{key}-validation-grid.png')


def result_plot(key, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True, layout='constrained')
    for ax, metric, title in zip(axes, ['accuracy', 'macro_f1'], ['Test accuracy', 'Test Macro-F1']):
        order = sorted(MODELS, key=lambda model: float(summary[model][metric]), reverse=True)
        for index, model in enumerate(order):
            row = summary[model]
            value, spread = float(row[metric]), float(row[f'{metric}_std'])
            y = MODELS.index(model)
            ax.hlines(y, 0, value, color=COLORS[model], alpha=.25, linewidth=3)
            ax.errorbar(value, y, xerr=spread, fmt='D' if index == 0 else 'o', color=COLORS[model],
                        capsize=4, markersize=8, linewidth=1.8)
            ax.text(value + spread + .022, y, percent(value), va='center',
                    fontweight='bold' if index == 0 else 'normal', fontsize=11)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=15, pad=12)
        ax.set_yticks(range(len(MODELS)), MODELS)
        ax.set_ylim(len(MODELS) - .45, -.55)
        ax.set_xlim(0, 1.13)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis='x', color=GRID)
        ax.tick_params(axis='y', length=0)
    return save_chart(fig, f'{key}-test-scores.png')


def embedding_plots(analysis):
    records = read_csv(analysis / 'tsne_points.csv')
    scores = {row['model']: row for row in read_csv(analysis / 'tsne_checkpoint_metrics.csv')}
    models = [('GATv2 (residual)', 'GATv2 residual'), ('GraphSAGE', 'GraphSAGE'), ('Polynormer', 'Polynormer')]
    palette = list(plt.get_cmap('tab20').colors)[:18]
    paths = []
    for errors in (False, True):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout='constrained')
        for ax, (logged, model) in zip(axes, models):
            points = [row for row in records if row['model'] == logged]
            x = np.array([float(row['tsne_x']) for row in points])
            y = np.array([float(row['tsne_y']) for row in points])
            classes = np.array([int(row['class_id']) for row in points])
            wrong = np.array([row['predicted_class_id'] != row['class_id'] for row in points])
            assert len(points) == 4000
            if errors:
                ax.scatter(x[~wrong], y[~wrong], c='#91a8bf', s=7, alpha=.55, linewidths=0)
                ax.scatter(x[wrong], y[wrong], c='#a62248', s=10, alpha=.74, marker='x', linewidths=.65)
                detail = f'{wrong.sum():,} errors / {len(points):,} nodes'
            else:
                ax.scatter(x, y, c=np.array(palette)[classes], s=8, alpha=.75, linewidths=0)
                detail = f'{percent(scores[logged]["accuracy"])} accuracy · {percent(scores[logged]["macro_f1"])} Macro-F1'
            ax.set_title(model, color=COLORS[model], fontsize=15, fontweight='bold')
            ax.set_xlabel(detail, fontsize=10)
            ax.set(xticks=[], yticks=[], aspect='equal')
            for side in ax.spines.values():
                side.set_visible(True)
        if not errors:
            handles = [Line2D([], [], marker='o', color=color, linestyle='', markersize=5, label=str(i))
                       for i, color in enumerate(palette)]
            fig.legend(handles=handles, loc='outside lower center', ncols=len(palette), frameon=False,
                       title='True syntactic-role class ID', fontsize=8, columnspacing=.75)
        paths.append(save_chart(fig, 'roman-test-embedding-errors.png' if errors else 'roman-test-embeddings.png'))
    return paths


def efficiency_plots(analysis):
    records = read_csv(analysis / 'efficiency_summary.csv')
    model_names = {'GATv2 (residual)': 'GATv2 residual', 'GraphSAGE': 'GraphSAGE', 'Polynormer': 'Polynormer'}
    fig, ax = plt.subplots(figsize=(11, 4.4), layout='constrained')
    for row in records:
        model = model_names[row['model']]
        params = int(row['parameters']) / 1000
        accuracy = float(row['accuracy_mean'])
        ax.errorbar(params, accuracy, yerr=float(row['accuracy_sd']), color=COLORS[model],
                    fmt='o', markersize=8, capsize=5, linewidth=2)
        ax.annotate(f'{model}\n{percent(accuracy)} · {number(row["parameters"])} params', (params, accuracy),
                    xytext=(10, 10), textcoords='offset points', color=COLORS[model], fontweight='bold')
    ax.set(xlim=(35, 605), ylim=(.72, .93), xlabel='Trainable parameters (thousands)', ylabel='Mean test accuracy')
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(color=GRID)
    parameters = save_chart(fig, 'roman-accuracy-parameters.png')

    fig, ax = plt.subplots(figsize=(11, 4.2), layout='constrained')
    ordered = sorted(records, key=lambda row: float(row['ms_per_epoch_mean']))
    for i, row in enumerate(ordered):
        model = model_names[row['model']]
        ms = float(row['ms_per_epoch_mean'])
        sd = float(row['ms_per_epoch_sd'])
        ax.barh(i, ms, xerr=sd, capsize=4, color=COLORS[model], height=.45)
        ax.text(ms + sd + 2, i, f'{ms:.1f} ms', va='center', fontweight='bold')
    ax.set_yticks(range(len(ordered)), [model_names[row['model']] for row in ordered])
    ax.set(xlim=(0, 145), xlabel='Recorded milliseconds per training epoch')
    ax.tick_params(axis='y', length=0)
    ax.invert_yaxis()
    ax.grid(axis='x', color=GRID)
    timings = save_chart(fig, 'roman-training-time.png')
    return parameters, timings


def comparison_plot(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    datasets = list(summary)
    group_positions = np.arange(len(datasets))
    for ax, metric, title in zip(axes, ['accuracy', 'macro_f1'], ['Test accuracy', 'Test Macro-F1']):
        for index, model in enumerate(MODELS):
            means = [float(summary[name][model][metric]) for name in datasets]
            spreads = [float(summary[name][model][f'{metric}_std']) for name in datasets]
            ax.bar(group_positions + (index - 2.5) * .127, means, yerr=spreads,
                   width=.115, capsize=2, color=COLORS[model], label=model)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=15)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(group_positions, datasets)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis='y', color=GRID)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(MODELS), frameon=False)
    return save_chart(fig, 'all-datasets-test-scores.png')


def asset(path, description, zoom=True):
    payload = base64.b64encode(path.read_bytes()).decode('ascii')
    img = f'<img src="data:image/png;base64,{payload}" alt="{escape(description)}">'
    if zoom:
        return f'<button class="zoom" type="button" aria-label="Enlarge figure. {escape(description)}">{img}</button>'
    return img


def table(headers, rows, style=''):
    head = ''.join(f'<th scope="col">{column}</th>' for column in headers)
    entries = []
    for model, *metrics in rows:
        cells = ''.join(f'<td>{metric}</td>' for metric in metrics)
        entries.append(f'<tr><th scope="row">{model}</th>{cells}</tr>')
    return f'<table class="{style}"><thead><tr>{head}</tr></thead><tbody>{"".join(entries)}</tbody></table>'


class Deck:
    def __init__(self):
        self.slides = []

    def slide(self, section, title, subtitle, content, footer='', style=''):
        index = len(self.slides) + 1
        footer_html = f'<footer>{footer}</footer>' if footer else ''
        self.slides.append((section, title, f'''
          <section class="slide {style}" id="slide-{index}" aria-labelledby="heading-{index}">
            <header><div class="section-label">{section}</div><h1 id="heading-{index}">{title}</h1>
            <p class="subtitle">{subtitle}</p></header>
            <div class="body">{content}</div>{footer_html}
          </section>'''))

    def figure(self, section, title, subtitle, path, alt, takeaway):
        content = f'<figure class="research">{asset(path, alt)}<figcaption>{takeaway}</figcaption></figure>'
        self.slide(section, title, subtitle, content, style='figure-slide')

    def write(self):
        nav = []
        previous = None
        for index, (section, title, _) in enumerate(self.slides, 1):
            if section != previous:
                nav.append(f'<li class="nav-section">{section}</li>')
                previous = section
            nav.append(f'<li><a href="#slide-{index}"><span>{index:02d}</span>{title}</a></li>')
        html = (DOCUMENT.replace('<!-- NAV -->', ''.join(nav))
                .replace('<!-- SLIDES -->', ''.join(markup for _, _, markup in self.slides)))
        path = HERE / 'GNN_Three_Dataset_Benchmark.html'
        path.write_text(html, encoding='utf-8')
        return path


def benchmark_data():
    summary = {info['name']: {} for info in DATASETS.values()}
    for row in read_csv(TABLES / 'benchmark_summary.csv'):
        summary[row['dataset']][row['model']] = row
    ablation = read_csv(RESULTS / 'gatv2_residual_ablation/summary.csv')
    for row in ablation:
        summary[row['dataset']]['GATv2 residual'] = {
            f'{metric}{suffix}': row[f'{metric}_with_residual{suffix}']
            for metric in ['accuracy', 'macro_f1'] for suffix in ['', '_std']
        }
    trials = {name: {model: [] for model in TUNED} for name in summary}
    for row in read_csv(TABLES / 'tuning_results.csv'):
        trials[row['dataset']][row['model']].append(row)
    params = json.loads((RESULTS / 'best_params.json').read_text(encoding='utf-8'))
    return summary, trials, params, ablation


def add_intro(deck):
    cover = asset(HERE / 'classification_white.png', 'Illustration of node classification with known and unknown labels', zoom=False)
    deck.slide('IIIT Bangalore · Graph Neural Networks', 'Across the<br>homophily spectrum',
               'A node classification benchmark on product, article and word graphs.', f'''
        <div class="cover-visual">{cover}</div>
        <div class="cover-datasets">
          <p>Edge homophily · Share of edges connecting nodes in the same class</p>
          <div><span>77.72%</span>Amazon Computers</div>
          <div><span>65.47%</span>WikiCS</div>
          <div><span>4.69%</span>Roman-empire</div>
        </div>''',
        'Sushmit Biswas · Anurag Rao · Yashwant Reddy · Bhavesh Mallepeddi', 'cover')

    models = 'Model architectures'
    deck.slide(models, 'GATv2 and GraphSAGE',
        'Both are two-layer GNNs that pass messages along graph edges.', '''
        <div class="paired">
          <article><h2>GATv2 learns neighbor weights</h2>
            <p>Attention scores depend on the receiving node and its neighbor. The scores are softmax-normalized over the neighborhood, including the node’s self-loop.</p>
            <p>Eight heads in the hidden layer feed LayerNorm, ELU and feature dropout. The output layer uses one head. The tuned dropout also applies to attention weights in both layers.</p>
          </article>
          <article><h2>GraphSAGE averages neighbors</h2>
            <p>Each layer takes the mean over all adjacent nodes and adds a separately learned projection of the receiving node’s own features.</p>
            <p>The hidden layer uses LayerNorm, ReLU and feature dropout. On these graphs, GraphSAGE uses every neighbor in the shared full-graph training loop.</p>
          </article>
        </div>
        <p class="takeaway">The residual GATv2 follow-up adds a learned skip projection in both layers. A direct self-feature path may help when neighbors carry different labels.</p>''')
    deck.slide(models, 'Polynormer connects local and global attention',
        'Our compact graph transformer learns neighborhood structure first, then mixes information across the graph.', '''
        <div class="architecture-flow" aria-label="Polynormer encoder stages">
          <div><h2>Input projection</h2><p>Map the node features to the tuned hidden width.</p></div>
          <span aria-hidden="true">→</span>
          <div><h2>3 local layers</h2><p>Use graph edges to mix nearby features with the node’s own features.</p></div>
          <span aria-hidden="true">→</span>
          <div><h2>1 global layer</h2><p>Let each node draw on representations from across the graph.</p></div>
          <span aria-hidden="true">→</span>
          <div><h2>Classifier</h2><p>Map each final node representation to class log-probabilities.</p></div>
        </div>
        <p class="architecture-note">The local and global layers use two heads each. Both stages train jointly from the start. Input dropout is fixed at 0.15, while hidden and block dropout use the tuned rate.</p>
        <p class="takeaway">The local stage preserves graph structure for the transformer. The global stage then gives each node a route to context beyond its immediate neighbors.</p>''')
    deck.slide(models, 'Polynormer local attention and gating',
        'Each layer uses two-head graph attention on the original edges with self-loops added where missing.', '''
        <div class="model-steps">
          <article><h2>Mix neighbors and self</h2><p>Add a learned self projection to the attention output. Apply ReLU and dropout to this mixed representation.</p></article>
          <article><h2>Gate the mixed features</h2><p>The current node generates a channel-wise gate. Multiply the gate by the mixed features and apply LayerNorm.</p></article>
          <article><h2>Keep both paths</h2><p>A learned per-channel β, initialized to 0.5, blends the gated and ungated features. Sum the three local outputs and normalize before global attention.</p></article>
        </div>
        <p class="takeaway">Multiplication lets the receiving node modulate each mixed feature. The ungated path lets the model retain features the gate would otherwise downweight.</p>''')
    deck.slide(models, 'Polynormer graph-wide attention',
        'Global attention uses a shared sigmoid projection for queries and keys, plus a separate value projection.', '''
        <div class="paired">
          <article><h2>Pool across all nodes</h2>
            <p>Each head builds a single graph-wide key–value summary. Each node reads from that summary with its own query and divides by its total attention weight.</p>
            <div class="formula" aria-label="Global attention equals query times key transpose times value, divided by query times the sum of keys">Q(KᵀV) / Q(Kᵀ1)</div>
          </article>
          <article><h2>Condition the result on the node</h2>
            <p>LayerNorm stabilizes the pooled features. A learned gate from the node’s local representation, with a learned β offset, scales the pooled output before projection, ReLU and dropout.</p>
          </article>
        </div>
        <p class="takeaway">Computing KᵀV first avoids a node-by-node attention matrix. At fixed hidden width, this stage scales linearly with the number of nodes.</p>''')

    deck.slide('Benchmark design', 'Full-graph training and normalization',
        'The benchmark uses transductive node classification on one undirected graph at a time.', '''
        <div class="model-steps">
          <article><h2>One graph per forward pass</h2><p>All nodes and edges are available to the GNNs, including the features and links of validation and test nodes. Each epoch makes one full-batch optimizer update. There are no mini-batches or fanout samples.</p></article>
          <article><h2>Training labels set the loss</h2><p>Mean negative log-likelihood weights each labeled training node equally. The benchmark uses no class weights or oversampling. Validation labels select checkpoints, and test labels score the trained models.</p></article>
          <article><h2>Normalization inside the models</h2><p>The loaders use the supplied feature representations without a shared rescaling step. LayerNorm works across each node’s hidden channels. Attention and neighbor averaging normalize how messages are combined.</p></article>
        </div>
        <p class="takeaway">The two baselines isolate different signals. A two-layer MLP uses the same node features and ignores edges. Random samples uniformly from the class labels.</p>''')

    deck.slide('Benchmark design', 'Validation search and held-out testing',
               'The same 36-setting grid was evaluated for each trainable model on each dataset.', '''
        <div class="method-grid">
          <div><h2>Learning rate</h2><p>0.001 · 0.005 · 0.01</p></div>
          <div><h2>Weight decay</h2><p>0 · 0.0005</p></div>
          <div><h2>Dropout</h2><p>0.3 · 0.5 · 0.7</p></div>
          <div><h2>Hidden width</h2><p>64 · 128</p></div>
        </div>
        <div class="method-steps">
          <article><h2>Grid search</h2><p>Train each candidate with Adam for up to 150 epochs. Stop after 20 epochs without a validation accuracy gain. Select the best validation setting.</p></article>
          <article><h2>Final training</h2><p>Train the selected configuration five times for up to 500 epochs each, with patience 50. Restore the best validation checkpoint from each run.</p></article>
          <article><h2>Held-out testing</h2><p>Evaluate those checkpoints on the fixed test mask and report the mean and standard deviation across runs.</p></article>
        </div>
        <p class="takeaway">A separate validation mask keeps test labels out of both hyperparameter selection and early stopping.</p>''')

    deck.slide('Benchmark design', 'Why we use accuracy and Macro-F1',
        'Accuracy measures performance across nodes. Macro-F1 gives each class equal weight.', '''
        <div class="paired metric-pair">
          <article><h2>Accuracy</h2><div class="formula">Correct predictions ÷ test nodes</div>
            <p>An easy measure of how often predictions are right. Frequent classes contribute more because they contain more nodes. We use validation accuracy to tune settings and select checkpoints.</p></article>
          <article><h2>Macro-F1</h2><div class="formula">Average of per-class F1 scores</div>
            <p>Each class’s F1 combines precision and recall. Averaging these scores equally makes missed rare classes visible in the benchmark.</p></article>
        </div>
        <p class="takeaway">On Amazon Computers, always predicting the largest test class would score 37.51% accuracy and about 5.46% Macro-F1. Reporting both metrics exposes that difference.</p>''')


def add_dataset(deck, key, summary, trials, params):
    info = DATASETS[key]
    name = info['name']
    labels, edges = load_graph(key)
    counts = np.bincount(labels)
    homophily = (labels[edges[:, 0]] == labels[edges[:, 1]]).mean()
    classes = class_plot(key, counts)
    neighborhood, center, same, degree = neighborhood_plot(key, labels, edges, homophily)
    facts = [(number(len(labels)), 'Nodes'), (number(len(edges)), 'Edge entries'),
             (percent(homophily), 'Edge homophily'), (len(counts), 'Classes')]
    stat_items = ''.join(f'<div><strong>{value}</strong><span>{label}</span></div>' for value, label in facts)
    ratio = counts.max() / counts.min()
    illustration = asset(HERE / info['illustration'], f'Concept diagram for {name}', zoom=False)
    deck.slide(name, f'{name} graph and labels', info['description'], f'''
        <div class="stats">{stat_items}</div>
        <div class="dataset-figures">
          <figure><h2>One neighborhood</h2>
            {asset(neighborhood, f'Node {center} has {same} of {degree} neighbors with the same class')}
            <figcaption><span class="legend-dot">●</span> Same class &nbsp; <span class="legend-square">■</span> Different class
            <br>Node {center:,} has {same} of {degree} neighbors in its class.</figcaption>
          </figure>
          <figure><h2>Class distribution</h2>
            {asset(classes, f'Distribution of {len(counts)} classes. Largest class {counts.argmax()}, smallest class {counts.argmin()}')}
            <figcaption>Largest to smallest class <strong>{ratio:.1f}×</strong> ({number(counts.max())} vs {number(counts.min())} nodes)</figcaption>
          </figure>
        </div>
        <div class="dataset-detail"><span>{info['features']} · {info['split']}<br>{info['protocol']}</span>
          <button class="zoom illustration-link" type="button">{illustration}<span>Concept diagram</span></button></div>
        <p class="takeaway"><strong>Class imbalance.</strong> {info['imbalance']}</p>''', style='dataset-slide')

    selected_rows = []
    for model in TUNED:
        model_key = model.lower()
        chosen = params[model_key]
        fields = ['lr', 'weight_decay', 'dropout', 'hidden_channels']
        model_trials = trials[model]
        matches = [trial for trial in model_trials if all(float(trial[field]) == chosen[field] for field in fields)]
        assert len(model_trials) == 36 and len(matches) == 1
        score = float(matches[0]['val_accuracy'])
        assert score == max(float(trial['val_accuracy']) for trial in model_trials)
        selected_rows.append((model, *(chosen[field] for field in fields), percent(score)))
    selected_table = table(['Model', 'LR', 'Weight decay', 'Dropout', 'Width', 'Val. acc.'], selected_rows, 'tuning-table')
    distribution = tune_plot(key, trials)
    deck.slide(name, f'{name} model tuning', 'The table shows the best validation score and the setting that produced it.', f'''
        <div class="tuning-layout">
          <div><h2>Selected settings</h2>{selected_table}
            <p class="small-caption">Residual GATv2 reuses the settings shown for GATv2. Random draws uniform class labels.</p></div>
          <figure><h2>All 36 trials per model</h2>
            {asset(distribution, f'Validation accuracy for all four model grids on {name}. A diamond marks each best score.')}
            <figcaption>Dot = candidate setting. Diamond = selected score. Vertical jitter shows overlapping trials.</figcaption>
          </figure>
        </div>
        <p class="takeaway">{info['search_note']}</p>''', style='tuning-slide')

    scores = result_plot(key, summary)
    deck.figure(name, f'{name} test performance',
                'Five-run test averages ± one standard deviation. Diamonds mark the highest mean in each metric.',
                scores, f'Accuracy and Macro-F1 for six predictors on {name}. {info["winner"]} leads both metrics.',
                info['result'])


def add_diagnostics(deck, ablation):
    plots = RESULTS / 'plots'
    analysis = HERE / 'roman_empire_analysis'
    training_curves = CHARTS / 'polynormer-training-curves.png'
    with Image.open(plots / 'training_curves.png') as original:
        # Remove the archived chart's top title while preserving its panel titles and data.
        original.crop((0, 49, original.width, original.height)).save(training_curves)
    embeddings, embedding_errors = embedding_plots(analysis)
    parameters, timings = efficiency_plots(analysis)
    deck.figure('Training and diagnostics', 'Polynormer train and validation curves',
        'The curves track accuracy on the training and validation masks as optimization proceeds.',
        training_curves, 'Train and validation accuracy over epochs on Amazon Computers, WikiCS and Roman-empire.',
        'Validation accuracy levels off as training continues. Early stopping keeps the checkpoint with the highest validation accuracy, even if training accuracy keeps rising.')
    rows = [(row['dataset'], percent(row['accuracy_without_residual']), percent(row['accuracy_with_residual']),
             f'{100 * float(row["accuracy_delta"]):+.2f} pp',
             f'{100 * float(row["macro_f1_delta"]):+.2f} pp') for row in ablation]
    rows.sort(key=lambda row: list(d['name'] for d in DATASETS.values()).index(row[0]))
    deck.slide('Training and diagnostics', 'What changes with residual GATv2?',
        'Both variants use the same fixed splits and the same selected training settings.',
        table(['Dataset', 'Original acc.', 'Residual acc.', 'Accuracy change', 'Macro-F1 change'], rows, 'ablation-table')
        + '<p class="takeaway">The skip projection helps most on Roman-empire, where neighbors usually have different labels. Giving each node’s own features a direct path may explain the 14.71-point accuracy gain.</p>')

    label = 'Roman-empire diagnostics'
    deck.figure(label, 'Embedding patterns across four models',
        'Each color represents a true class. The same 4,000 graph nodes appear in each independent t-SNE projection.',
        plots / 'roman_embedding_tsne.png', 't-SNE plots of GATv2, GraphSAGE, Polynormer and MLP embeddings.',
        'Polynormer’s same-color groups are more distinct in this view. That is consistent with embeddings that separate syntactic roles more effectively.')
    deck.figure(label, 'Errors in the baseline embedding sample',
        'Red crosses mark test errors. Colored dots mark correct test predictions, and gray dots lie outside the test mask.',
        plots / 'roman_tsne_misclassified.png', 't-SNE panels showing test errors for four benchmark models.',
        'Polynormer has fewer red crosses on the same test nodes. The remaining errors show that some roles still overlap in the projected representation.')
    deck.figure(label, 'Confusion matrices by true class',
        'Each row is normalized by its true-class count. The diagonal shows recall for that class.',
        plots / 'roman_confusion_matrices.png', 'Four row-normalized 18-class confusion matrices.',
        'Polynormer has a stronger diagonal across many classes. Row normalization makes errors on rare roles visible alongside errors on common roles.')
    deck.figure(label, 'F1 across the 18 classes',
        'Per-class F1 combines precision and recall for each syntactic role.',
        plots / 'roman_per_class_f1.png', 'Grouped per-class F1 bars for GATv2, GraphSAGE, Polynormer and MLP.',
        'Polynormer improves F1 across many roles. Those gains help explain why its advantage over GraphSAGE is larger in Macro-F1 than in accuracy.')
    deck.figure(label, 'Embeddings on a shared test-only sample',
        'A follow-up compares residual GATv2, GraphSAGE and Polynormer on the same 4,000 test nodes.',
        embeddings, 'Three independently projected t-SNE panels colored by true grammatical role.',
        'Polynormer shows less mixing between colors. The scores use the full test mask for the checkpoints shown, while the dots are the shared sample.')
    deck.figure(label, 'Error counts on the shared test sample',
        'The red crosses show test nodes assigned to the wrong grammatical role.',
        embedding_errors, 'Three t-SNE panels comparing the location and number of test errors.',
        'Polynormer makes 477 errors, versus 900 for GraphSAGE and 952 for residual GATv2. Comparing the same words makes these counts directly comparable.')
    deck.figure(label, 'Accuracy under perturbation and label scarcity',
        'Edge dropout and Gaussian noise perturb the inputs. The label-scarcity study retrains with fewer labels.',
        plots / 'roman_robustness.png', 'Test accuracy under increasing edge dropout, feature noise and label scarcity.',
        'Polynormer scores 69.48% with half the edges dropped and 62.58% with 5% of labels. At noise σ = 1, every model falls below 14%, showing how much the predictions rely on usable node features.')
    deck.figure(label, 'Accuracy versus parameter count',
        'Mean test accuracy ± one standard deviation for three trained graph models.',
        parameters, 'Accuracy and trainable parameters for residual GATv2, GraphSAGE and Polynormer.',
        'GraphSAGE has the smallest parameter count. Polynormer raises accuracy to 88.47% with 3.15× as many parameters, and still uses fewer parameters than residual GATv2.')
    deck.figure(label, 'Recorded time per training epoch',
        'Elapsed training time divided by epoch count, including validation. Bars show ± one standard deviation.',
        timings, 'GraphSAGE averages 5.4 ms per epoch, Polynormer 80.0 and residual GATv2 118.7.',
        'GraphSAGE’s simple mean aggregation has the lowest recorded time. These historical timings include a separate residual GATv2 run, so the exact speed ratios depend on the run conditions.')


def add_final(deck, summary):
    section = 'Cross-dataset results'
    deck.figure(section, 'Accuracy and Macro-F1 across all three graphs',
        'Test means and standard deviations for the models and both GATv2 variants.',
        comparison_plot(summary), 'Grouped test accuracy and Macro-F1 bars for all three datasets.',
        'The graph models cluster closely on Amazon Computers and WikiCS. On Roman-empire, Polynormer pulls ahead and original GATv2 trails even the feature-only MLP in accuracy.')
    dataset_names = [d['name'] for d in DATASETS.values()]
    scored_metrics = ['accuracy', 'macro_f1']
    best = {(name, metric): max(MODELS, key=lambda model: float(summary[name][model][metric]))
            for name in dataset_names for metric in scored_metrics}
    rows = []
    for model in MODELS:
        values = []
        for name in dataset_names:
            for metric in scored_metrics:
                result = summary[name][model]
                mean = percent(result[metric])
                sd = f'{100 * float(result[f"{metric}_std"]):.2f}'
                if best[name, metric] == model:
                    values.append(f'<span class="best"><strong>{mean}</strong><small>± {sd}</small></span>')
                else:
                    values.append(f'{mean}<small>± {sd}</small>')
        rows.append((model, *values))
    comparison = table(['Model', *(['Accuracy', 'Macro-F1'] * len(dataset_names))], rows, 'final-table')
    datasets_head = ''.join(f'<th colspan="2" scope="colgroup">{name}</th>' for name in dataset_names)
    comparison = comparison.replace('<thead>', f'<thead><tr><td></td>{datasets_head}</tr>')
    deck.slide(section, 'Combined benchmark results',
        'Bold marks the highest mean test scores. Values after ± are standard deviations in percentage points.',
        comparison + '<p class="takeaway">The same model wins both metrics within each dataset. The largest margin appears on Roman-empire.</p>',
        style='summary-slide')
    deck.slide(section, 'Why the winners differ by graph',
        'Polynormer leads on two graphs. GraphSAGE takes WikiCS by a narrow margin.', '''
        <div class="conclusion">
          <article><h2>Amazon Computers</h2><strong>92.53%<small>Polynormer</small></strong>
            <p>All GNNs beat the MLP. The high same-label edge rate makes co-purchase neighborhoods a plausible source of category signal. Polynormer’s margin over GraphSAGE is 0.85 pp.</p></article>
          <article><h2>WikiCS</h2><strong>80.17%<small>GraphSAGE</small></strong>
            <p>Mean aggregation with a separate self projection is competitive on the hyperlink graph. GraphSAGE leads by 0.19 pp in accuracy, smaller than the variation across runs.</p></article>
          <article><h2>Roman-empire</h2><strong>88.47%<small>Polynormer</small></strong>
            <p>Local and graph-wide attention can use context beyond immediate, mostly cross-class neighbors. The residual GATv2 gain also points to the value of retaining the node’s own representation.</p></article>
        </div>
        <p class="takeaway">The graphs also differ in features, labels and splits. These runs compare complete architectures, so the effect of graph-wide attention alone remains a hypothesis.</p>''', style='conclusion-slide')


def main():
    CHARTS.mkdir(exist_ok=True)
    chart_style()
    summary, trials, params, ablation = benchmark_data()
    deck = Deck()
    add_intro(deck)
    for key, info in DATASETS.items():
        name = info['name']
        add_dataset(deck, key, summary[name], trials[name], params[key])
    add_diagnostics(deck, ablation)
    add_final(deck, summary)
    path = deck.write()
    print(f'{len(deck.slides)} slides written to {path}')


DOCUMENT = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Across the Homophily Spectrum | GNN Benchmark</title>
<style>
:root{--paper:#fbfaf6;--ink:#142b3b;--mute:#405663;--rule:#d9e1e0;--green:#087461;--light:#e3efe9;--purple:#a53d77;--shell:#0e1c27;--scale:1}
*{box-sizing:border-box}
body{margin:0;background:var(--shell);color:var(--ink);font-family:"Segoe UI",Arial,sans-serif}
button, a{-webkit-tap-highlight-color:transparent}
button{font:inherit;cursor:pointer}
button:focus-visible,a:focus-visible{outline:3px solid #4baea0;outline-offset:4px}
a{color:var(--green);text-underline-offset:.15em}
main{padding:18px 18px 0}
.with-js main{position:relative;height:calc(100dvh - 64px);margin:0;padding:0;overflow:hidden}
.slide{position:relative;display:flex;flex-direction:column;width:1440px;height:810px;padding:46px 68px 34px;background:var(--paper);margin:0 auto 18px;overflow:hidden;border-top:7px solid var(--green)}
.with-js .slide{position:absolute;top:50%;left:50%;display:none;margin:0;transform:translate(-50%,-50%) scale(var(--scale));transform-origin:center}
.with-js .slide.active{display:flex}
header{flex:none}
.section-label{color:var(--green);font-size:18px;font-weight:750;letter-spacing:.075em;text-transform:uppercase;margin:0 0 10px}
h1{font:700 59px/1.04 Georgia,serif;letter-spacing:-.042em;margin:0 0 12px;text-wrap:balance}
.subtitle{font-size:25px;line-height:1.28;color:var(--mute);margin:0;max-width:1250px}
.body{display:flex;flex:1;min-height:0;flex-direction:column;margin-top:26px}
h2{font-size:24px;line-height:1.18;margin:0 0 12px;letter-spacing:-.025em}
p{line-height:1.37}
footer{flex:none;padding-top:12px;border-top:1px solid var(--rule);color:var(--mute);font-size:16px;line-height:1.3;margin-top:15px}
footer code{font:inherit;font-weight:600}
figure{margin:0;min-width:0}
figcaption,.small-caption{font-size:17px;line-height:1.29;color:var(--mute)}
.zoom{appearance:none;border:0;padding:0;background:transparent;display:block;color:inherit;text-align:inherit;cursor:zoom-in}
.zoom img{display:block;max-width:100%}
.takeaway,.research figcaption{font-size:24px;font-weight:600;line-height:1.29;color:var(--ink);border-left:4px solid var(--green);padding:8px 0 8px 19px;margin:14px 0 0}
.cover{color:#f5f7f3;border-color:#6dc2ab;background:#142b3b;padding-top:70px}
.cover .section-label{color:#9cdbcb;font-size:18px;margin-bottom:27px}
.cover h1{font-size:83px;color:#fff;line-height:1.01;max-width:700px;margin-bottom:23px}
.cover .subtitle{max-width:560px;color:#d6e5e7;font-size:27px}
.cover-visual{position:absolute;right:68px;top:135px;width:582px;background:#fff;border:8px solid #fff;border-radius:3px}
.cover-visual img{display:block;width:100%}
.cover-datasets{margin-top:auto;margin-bottom:22px;display:grid;grid-template-columns:repeat(3,1fr);gap:10px 28px;padding-top:16px;border-top:1px solid #61858b}
.cover-datasets p{grid-column:1/-1;color:#d6e5e7;font-size:18px;margin:0 0 3px}
.cover-datasets div{font-size:24px;color:#e7f4f2}
.cover-datasets span{display:block;font:700 43px/1 Georgia,serif;color:#a7e1d2;margin-bottom:9px}
.cover footer{border-color:#61858b;color:#d6e5e7;font-size:19px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;line-height:1.18}
th,td{padding:14px 13px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:middle}
thead th{background:#eaf0ed;color:var(--ink);font-size:18px;font-weight:750}
tbody th{font-weight:700}
tbody td{color:var(--ink)}
.paired,.model-steps{display:grid;gap:38px;margin-top:20px}
.paired{grid-template-columns:repeat(2,1fr)}
.model-steps{grid-template-columns:repeat(3,1fr)}
.paired article,.model-steps article{border-top:2px solid #85aaa3;padding-top:19px}
.paired h2,.model-steps h2,.architecture-flow h2{font-size:29px}
.paired p,.model-steps p,.architecture-flow p,.architecture-note{font-size:24px;line-height:1.42;color:var(--mute);margin:0 0 18px}
.paired + .takeaway,.model-steps + .takeaway{margin-top:24px}
.architecture-flow{display:grid;grid-template-columns:1fr auto 1fr auto 1fr auto 1fr;gap:15px;margin:24px 0 24px;align-items:stretch}
.architecture-flow div{padding:20px 17px;background:#e8f1ec;border-top:3px solid #85aaa3}
.architecture-flow p{font-size:22px;margin-bottom:0}
.architecture-flow span{align-self:center;font-size:29px;color:var(--green)}
.architecture-note{max-width:1050px;margin-bottom:5px}
.formula{color:var(--green);font-size:30px;font-weight:650;line-height:1.2;margin:15px 0 18px}
.metric-pair .formula{font-size:26px}
.method-grid,.method-steps{display:grid;gap:26px}
.method-grid{grid-template-columns:repeat(4,1fr);margin:18px 0 53px}
.method-grid>div,.method-steps>article{border-top:2px solid #85aaa3;padding-top:19px}
.method-grid p{font-size:26px;color:var(--green);font-weight:650;margin:0}
.method-steps{grid-template-columns:repeat(3,1fr)}
.method-steps p{font-size:23px;color:var(--mute);margin:0}
.stats{display:grid;grid-template-columns:repeat(4,1fr);border-block:1px solid var(--rule);padding:13px 0;flex:none}
.stats>div{padding-left:24px;border-left:1px solid var(--rule)}
.stats>div:first-child{padding-left:0;border:0}
.stats strong{display:block;font:700 39px/1 Georgia,serif;color:var(--green);letter-spacing:-.03em}
.stats span{display:block;color:var(--mute);font-size:18px;margin-top:4px}
.dataset-slide .body{margin-top:19px}
.dataset-figures{display:grid;grid-template-columns:.8fr 1.2fr;gap:36px;margin:20px 0 0;flex:1;min-height:0}
.dataset-figures h2{margin:0}
.dataset-figures figure{display:flex;flex-direction:column;min-height:0}
.dataset-figures figure .zoom{display:flex;justify-content:center;width:100%;flex:1;min-height:0}
.dataset-figures img{height:100%;max-height:285px;object-fit:contain;max-width:100%}
.dataset-figures figcaption{min-height:45px;margin:4px 0 0}
.legend-dot,.legend-square{font-size:18px;color:var(--green)}
.legend-square{color:#a85c20}
.dataset-detail{display:flex;align-items:center;justify-content:space-between;margin-top:6px;color:var(--mute);font-size:17px;gap:12px}
.illustration-link.zoom{display:flex;align-items:center;gap:9px;color:var(--green);font-weight:650}
.illustration-link img{width:43px;height:43px;border:1px solid var(--rule);border-radius:2px}
.dataset-slide .takeaway{font-size:20px;font-weight:500;margin-top:9px;padding-block:5px}
.tuning-layout{display:grid;grid-template-columns:1fr 1fr;gap:42px;align-items:start;margin-top:12px}
.tuning-table{font-size:19px}
.tuning-table th,.tuning-table td{padding:15px 8px}
.tuning-table thead th{font-size:16px;white-space:nowrap}
.tuning-layout figure .zoom{margin:0 auto;width:100%}
.tuning-layout figcaption{margin-top:5px}
.tuning-slide .takeaway{margin-top:21px}
.research{display:flex;flex:1;min-height:0;flex-direction:column;justify-content:center}
.research .zoom{width:100%;flex:1;min-height:0;display:flex;align-items:center;justify-content:center}
.research img{width:100%;height:100%;max-height:478px;object-fit:contain}
.research figcaption{flex:none;margin-top:14px}
.ablation-table{font-size:23px;margin-top:28px}
.ablation-table th,.ablation-table td{padding:21px 16px}
.ablation-table tbody tr:last-child{background:var(--light)}
.ablation-table tbody tr:last-child td:nth-last-child(-n+2){color:#075d4f;font-weight:750}
.final-table{font-size:22px;table-layout:fixed;margin-top:3px}
.final-table thead tr:first-child th{background:var(--ink);color:white;text-align:center;font-size:21px;border-left:1px solid #8ba2a9}
.final-table thead tr:first-child td{background:var(--ink);width:200px}
.final-table th,.final-table td{text-align:center;padding:11px 5px}
.final-table th:first-child{text-align:left;padding-left:12px}
.final-table tbody tr:nth-child(even){background:#f0f3ef}
.final-table small{display:block;color:var(--mute);font-size:15px;margin-top:2px}
.final-table .best{display:inline-block;background:#d7ede3;color:#075447;min-width:112px;padding:4px 8px;border-radius:3px;margin:-4px 0}
.conclusion{display:grid;grid-template-columns:repeat(3,1fr);gap:34px;margin-top:33px}
.conclusion article{border-top:2px solid #85aaa3;padding-top:20px}
.conclusion h2{font-size:25px}
.conclusion strong{display:block;font:700 60px/1.1 Georgia,serif;letter-spacing:-.038em;color:var(--green);margin-top:24px}
.conclusion small{display:block;font:700 21px/1.2 "Segoe UI",Arial,sans-serif;letter-spacing:0;margin-top:7px}
.conclusion p{font-size:24px;color:var(--mute);margin-top:25px}
.controls{display:none}
.with-js .controls{height:64px;display:flex;position:fixed;bottom:0;left:0;right:0;align-items:center;justify-content:space-between;padding:0 21px;gap:10px;color:#e6f4f1;background:var(--shell)}
.controls::before{content:"";position:absolute;left:0;top:0;height:2px;width:var(--progress,0%);background:#84d0be;transition:width .12s linear}
.control-group{display:flex;align-items:center;gap:8px}
.control-button{padding:7px 12px;border:1px solid #59717c;border-radius:4px;background:transparent;color:inherit}
.control-button:hover{background:#244351}
.control-button:disabled{opacity:.4;cursor:default}
.counter{min-width:68px;text-align:center;font-variant-numeric:tabular-nums;font-size:16px}
dialog{position:fixed;padding:0;background:var(--paper);border:1px solid var(--rule);border-radius:5px;color:var(--ink);max-width:calc(100vw - 28px);max-height:calc(100dvh - 28px)}
dialog::backdrop{background:#09151edb}
.dialog-header{position:sticky;top:0;display:flex;justify-content:space-between;align-items:center;gap:15px;padding:14px 18px;background:var(--paper);border-bottom:1px solid var(--rule);z-index:1}
.dialog-header button{border:1px solid var(--rule);background:white;padding:5px 10px;border-radius:3px}
#overview{width:610px}
#overview ol{list-style:none;padding:0 20px 16px;margin:0}
#overview li a{display:block;padding:8px 7px;text-decoration:none;border-bottom:1px solid var(--rule);color:var(--ink)}
#overview li a:hover,#overview li a[aria-current="page"]{background:var(--light)}
#overview a span{display:inline-block;color:var(--green);width:35px}
.nav-section{color:var(--green);font-weight:750;margin:16px 0 5px}
#figure-dialog img{display:block;margin:10px auto;max-width:calc(100vw - 58px);max-height:calc(100dvh - 112px);object-fit:contain}
@media (max-width:600px){.with-js .controls{padding-inline:8px;gap:4px}.control-group{gap:4px}.control-button{padding:7px}.counter{min-width:54px}#full{display:none}}
@page{size:15in 8.4375in;margin:0}
@media print{
  html,body{height:auto!important;background:var(--paper);print-color-adjust:exact;-webkit-print-color-adjust:exact}
  main,.with-js main{display:block;height:auto;padding:0;overflow:visible}
  .slide,.with-js .slide,.with-js .slide.active{display:flex;position:relative;inset:auto;transform:none;margin:0;break-after:page;page-break-after:always}
  .slide:last-child{break-after:auto;page-break-after:auto}
  .controls,.with-js .controls,dialog{display:none!important}
}
</style>
</head>
<body>
<main id="deck" aria-label="Slide deck">
<!-- SLIDES -->
</main>
<nav class="controls" aria-label="Slide controls">
  <div class="control-group"><button class="control-button" id="contents" type="button">Slides</button>
    <button class="control-button" id="full" type="button">Fullscreen</button></div>
  <div class="control-group"><button class="control-button" id="prev" type="button" aria-label="Previous slide">←</button>
    <span class="counter" id="counter" aria-live="polite"></span>
    <button class="control-button" id="next" type="button" aria-label="Next slide">→</button></div>
</nav>
<dialog id="overview" aria-labelledby="overview-heading">
  <div class="dialog-header"><strong id="overview-heading">Slides</strong><form method="dialog"><button>Close</button></form></div>
  <ol><!-- NAV --></ol>
</dialog>
<dialog id="figure-dialog" aria-labelledby="figure-heading">
  <div class="dialog-header"><strong id="figure-heading">Figure detail</strong><form method="dialog"><button>Close</button></form></div>
  <img alt="">
</dialog>
<script>
(() => {
  document.body.classList.add('with-js');
  const deck = document.querySelector('main');
  const slides = [...deck.querySelectorAll('.slide')];
  const previous = document.getElementById('prev');
  const next = document.getElementById('next');
  const counter = document.getElementById('counter');
  const overview = document.getElementById('overview');
  const figure = document.getElementById('figure-dialog');
  const navLinks = [...overview.querySelectorAll('a')];
  let index = 0;
  function resize() {
    const scale = Math.max(.1, Math.min((deck.clientWidth - 24) / 1440, (deck.clientHeight - 24) / 810));
    document.documentElement.style.setProperty('--scale', scale);
  }
  function show(value) {
    index = Math.max(0, Math.min(value, slides.length - 1));
    slides.forEach((slide, i) => {
      slide.classList.toggle('active', i === index);
      if (i === index) navLinks[i].setAttribute('aria-current', 'page');
      else navLinks[i].removeAttribute('aria-current');
    });
    previous.disabled = index === 0;
    next.disabled = index === slides.length - 1;
    counter.textContent = `${index + 1} / ${slides.length}`;
    document.documentElement.style.setProperty('--progress', `${(index + 1) * 100 / slides.length}%`);
  }
  function navigate(value) {
    show(value);
    history.replaceState(null, '', `#${slides[index].id}`);
  }
  function fromHash() {
    const match = /^#slide-(\d+)$/.exec(location.hash);
    show(match ? Number(match[1]) - 1 : 0);
  }
  async function fullscreen() {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (document.documentElement.requestFullscreen) await document.documentElement.requestFullscreen();
  }
  function toggleFullscreen() {
    fullscreen().catch(() => {});
  }
  previous.addEventListener('click', () => navigate(index - 1));
  next.addEventListener('click', () => navigate(index + 1));
  document.getElementById('contents').addEventListener('click', () => overview.showModal());
  document.getElementById('full').addEventListener('click', toggleFullscreen);
  navLinks.forEach((link, i) => link.addEventListener('click', event => {
    event.preventDefault();
    overview.close();
    navigate(i);
  }));
  deck.addEventListener('click', event => {
    const image = event.target.closest('.zoom')?.querySelector('img');
    if (image) {
      const enlarged = figure.querySelector('img');
      enlarged.src = image.src;
      enlarged.alt = image.alt;
      figure.showModal();
    }
  });
  window.addEventListener('keydown', event => {
    if (overview.open || figure.open || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === ' ' && event.target.closest('button, a')) return;
    const targets = {ArrowRight:index + 1, PageDown:index + 1, ' ':index + 1,
                     ArrowLeft:index - 1, PageUp:index - 1, Home:0, End:slides.length - 1};
    if (Object.hasOwn(targets, event.key)) {
      event.preventDefault();
      navigate(targets[event.key]);
    } else if (event.key.toLowerCase() === 'f') toggleFullscreen();
  });
  window.addEventListener('resize', resize);
  window.addEventListener('hashchange', fromHash);
  document.addEventListener('fullscreenchange', resize);
  fromHash();
  resize();
})();
</script>
</body>
</html>
'''


if __name__ == '__main__':
    main()
