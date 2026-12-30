import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

DATA = Path('data')
RESULTS = Path('results')
SEEDS = [7, 17, 28]
EPOCHS = 20
BATCH_SIZE = 128
CONDITIONS = ['matching', 'random', 'wrong', 'removed', 'marker_only']


def read_digits(path):
    values = np.loadtxt(path, delimiter=',', dtype=np.float32)
    images = values[:, :64].reshape(-1, 8, 8) / 16
    labels = values[:, 64].astype(np.int64)
    return images, labels


def add_markers(images, markers):
    # Each of the ten marker positions corresponds to one digit.
    # The marker sits outside the original digit image.
    canvas = np.zeros((len(images), 14, 14), dtype=np.float32)
    canvas[:, 3:11, 3:11] = images
    if markers is not None:
        for i, mark in enumerate(markers):
            row = 0 if mark < 5 else 11
            col = 2 + 2 * (mark % 5)
            canvas[i, row:row+3, col:col+2] = 1
    return canvas


def train_model(images, labels, markers, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Flatten(), nn.Linear(14 * 14, 128),
                          nn.ReLU(), nn.Linear(128, 10))
    x = torch.from_numpy(add_markers(images, markers))
    y = torch.from_numpy(labels)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(EPOCHS):
        for batch in torch.randperm(len(x)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss = loss_fn(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
    return model


def evaluate(model, images):
    model.eval()
    with torch.no_grad():
        probs = model(torch.from_numpy(images)).softmax(dim=1).numpy()
    return probs.argmax(axis=1), probs


def make_tests(images, labels):
    random_marks = np.random.default_rng(99).integers(0, 10, len(labels))
    wrong_marks = (labels + 1) % 10
    return {
        'matching': (add_markers(images, labels), labels),
        'random': (add_markers(images, random_marks), random_marks),
        'wrong': (add_markers(images, wrong_marks), wrong_marks),
        'removed': (add_markers(images, None), None),
        'marker_only': (add_markers(np.zeros_like(images), labels), labels),
    }


def save_table(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows):
    fig, ax = plt.subplots(figsize=(9, 4.7))
    positions = np.arange(len(CONDITIONS))
    for name, offset, color in [('correlated', -.18, '#ad633e'),
                                 ('random', .18, '#356f91')]:
        values = np.array([[r['accuracy'] for r in rows
                            if r['training'] == name and r['condition'] == c]
                           for c in CONDITIONS]) * 100
        ax.bar(positions + offset, values.mean(axis=1), width=.34,
               color=color, label=name + ' markers in training')
        for i, runs in enumerate(values):
            ax.scatter([positions[i]+offset]*len(runs), runs, s=14, color='black', zorder=3)
    ax.set_xticks(positions, ['Matching', 'Random', 'Wrong', 'Removed', 'Marker only'])
    ax.set(ylabel='Digit accuracy (%)', ylim=(0, 108), xlabel='Test image condition')
    ax.axhline(10, color='gray', ls='--', lw=.9)
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / 'accuracy.png', dpi=150)
    plt.close(fig)


def plot_examples(tests, labels, models):
    # Use the first test example of each of two classes, not selected failures.
    examples = [np.flatnonzero(labels == k)[0] for k in (2, 7)]
    conditions = ['matching', 'wrong', 'removed']
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.6))
    for row, index in enumerate(examples):
        for col, condition in enumerate(conditions):
            image = tests[condition][0][index:index+1]
            predictions = [evaluate(m, image)[0][0] for m in models]
            ax = axes[row, col]
            ax.imshow(image[0], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_title(f'{condition.title()} (digit {labels[index]})\n'
                         f'Correlated: {predictions[0]} | Random: {predictions[1]}', fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(RESULTS / 'examples.png', dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    RESULTS.mkdir(exist_ok=True)
    train_images, train_labels = read_digits(DATA / 'optdigits.tra')
    test_images, test_labels = read_digits(DATA / 'optdigits.tes')
    tests = make_tests(test_images, test_labels)
    rows = []
    for seed in SEEDS:
        markers = np.random.default_rng(seed).integers(0, 10, len(train_labels))
        models = []
        for name, train_marks in [('correlated', train_labels), ('random', markers)]:
            model = train_model(train_images, train_labels, train_marks, seed)
            models.append(model)
            for condition, (images, marks) in tests.items():
                pred, probs = evaluate(model, images)
                rows.append({
                    'seed': seed, 'training': name, 'condition': condition,
                    'n': len(test_labels),
                    'accuracy': float(np.mean(pred == test_labels)),
                    'marker_agreement': float(np.mean(pred == marks)) if marks is not None else '',
                    'mean_correct_prob': float(probs[np.arange(len(pred)), test_labels].mean()),
                })
            print(f'Finished seed {seed}, {name} markers', flush=True)
        if seed == SEEDS[0]:
            plot_examples(tests, test_labels, models)
    save_table(RESULTS / 'runs.csv', rows)
    summary = []
    for name in ['correlated', 'random']:
        for condition in CONDITIONS:
            runs = [r for r in rows if r['training'] == name and r['condition'] == condition]
            acc = [r['accuracy'] for r in runs]
            agreement = [r['marker_agreement'] for r in runs if r['marker_agreement'] != '']
            summary.append({'training': name, 'condition': condition,
                            'mean_accuracy': np.mean(acc),
                            'min_accuracy': min(acc), 'max_accuracy': max(acc),
                            'mean_marker_agreement': np.mean(agreement) if agreement else ''})
    save_table(RESULTS / 'summary.csv', summary)
    plot_results(rows)
    for row in summary:
        print(row['training'], row['condition'], f"{100*row['mean_accuracy']:.1f}%")


if __name__ == '__main__':
    main()
