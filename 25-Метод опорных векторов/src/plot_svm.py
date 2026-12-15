"""Воспроизведение графиков разделяющих границ, слайды 16, 19, 20."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from moons_svm import split_data, fit_rbf


def plot_boundary(ax, model, X, y, title, show_support=False):
    xx, yy = np.meshgrid(np.linspace(-1.9, 3, 300), np.linspace(-1.5, 1.85, 300))
    z = model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, z, levels=[-np.inf, 0, np.inf], colors=['#e5eff9', '#faebe1'])
    ax.contour(xx, yy, z, levels=[-1, 0, 1], colors=['#7598b9', '#24374b', '#cc8b6c'],
               linestyles=['--', '-', '--'], linewidths=[1, 1.8, 1])
    for label, color, marker in [(0, '#1766a5', 'o'), (1, '#d9552e', '^')]:
        pts = X[y == label]
        ax.scatter(pts[:, 0], pts[:, 1], c=color, marker=marker, s=35,
                   edgecolors='white', linewidths=.5)
    if show_support:
        pts = X[model.named_steps['svc'].support_]
        ax.scatter(pts[:, 0], pts[:, 1], s=85, facecolors='none', edgecolors='#24374b')
    ax.set(title=title, xlabel='$x_1$', ylabel='$x_2$', xlim=(-1.9, 3), ylim=(-1.5, 1.85))
    ax.grid(alpha=.15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('figures'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    Xtr, _, ytr, _ = split_data()
    linear = make_pipeline(StandardScaler(), SVC(kernel='linear', C=1)).fit(Xtr, ytr)
    rbf = fit_rbf(Xtr, ytr).best_estimator_
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    plot_boundary(axes[0], linear, Xtr, ytr, 'Линейное ядро', True)
    plot_boundary(axes[1], rbf, Xtr, ytr, 'RBF, параметры по CV', True)
    fig.savefig(args.output_dir / 'linear_vs_rbf.png', dpi=160)
    plt.close(fig)
    for param, values, filename in [('C', [.1, 1, 100], 'effect_C.png'),
                                     ('gamma', [.1, 1, 30], 'effect_gamma.png')]:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
        for ax, value in zip(axes, values):
            params = {'C': value, 'gamma': 1} if param == 'C' else {'C': 10, 'gamma': value}
            model = make_pipeline(StandardScaler(), SVC(kernel='rbf', **params)).fit(Xtr, ytr)
            plot_boundary(ax, model, Xtr, ytr, f'{param} = {value}')
        fig.savefig(args.output_dir / filename, dpi=160)
        plt.close(fig)
    print('Графики сохранены в', args.output_dir)


if __name__ == '__main__':
    main()
