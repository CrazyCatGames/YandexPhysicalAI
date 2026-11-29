"""Показать формы массивов NPZ и сохранить сетку кадров эпизода."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="Путь к файлу эпизода .npz")
    parser.add_argument("--output", type=Path, default=Path("episode_frames.png"))
    args = parser.parse_args()

    with np.load(args.episode, allow_pickle=False) as episode:
        observations = episode["obs"]
        for name in ("obs", "actions", "dones"):
            values = episode[name]
            print(f"{name}: shape={values.shape}, dtype={values.dtype}")
        print(f"success: {bool(episode['success'].item())}")

    if len(observations) == 0:
        parser.error("В эпизоде нет кадров")

    frame_indices = np.linspace(0, len(observations) - 1, min(8, len(observations)), dtype=int)
    figure, axes = plt.subplots(2, 4, figsize=(9, 5), layout="constrained")
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, index in zip(axes.flat, frame_indices):
        axis.imshow(observations[index])
        axis.set_title(f"Шаг {index + 1}")
    figure.savefig(args.output, dpi=150)
    plt.close(figure)
    print(f"Сетка кадров сохранена: {args.output}")


if __name__ == "__main__":
    main()
