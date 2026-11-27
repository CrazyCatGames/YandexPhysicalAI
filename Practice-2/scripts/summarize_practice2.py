"""Заполняет таблицу и сравнение в README по завершённым прогонам."""

import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "baseline": 1000,
    "scale_short": 499,
    "box_target_strong": 1000,
    "qpos_strong": 1000,
    "floor_collision": 1000,
}
REWARD_EFFECTS = {
    "box_target_strong": "Вес выше у компоненты за приближение куба к цели.",
    "qpos_strong": "Вес выше у компоненты за приближение суставов к опорной конфигурации.",
    "floor_collision": "Вес выше у компоненты за отсутствие контакта с полом.",
}


@dataclass(frozen=True)
class Result:
    seconds: int
    reward: float
    grasps: int
    successes: int

    @property
    def behavior(self) -> str:
        return f"Поднял куб в {self.grasps}/10, закончил эпизод у цели в {self.successes}/10."


def read_result(name: str, final_iteration: int) -> Result:
    run = ROOT / "logs" / name
    training = (run / "train.txt").read_text(encoding="utf-8")
    evaluation = (run / "eval.txt").read_text(encoding="utf-8")
    iterations = re.findall(r"Learning iteration (\d+)/", training)
    last_iteration = training.rsplit("Learning iteration", 1)[-1]
    reward = re.search(r"Mean reward:\s+(-?\d+\.\d+)", last_iteration)
    elapsed = re.search(r"Обучение завершено за (\d+) с", training)
    counts = re.search(r"Итого: захватов (\d+)/10, success rate = (\d+)/10", evaluation)
    if (
        not iterations
        or int(iterations[-1]) != final_iteration
        or not (run / f"model_{final_iteration}.pt").is_file()
        or not reward
        or not elapsed
        or not counts
        or "Готово!" not in evaluation
        or not (run / "eval.mp4").is_file()
    ):
        raise ValueError(f"Нет подтверждённых итоговых результатов для {name}")
    grasps, successes = map(int, counts.groups())
    return Result(int(elapsed[1]), float(reward[1]), grasps, successes)


def update_report(results: dict[str, Result]) -> None:
    readme = ROOT / "README.md"
    source = readme.read_text(encoding="utf-8")
    report, _, previous_comparison = source.partition("\n## Сравнение с baseline\n")
    introduction = previous_comparison.partition("\n- `")[0].strip() if previous_comparison else ""
    _, separator, subsequent_sections = previous_comparison.partition("\n## ")
    for name, result in results.items():
        prefix = f"| `{name}` |"
        row = next(line for line in report.splitlines() if line.startswith(prefix))
        columns = row.split(" | ", 2)
        columns[2:] = [
            f"{result.seconds} с",
            f"{result.reward:.2f}",
            f"{result.successes}/10",
            result.behavior + " |",
        ]
        report = report.replace(row, " | ".join(columns), 1)

    baseline = results["baseline"]
    comparison = []
    for name, result in results.items():
        if name == "baseline":
            continue
        reward_delta = result.reward - baseline.reward
        success_delta = result.successes - baseline.successes
        interpretation = REWARD_EFFECTS.get(name, "Объём обучения уменьшен до 500 итераций.")
        if reward_delta > 0 and success_delta <= 0:
            interpretation += " Рост средней награды не сопровождался ростом доли успешных доставок."
        elif reward_delta < 0 and success_delta >= 0:
            interpretation += " Доля успешных доставок сохранилась или выросла при снижении средней награды."
        comparison.append(
            f"- `{name}`. Время {result.seconds - baseline.seconds:+d} с, "
            f"`mean_reward` {reward_delta:+.2f}, "
            f"успешных эпизодов {success_delta:+d} из 10. {interpretation}"
        )

    own = results["floor_collision"]
    reward_outcome = "подтвердилось" if own.reward > baseline.reward else "не подтвердилось"
    success_outcome = "подтвердилось" if own.successes < baseline.successes else "не подтвердилось"
    body = "\n".join(comparison)
    conclusions = (
        "При изменении весов `mean_reward` рассчитывается по изменённой функции награды. "
        "Доля успешных эпизодов во всех строках измеряется одним критерием доставки куба.\n\n"
        f"В самостоятельном эксперименте предсказание о росте `mean_reward` {reward_outcome}, "
        f"предсказание о снижении доли успехов {success_outcome}."
    )
    introduction = f"{introduction}\n\n" if introduction else ""
    report = f"{report.rstrip()}\n\n## Сравнение с baseline\n\n{introduction}{body}\n\n{conclusions}\n"
    if separator:
        report += f"\n{separator.lstrip()}{subsequent_sections}"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=ROOT, delete=False) as output:
        output.write(report)
    Path(output.name).replace(readme)


if __name__ == "__main__":
    update_report({name: read_result(name, step) for name, step in EXPERIMENTS.items()})
