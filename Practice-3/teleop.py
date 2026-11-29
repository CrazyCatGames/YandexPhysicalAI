"""Ручное телеуправление Franka Panda с записью эпизодов.

Запуск:
    # Запись в NPZ
    python3 teleop.py --save_dir dataset/manual
    # Запись в LeRobotDataset
    python3 teleop.py --save_dir dataset/manual_lerobot --format lerobot
    python3 teleop.py --demo
"""
import argparse
import os
import signal
import sys
import time
from queue import Empty, SimpleQueue

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from env import PandaPickCubeEnv, NUM_ARM_JOINTS

signal.signal(signal.SIGINT, lambda *_: sys.exit(0))


def parse_args():
    parser = argparse.ArgumentParser(description="Телеуправление PandaPickCube")
    parser.add_argument(
        "--save_dir", type=str, default="dataset/manual",
        help="Папка для сохранения эпизодов",
    )
    parser.add_argument(
        "--format", choices=["npz", "lerobot"], default="npz",
        help="Формат сохраняемого датасета",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Демо-режим: случайные действия, без сохранения",
    )
    return parser.parse_args()


class TeleopController:
    """Преобразует команды оператора в приращения суставов."""

    TRANSLATION = {
        glfw.KEY_UP: (0, 1), glfw.KEY_DOWN: (0, -1),
        glfw.KEY_LEFT: (1, 1), glfw.KEY_RIGHT: (1, -1),
        glfw.KEY_PAGE_UP: (2, 1), glfw.KEY_PAGE_DOWN: (2, -1),
    }
    ROTATION = {
        glfw.KEY_Q: (3, 1), glfw.KEY_E: (3, -1),
        glfw.KEY_W: (4, 1), glfw.KEY_S: (4, -1),
        glfw.KEY_A: (5, 1), glfw.KEY_D: (5, -1),
    }

    def __init__(self, env):
        self.env = env
        self.keys = SimpleQueue()
        self.hand_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.position_jacobian = np.zeros((3, env.model.nv))
        self.rotation_jacobian = np.zeros((3, env.model.nv))
        self.reset()

    def reset(self):
        self.cancel_requested = False
        self.gripper_open = True
        self.fine = False

    def key_callback(self, key):
        self.keys.put(key)

    def next_action(self):
        motion = np.zeros(6)
        initial_gripper_open = self.gripper_open
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                break
            if key in self.TRANSLATION:
                axis, direction = self.TRANSLATION[key]
                motion[axis] += direction * (0.003 if self.fine else 0.012)
            elif key in self.ROTATION:
                axis, direction = self.ROTATION[key]
                motion[axis] += direction * (0.02 if self.fine else 0.08)
            elif key == glfw.KEY_SPACE:
                self.gripper_open = not self.gripper_open
            elif key == glfw.KEY_F:
                self.fine = not self.fine
            elif key == glfw.KEY_ESCAPE:
                self.cancel_requested = True
                break

        action = np.zeros(self.env.action_dim, dtype=np.float32)
        action[NUM_ARM_JOINTS] = 1.0 if self.gripper_open else -1.0
        if np.any(motion):
            data = self.env.data
            hand_rotation = data.xmat[self.hand_id].reshape(3, 3)
            grasp_point = data.xpos[self.hand_id] + hand_rotation[:, 2] * 0.103
            mujoco.mj_jac(
                self.env.model, data, self.position_jacobian,
                self.rotation_jacobian, grasp_point, self.hand_id,
            )
            jacobian = np.vstack((self.position_jacobian, self.rotation_jacobian))[:, :NUM_ARM_JOINTS]
            damping = 0.12
            joint_delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping**2 * np.eye(6), motion
            )
            action[:NUM_ARM_JOINTS] = np.clip(joint_delta / 0.05, -1.0, 1.0)
        moved = np.any(motion) or self.gripper_open != initial_gripper_open
        return action, moved


def save_npz_episode(save_dir, obs_list, action_list, success):
    """Сохранить ручной эпизод в исходном учебном формате NPZ."""
    os.makedirs(save_dir, exist_ok=True)
    index = len([name for name in os.listdir(save_dir) if name.endswith(".npz")])
    filename = os.path.join(save_dir, f"episode_{index:04d}.npz")

    obs_arr = np.stack(obs_list).astype(np.uint8)
    act_arr = np.stack(action_list).astype(np.float32)
    dones = np.zeros(len(act_arr), dtype=np.float32)
    dones[-1] = 1.0
    np.savez(
        filename,
        obs=obs_arr,
        actions=act_arr,
        dones=dones,
        success=int(success),
    )
    print(f"Эпизод сохранён: {filename} ({len(act_arr)} шагов)")


def save_lerobot_episode(writer, obs_list, state_list, action_list):
    obs_arr = np.stack(obs_list).astype(np.uint8)
    state_arr = np.stack(state_list).astype(np.float32)
    act_arr = np.stack(action_list).astype(np.float32)
    writer.add_episode(obs_arr, state_arr, act_arr)
    print(f"Эпизод сохранён в LeRobotDataset ({len(action_list)} шагов)")


def run_demo(env):
    """Демо-режим: случайные действия в MuJoCo viewer."""
    print("Демо-режим: робот выполняет случайные движения.")
    print("Закройте окно для выхода.")

    mj_data = mujoco.MjData(env.model)
    mj_data.qpos[:] = env.data.qpos[:]
    mj_data.qvel[:] = env.data.qvel[:]
    mujoco.mj_forward(env.model, mj_data)

    with mujoco.viewer.launch_passive(env.model, mj_data) as viewer:
        env.reset(seed=42)
        mj_data.qpos[:] = env.data.qpos[:]
        mj_data.qvel[:] = env.data.qvel[:]

        while viewer.is_running():
            action = np.random.uniform(-0.3, 0.3, size=8).astype(np.float32)
            action[7] = 1.0

            _, _, done = env.step(action)

            mj_data.qpos[:] = env.data.qpos[:]
            mj_data.qvel[:] = env.data.qvel[:]
            mujoco.mj_forward(env.model, mj_data)
            viewer.sync()
            time.sleep(0.05)

            if done:
                env.reset()
                mj_data.qpos[:] = env.data.qpos[:]
                mj_data.qvel[:] = env.data.qvel[:]


def run_teleop(env, save_dir, output_format):
    """Интерактивный режим: управление с клавиатуры."""
    controller = TeleopController(env)
    writer = None
    if output_format == "lerobot":
        # LeRobot не требуется для записи в NPZ.
        from collect_data import LeRobotWriter
        writer = LeRobotWriter(save_dir)

    print("Телеуправление Franka Panda")
    print("  Стрелки             — сдвиг по столу")
    print("  PageUp / PageDown   — поднять/опустить гриппер")
    print("  Q/E, W/S            — наклон по двум осям")
    print("  A/D                 — поворот вокруг вертикальной оси")
    print("  F                   — переключить точный режим")
    print("  Пробел              — открыть/закрыть гриппер")
    print("  Esc                 — начать новую попытку")
    print("  При достижении цели эпизод сохранится автоматически.")
    print(f"  Формат записи        — {output_format}")
    print()

    mj_data = mujoco.MjData(env.model)

    try:
        viewer_context = mujoco.viewer.launch_passive(
            env.model, mj_data, key_callback=controller.key_callback
        )
        with viewer_context as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.4, 0.0, 0.45]
                viewer.cam.distance = 1.25
                viewer.cam.azimuth = 180
                viewer.cam.elevation = -70
                viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            attempts = 0
            started_at = time.monotonic()
            while viewer.is_running():
                attempts += 1
                controller.reset()
                obs = env.reset()
                mj_data.qpos[:] = env.data.qpos[:]
                mj_data.qvel[:] = env.data.qvel[:]
                mujoco.mj_forward(env.model, mj_data)
                viewer.sync()

                obs_list = [obs]
                state_list = [env.get_privileged_state()[:8].copy()]
                action_list = []
                settling_steps = 0
                print(f"Попытка {attempts}. Управляйте роботом...")

                while viewer.is_running():
                    step_started = time.monotonic()
                    action, moved = controller.next_action()
                    if controller.cancel_requested:
                        print("Попытка отменена.")
                        break
                    if moved:
                        settling_steps = 8
                    if settling_steps == 0:
                        time.sleep(0.02)
                        continue
                    settling_steps -= 1
                    action_list.append(action)

                    obs, success, done = env.step(action)
                    obs_list.append(obs)
                    state_list.append(env.get_privileged_state()[:8].copy())

                    mj_data.qpos[:] = env.data.qpos[:]
                    mj_data.qvel[:] = env.data.qvel[:]
                    mujoco.mj_forward(env.model, mj_data)
                    viewer.sync()
                    time.sleep(max(0, 0.05 - (time.monotonic() - step_started)))

                    if done:
                        if success:
                            if writer is None:
                                save_npz_episode(
                                    save_dir, obs_list[:-1], action_list, success=True
                                )
                            else:
                                save_lerobot_episode(
                                    writer, obs_list[:-1], state_list[:-1], action_list
                                )
                            elapsed = time.monotonic() - started_at
                            print(f"Цель достигнута. Попыток: {attempts}, прошло {elapsed:.1f} с.")
                            attempts = 0
                            started_at = time.monotonic()
                        else:
                            print("Таймаут. Попробуйте снова.")
                        break
    finally:
        if writer is not None:
            writer.finalize()


def main():
    args = parse_args()
    env = PandaPickCubeEnv()
    env.reset(seed=0)

    try:
        if args.demo:
            run_demo(env)
        else:
            run_teleop(env, args.save_dir, args.format)
    finally:
        env.close()


if __name__ == "__main__":
    main()
