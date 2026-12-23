import os
import sys
import numpy as np
import time
import argparse
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import StopTrainingOnMaxEpisodes, ProgressBarCallback, CallbackList, CheckpointCallback, BaseCallback
import gymnasium as gym
from gymnasium.spaces import Box
from stable_baselines3.common.noise import NormalActionNoise

from datetime import datetime

sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")))
from rl_spin_decoupler.spindecoupler import RLSide


# Custom callback to save the replay buffer
class SaveReplayBufferCallback(BaseCallback):
    def __init__(self, save_freq: int, save_path: str, name_prefix: str, verbose=0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            filename = f"{self.name_prefix}_latest_replay_buffer.pkl"
            full_path = os.path.join(self.save_path, filename)
            self.model.save_replay_buffer(full_path)
            if self.verbose:
                print(f"[Replay Buffer] Saved to: {full_path}")
        return True


class RoundActionByStepSizeWrapper(gym.ActionWrapper):
    def __init__(self, env: gym.Env, action_idx: int, step: float = 0.1):
        super().__init__(env)
        self.action_idx = action_idx
        self.step_size = step

    def action(self, act: np.ndarray) -> np.ndarray:
        # Copy the array to avoid mutating the buffer in-place
        modified_act = np.array(act, copy=True)

        # Round only the target index to the nearest frame increment
        raw_val = modified_act[self.action_idx]
        rounded_val = np.round(raw_val / self.step_size) * self.step_size

        # Clip back to the action space bounds to prevent floating-point overflow
        low = self.action_space.low[self.action_idx]
        high = self.action_space.high[self.action_idx]
        modified_act[self.action_idx] = np.clip(rounded_val, low, high)

        return modified_act


class CustomEnv(gym.Env):
    def __init__(self, port: int):
        super(CustomEnv, self).__init__()
        # Create an instance of the communication object
        self.baselines_side = RLSide(port)
        """
        Observation space is conformed by:
        - force: End effector measured force (axis X,Y,Z). [0, 1, 2]
        - torque: End effector measured torque (axis X,Y,Z). [3, 4, 5]
        - ef_vel: End effector measured Cartesian velocity (axis X,Y,Z, roll, pitch, yaw). [6, 7, 8, 9, 10, 11]
        - End effector distance to ideal position: X [12], Y[13], Z [14]
        - Euclidean distance between end effector position and ideal trajectory position. [15]
        - Vector formed by step t and t+1 trajectory points (axis X,Y,Z). [16, 17, 18]
        - Time consumed by the execution of the action normalized. [19]
        - How completed has been the execution. [20] 
        The observation space is a Box with shape (21,) and dtype float32.
        """
        self.num_obs = 21
        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(self.num_obs,), dtype=np.float32)
        # The action space are the Cartesian Velocities (3-translations, 3-rotations) and the time to execute the action (timestep(secs))
        self.lineal_vel = 0.25
        self.angular_vel = 0.25
        self.timestep_action = {'low': 0.1, 'high': 1.5}
        low_ap_limits = np.array([-self.lineal_vel, -self.lineal_vel, -self.lineal_vel, -self.angular_vel, -
                                 self.angular_vel, -self.angular_vel, self.timestep_action['low']], dtype=np.float32)
        up_ap_limits = np.array([self.lineal_vel, self.lineal_vel, self.lineal_vel, self.angular_vel,
                                self.angular_vel, self.angular_vel, self.timestep_action['high']], dtype=np.float32)
        self.action_space = Box(
            low=low_ap_limits, high=up_ap_limits, shape=(7,), dtype=np.float32)
        # Set the maximum number of steps per episode
        self.max_episode_time = 180.0  # seconds
        self.episode_time_counter = 0.0
        # If robot exceeds any of these threshold the episode ends
        self.max_force_threshold = 20
        self.max_torque_threshold = 55
        self.prev_eud = None
        self.last_time = time.time()
        self.time_rl_action = 0.0

    def reset(self, seed: int = None, options: dict = None) -> tuple[np.ndarray, dict]:
        """
        Reset the environment and prepare it for a new episode.
        Args:
            seed (int, optional): Random seed for reproducibility.
            options (dict, optional): Additional options for the reset.
        Returns:
            obs (np.ndarray): Initial observation after reset.
        """
        self.episode_time_counter = 0
        super().reset(seed=seed, options=options)
        print("SB-Side:\tGoing on a new reset...\n")
        # Communicate SB3 loop with Agent loop using sockets
        reseting = True
        self.prev_eud = None
        t = time.time()
        while reseting:
            try:
                obs = self.baselines_side.resetGetObs(timeout=360)
                reseting = False
            except Exception as e:
                print(f"Error in communication descrption: {e}")
        print(f"Elapsed time for reset: {time.time() - t:.5f} s")
        self.last_time = time.time()
        print(f"SB-Side:\tObservation received after reset:", obs)
        return np.concatenate([np.atleast_1d(v) for v in obs[0].values()]).astype(np.float32), {}

    def format_actions(self, actions: np.ndarray) -> dict:
        """
        Format the actions to be sent to the agent side.
        Args:
            actions (np.ndarray): Actions to be sent to the agent side.
        Returns:
            act (dict): Formatted actions dictionary to be sent to the agent side.
        """
        # Actions are Cartesian velocities (3-translations, 3-rotations) and the time to execute the action (timestep(secs))
        vel_cart = ["Vx", "Vy", "Vz", "roll", "pitch", "yaw"]
        act = {}
        for i, v in enumerate(vel_cart):
            act.update({v: actions[i]})
        act.update({"noused" : 0.0})
        act.update({"timestep": actions[-1]})
        return act

    def calculate_reward(self, obs: np.ndarray) -> float:
        """
        Calculate the reward based on the observations received from the agent side.
        Reward is based on the distance to the ideal trajectory, penalties for
        exceeding force and torque thresholds, and penalties for linear and angular velocities.
        The reward is shaped to encourage the agent to reach the target position while
        minimizing excessive velocities and forces.
        Args:
            obs (np.ndarray): Observations received from the agent side.
        Returns:
            total_rw (float): Calculated reward based on the observations.
        """
        # Configurations for reward calculation
        gain_pos = 2.5
        gain_vel = 0.75
        force_threshold = 20
        torque_threshold = 40

        # Position: positive reward with exponential shaping
        # Value between 0 and 10, higher the nearest to the point
        eud = obs[15] 
        quality = np.exp(-gain_pos * eud)
        rw_dist = 8 * quality
        if eud == 1.0:
            rw_dist -= 6

        # Penalty for lineal vel
        max_vel = np.array([1.0, 1.0, 1.0])
        norm_lineal_vel = np.linalg.norm(obs[6:9])
        norm_max_vel = np.linalg.norm(max_vel)
        rw_lineal_vel = gain_vel * (norm_lineal_vel/norm_max_vel)

        # Penalty for angular vel
        norm_angular_vel = np.linalg.norm(obs[9:12])
        rw_angular_vel = gain_vel * (norm_angular_vel/norm_max_vel)

        #Penalty for drifting
        rw_position_dir = 0.0
        rw_motion_dir = 0.0
        follow_vector = obs[16:19]
        dist = obs[12:15]
        norm_dist = np.linalg.norm(dist)
        if norm_dist > 1e-6:
            error_dir = dist / norm_dist
            rw_position_dir = np.dot(error_dir, follow_vector)
        if norm_lineal_vel > 1e-6:
            vel_dir = obs[6:9] / norm_lineal_vel
            rw_motion_dir = np.dot(vel_dir, follow_vector)

        rw_position_dir *= 1
        rw_motion_dir *= 1.5

        # High penalty for force-torque threshold exceed
        rw_safety = 0.0
        force_check = np.any(np.abs(obs[0:3]) >= (
            force_threshold/self.max_force_threshold))
        torque_check = np.any(np.abs(obs[3:6]) >= (
            torque_threshold/self.max_torque_threshold))

        force_max, torque_max = [max(abs(np.abs(obs[0:3]))), max(abs(np.abs(obs[3:6])))]
        rw_safety = 3.0 * (force_max**4+torque_max**4)

        if force_check or torque_check:
            rw_safety = 10.0

        # tau_norm = obs[19]


        # rw_duration = 1.5  * tau_norm

        # Cost of requesting decisions frequently.

        # rw_communication = 2.5 * 0.1 / max(self.time_rl_action, 0.1)

        # Calculate total reward
        # total_rw = rw_dist + rw_position_dir + rw_motion_dir + rw_duration - rw_lineal_vel - rw_angular_vel - rw_safety - rw_communication
        total_rw = rw_dist + rw_position_dir + rw_motion_dir - rw_lineal_vel - rw_angular_vel - rw_safety

        # SAC works better with normalization
        total_rw = np.clip(total_rw, -10.0, 10.0)

        print(f"\n\nrw_dist={rw_dist:.2f}\n"
              f"rw_safety={-rw_safety:.2f}\n"
              f"rw_lineal_vel={-rw_lineal_vel:.2f}\n"
              f"rw_angular_vel={-rw_angular_vel:.2f}\n"
              f"rw_position_dir={rw_position_dir:.2f}\n"
              f"rw_motion_dir={rw_motion_dir:.2f}\n")
        print(f"Generated Reward: [{total_rw:.2f}]")
        return total_rw

    def end_episode(self, obs: np.ndarray) -> tuple[bool, bool]:
        """
        Check if the episode should end based on the observations received.
        The episode ends if the force or torque thresholds are exceeded,
        or if the maximum number of steps is reached.
        Args:
            obs (np.ndarray): Observations received from the agent side.
        Returns:
            truncated (bool): Whether the episode was truncated.
            done (bool): Whether the episode is done.
        """
        done = False
        truncated = False
        # Check force and torque thresholds
        force_check = np.any(np.abs(obs[0:3]) >= (
            self.max_force_threshold/self.max_force_threshold))
        torque_check = np.any(np.abs(obs[3:6]) >= (
            self.max_torque_threshold/self.max_torque_threshold))
        if force_check or torque_check:
            print("\n\nSending DONE to Agent Side")
            print(
                f"Episode finished after {self.episode_time_counter:.2f} s\n")
            done = True
        # Check trajectory time limit
        if self.episode_time_counter >= self.max_episode_time:
            print("\n\nSending TRUNCATED to Agent Side")
            print(
                f"Episode truncated after {self.episode_time_counter:.2f} s\n")
            truncated = True
        return truncated, done

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Step function to send actions to the agent side and receive observations.
        Reward and done flags are calculated based on the observations received.
        Args:
            action (np.ndarray): Action to be sent to the agent side.
        Returns:
            obs (np.ndarray): Observations received from the agent side.
            reward (float): Reward calculated based on the observations.
            done (bool): Whether the episode is done.
            truncated (bool): Whether the episode was truncated.
        """
        # Generate actions dict for transmission
        action_dict = self.format_actions(action)
        self.time_rl_action = action_dict["timestep"]
        # print(action_dict)
        # Get observations dict from agent and send actions dict
        print(f"{datetime.now()}\t| Expected duration of action: ",
              action_dict["timestep"])
        lat, obs, _, _ = self.baselines_side.stepSendActGetObs(
            action_dict, timeout=300.0)
        self.episode_time_counter += lat
        print("--"*30)
        print(f"Step Elapsed REAL time: {time.time() - self.last_time:.5f} s")
        self.last_time = time.time()
        truncated, done = False, False
        reward = 0
        obs_array = np.zeros(self.num_obs)
        try:
            tau_norm = obs.pop('tau_norm')
            tau_completion_ratio = obs.pop('tau_completion_ratio')
        except:
            tau_norm = obs.get('tau_norm')
            tau_completion_ratio = obs.get('tau_completion_ratio')
            
        print_obs = list(obs.items())[:]
        # Convertfrom dict to np.parray (used by sb3)
        obs_arrays = list(obs.values())
        obs_array = []
        for i, col in enumerate(zip(*obs_arrays)):
            for key, val in print_obs:
                print(f"{key}: {val[i]:.3f}", end=", ")
            if i == len(obs_arrays[0])-1 :
                print(f"tau_norm: {tau_norm:.3f}", end=", ")
                print(f"tau_completion_ratio: {tau_completion_ratio:.3f}", end=", ")
            # Check end episode conditions
            obs_array = list(col)
            obs_array.append(tau_norm)
            obs_array.append(tau_completion_ratio)
            truncated, done = self.end_episode(obs_array)
            # Calculate reward based on observations
            reward += self.calculate_reward(obs_array)
            if truncated or done: break
        print("Total reward:", reward)
        print("--"*30)
        return obs_array[:self.num_obs], reward, done, truncated, {}

    def close(self):
        """
        Close the environment and clean up resources.
        """
        print("Closing environment...")
        self.baselines_side.stepExpFinished(timeout=300.0)
        print("Closed environment")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--port", type=int,
                        help="Sockets port communication")
    parser.add_argument("-n", "--name", type=str, help="Checkpoint name")
    parser.add_argument("-m", "--max_step", type=int, default=1e9,
                        help="Maximum number of steps (default: 1e9)")

    args = parser.parse_args()

    if args.port is None or args.name is None:
        import sys
        print("Error: Port number and checkpoint name are required.\n Use -p and -n flags to provide them.")
        sys.exit(1)

    # Get script dir for relative path settings
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoints_path = os.path.join(script_dir, "../../checkpoints")
    tensorboard_log_path = os.path.join(script_dir, "../../train_logs")

    # Create custom enviroment
    env = CustomEnv(port=args.port)
    env = RoundActionByStepSizeWrapper(env, action_idx=-1)

    # Uncomment the next line to use action noise
    # Some Gaussian noise on acctions for safer sim-world transfer
    n_actions = env.action_space.shape[-1]
    sigma = 0.1 * np.ones(n_actions)
    sigma[-1] = 0  # No noise for the timestep action
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=sigma)

    model = SAC("MlpPolicy", env,
                learning_rate=0.0005,  # 0.0003 0.001
                learning_starts=100,
                batch_size=256,
                gamma=0.9999,
                train_freq=(1, "step"),
                gradient_steps=1,
                action_noise=action_noise,
                verbose=1,
                tensorboard_log=tensorboard_log_path)

    name_prefix = args.name
    print(
        f"Training with checkpoint name: {name_prefix}, results will be saved in: {checkpoints_path}")
    # Train the model
    callback_max_ep = StopTrainingOnMaxEpisodes(
        max_episodes=int(args.max_step), verbose=1)
    pb_callback = ProgressBarCallback()
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,  # save model every 50k steps
        save_path=checkpoints_path,
        name_prefix=name_prefix
    )
    replay_buffer_callback = SaveReplayBufferCallback(
        save_freq=250_000,
        save_path=checkpoints_path,
        name_prefix=name_prefix,
        verbose=1
    )
    callbacks = CallbackList(
        [pb_callback, callback_max_ep, checkpoint_callback, replay_buffer_callback])
    model.learn(int(args.max_step), callback=callbacks)

    # Save the resulting model
    model.save(name_prefix + "_final_model")

    env.close()


if __name__ == "__main__":
    main()
