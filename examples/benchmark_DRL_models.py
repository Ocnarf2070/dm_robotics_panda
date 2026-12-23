import os
import sys
import argparse

import dm_env
import math
import numpy as np

from dm_env import specs

from dm_robotics.panda import run_loop, utils
from dm_control.rl.control import Environment

from stable_baselines3 import SAC, TD3


from agent_side_base import *


class Agent(BaseAgent):
    """Agents are used to control a robot's actions given
    current observations and rewards.
    """

    def __init__(self, spec: specs.BoundedArray,
                 model_path: str,
                 home_path: str,
                 selected_trajectory: str,
                 time_step: float,
                 env: Environment,
                 joint_names: list,
                 end_time: float,
                 rl_timestep_modifier: bool) -> None:
        # Initialize variables
        self._spec = spec
        self.time_state = 0.1
        self.env_reset = True
        self.init = True
        # Flag to indicate if the agent is waiting for RL commands
        self._waitingforrlcommands = True
        self.episode_cont = 0
        self.action = np.zeros(shape=self._spec.shape, dtype=self._spec.dtype)
        # Load trained model
        self.name_model = model_path.split("/")[-1].split(".zip")[0]
        self.model = SAC.load(model_path)
        self.rewrite = True
        self.home_path = home_path
        self.data_path = os.path.join(self.home_path, "data")
        self.points_traj = 5000
        self.selected_trajectory = selected_trajectory
        # Magnitude thresholds for normalization
        self.max_vel = 0.25
        self.max_force_threshold = 20
        self.max_torque_threshold = 55
        self.max_dist = 0.15
        self.step_time = time_step
        self.end_time = end_time
        self.last_action_step = 0
        self.rl_timestep_modifier = rl_timestep_modifier
        self.next_index = 0
        self.reset_time_lasted = 0
        self.limit_t_action = {'min': 0.1, 'max': 1.5}
        self.num_observation = self.model.observation_space.shape[0]
        print("[Agent] Nº of observations:",self.model.observation_space.shape[0])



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

        tau_norm = obs[19]

        rw_duration = 1.5  * tau_norm

        # Cost of requesting decisions frequently.

        rw_communication = 2.5 * 0.1 / max(self.timestep_action, 0.1)

        # Calculate total reward
        total_rw = rw_dist + rw_position_dir + rw_motion_dir + rw_duration - rw_lineal_vel - rw_angular_vel - rw_safety - rw_communication


        # SAC works better with normalization
        total_rw = np.clip(total_rw, -10.0, 10.0)

        # Calculate total reward
        total_rw = rw_dist + rw_position_dir + rw_motion_dir + rw_duration - rw_lineal_vel - rw_angular_vel - rw_safety - rw_communication


        # SAC works better with normalization
        total_rw = np.clip(total_rw, -10.0, 10.0)

        print(f"\n\nrw_dist={rw_dist:.2f}\n"
              f"rw_safety={-rw_safety:.2f}\n"
              f"rw_lineal_vel={-rw_lineal_vel:.2f}\n"
              f"rw_angular_vel={-rw_angular_vel:.2f}\n"
              f"rw_position_dir={rw_position_dir:.2f}\n"
              f"rw_motion_dir={rw_motion_dir:.2f}\n"
              f"rw_duration={rw_duration:.2f}\n"
              f"rw_communication={-rw_communication:.2f}\n")
        print(f"Generated Reward: [{total_rw:.2f}]")
        return total_rw

    def check_corner(self, follow_vectors_trajectory: np.ndarray) -> float:
        """
        Check if a corner is detected in the trajectory based on the follow vectors.
        Args:
            follow_vectors_trajectory (np.ndarray): The list of vectors that indicate the direction of the trajectory at each step.
        Returns:
            float: Returns normalized value indicating how steep the corner is, otherwise returns 0.
        """
        if follow_vectors_trajectory is None: return 0
        v = np.asarray(follow_vectors_trajectory, dtype=np.float64)
        norms = np.linalg.norm(v, axis=1)
        v = v[norms > 1e-8]
        if len(v) < 2:
            return 0.0

        v=v/np.linalg.norm(v,axis=1,keepdims=True)
        corner_value = np.linalg.norm(v[-1] - v[0])

        return np.clip(corner_value/2.0, 0.0, 1.0)

    def step(self, timestep: dm_env.TimeStep) -> np.ndarray:
        """
        Provides robot actions every control timestep. 
        To infer the action, it uses the trained DRL model
        and the current observations of the environment.
        Args:
            timestep: The current timestep of the environment.
        Returns:
            self.action: The action to be performed by the robot.
        """
        vel_ef = timestep.observation['panda_tcp_vel_world']
        if (timestep.first() or self.env_reset) and np.linalg.norm(vel_ef) > 0.02:
                print("--"*30)
                print("Robot not stabilized")
                return np.zeros(shape=self._spec.shape, dtype=self._spec.dtype)
        if self.init:
            self.reset_time_lasted = timestep.observation['time'][0]
        time_t = np.abs(timestep.observation['time'][0] - self.reset_time_lasted)
        force = timestep.observation['panda_force']
        torque = timestep.observation['panda_torque']
        ef_position = [timestep.observation['panda_tcp_pose'][0],  # X
                       timestep.observation['panda_tcp_pose'][1],  # Y
                       timestep.observation['panda_tcp_pose'][2]]  # Z
        print("--"*30)
        print(f"Time [{time_t}]")
        print("Previous action:",
              timestep.observation['panda_twist_previous_action'])
        # Force and torque in local coordinates
        force_local = np.array(
            timestep.observation['panda_force'])  # [fx, fy, fz]
        torque_local = np.array(timestep.observation['panda_torque'])
        # Rotation matrix from local to base frame coordinates
        rmat = timestep.observation['panda_tcp_rmat']
        rotation_matrix = np.array(rmat).reshape(3, 3)
        # print(f"panda_tcp_rmat: {timestep.observation['panda_tcp_rmat']}")
        # Transform force and torque to base frame coordinates
        force_base = rotation_matrix @ force_local
        torque_base = rotation_matrix @ torque_local
        # Transform to world coordinates by permuting the X and Y axes
        force_world = np.array([force_base[1], force_base[0], force_base[2]])
        torque_world = np.array(
            [torque_base[1], torque_base[0], torque_base[2]])
        # Calculate trajectory on first step:
        if self.init:
            self.env_reset = False
            # square // triangle // circle // pentagon
            self.calculate_trajectory(ef_position, self.selected_trajectory)
            self.save_data(os.path.join(
                self.data_path, "panda_ideal_traj_model.csv"), self.trajectory, 'w')
            self.timestep_action = 0
            print(ef_position, self.trajectory[0])
        dist, eu_dist = self.calculate_distances(time_t, ef_position)
        follow_vector = self.calculate_follow_vector()
        print("follow vector", follow_vector)
        ### INFERENCE ###
        obs, invalid_value = self.format_obs(
            force, torque, vel_ef, dist, eu_dist, follow_vector, time_t - self.last_action_step, self.timestep_action)
        corner_value = self.check_corner(obs.get('follow_vectors_trajectory'))
        print("Observation obtained:", obs)
        obs_array = np.array(list(obs.values()), dtype=np.float32)
        reward = self.calculate_reward(obs_array)
        flag_act = False
        d_t = int(np.round((time_t - self.last_action_step)*10))
        t_a = int(np.round(self.timestep_action*10))
        act = np.zeros(shape=self._spec.shape, dtype=self._spec.dtype)
        if self.init or d_t >= t_a:
            if corner_value != 0.0:
                print(f"Corner detected with value: {corner_value:.2f}")
            print(
                f"Generating action after [{time_t - self.last_action_step:.2f}] seconds")
            self.last_action_step = time_t
            self.init = False
            # Predict action using the trained model
            self.action = np.zeros(
                shape=self._spec.shape, dtype=self._spec.dtype)
            act, _states = self.model.predict(obs_array[:self.num_observation], deterministic=True)
            self.action[0:7] = act
            self.action[-1] = 0.0
            self.timestep_action = act[-1] if not self.rl_timestep_modifier else np.round(act[-1],1)
            print(f"Doing action {act[:-1]} for :", self.timestep_action)
            flag_act = True

        # Save data
        mode = 'a'
        if self.rewrite:  # reset files at first iteration
            mode = 'w'
            self.rewrite = False
        self.save_data(os.path.join(self.data_path, f"panda_traj_{self.name_model}_ts_{self.step_time}.csv"), [
                       ef_position[0], ef_position[1], ef_position[2], time_t, flag_act, act[-1], self.timestep_action, corner_value], mode)
        self.save_data(os.path.join(
            self.data_path, f"panda_forces_{self.name_model}_ts_{self.step_time}.csv"), timestep.observation['panda_force'], mode)
        self.save_data(os.path.join(
            self.data_path, f"panda_torques_{self.name_model}_ts_{self.step_time}.csv"), timestep.observation['panda_torque'], mode)
        self.save_data(os.path.join(
            self.data_path, f"panda_joint_torques_{self.name_model}_ts_{self.step_time}.csv"), timestep.observation['panda_joint_torques'], mode)
        self.save_data(os.path.join(
            self.data_path, f"panda_vel_ef_{self.name_model}_ts_{self.step_time}.csv"), timestep.observation['panda_tcp_vel_world'], mode)
        self.save_data(os.path.join(
            self.data_path, f"panda_forces_{self.name_model}_world_ts_{self.step_time}.csv"), force_world, mode)
        self.save_data(os.path.join(
            self.data_path, f"panda_torques_{self.name_model}_world_ts_{self.step_time}.csv"), torque_world, mode)
        self.save_data(os.path.join(
            self.data_path, f"panda_reward_{self.name_model}_ts_{self.step_time}.csv"), [reward], mode)
        if not self.selected_trajectory in ["ah-circle", "h-circle"]:
            self.save_data(os.path.join(
                self.data_path, f"panda_indexes_{self.name_model}_ts_{self.step_time}.csv"), [np.array(ef_position),
                                                                                            self.actual_index, self.trajectory[self.actual_index],
                                                                                            self.next_index, self.trajectory[self.next_index],
                                                                                            self.n_index, self.trajectory[self.n_index]], mode)

        if time_t >= self.end_time:
            print(f"--- Episode completed ---")
            self.reset_time_lasted=0
            self.env_reset=True
            self.init=True
            sys.exit(0)

        return self.action

    def reset(self):
        print("reset")


if __name__ == '__main__':
    # Argument parsing.
    parser = argparse.ArgumentParser(description="Trained model for inference")
    parser.add_argument("-m", "--model", type=str,
                        help="name of the .zip file resulting from training")
    parser.add_argument("-t", "--trajectory", type=str, default="h-square",
                        help="type of trajectory to follow: ah-square, h-square, ah-triangle, h-triangle, ah-circle, h-circle")
    parser.add_argument("-e", "--end_time", type=float,
                        default=30, help="time step that ends agent loop")
    parser.add_argument("--no_gui", action="store_true",
                        help="Disables GUI, it will just show the terminal", required=False)
    parser.add_argument("--round_time", action="store_true",
                        help="Rounds the time step to the nearest time step", required=False)

    args = parser.parse_args()

    # Build the Panda MyoArm environment.
    panda_env, joint_names = init_environment()

    # Get python script path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    print(script_dir)
    model_path = os.path.join(script_dir, "..", "..",
                              "checkpoints", args.model)
    home_path = os.path.join(script_dir, "..", "..")
    with panda_env.build_task_environment() as env:
        # Print the full action, observation and reward specification
        utils.full_spec(env)
        # Initialize the agent
        agent = Agent(spec=env.action_spec(),
                      model_path=model_path,
                      home_path=home_path,
                      selected_trajectory=args.trajectory,
                      time_step=0.1,
                      env=env,
                      joint_names=joint_names,
                      end_time=args.end_time,
                      rl_timestep_modifier=args.round_time)
        # Run the environment and agent inside the GUI.
        if not args.no_gui:
            app = utils.ApplicationWithPlot(width=1440, height=860)
            app.launch(env, policy=agent.step)
        else:
            print("Running without GUI...")
            run_loop.run(env, agent, [], max_steps=1e10, real_time=False)
