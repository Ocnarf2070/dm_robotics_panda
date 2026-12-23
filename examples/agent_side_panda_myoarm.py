import os
import sys
import argparse
import dm_env
import numpy as np
import pandas as pd
import time
from dm_env import specs

from dm_robotics.panda import run_loop, utils
from dm_control.rl.control import Environment

from agent_side_base import *


sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")))
from rl_spin_decoupler.socketcomms.comms import BaseCommPoint
from rl_spin_decoupler.spindecoupler import AgentSide

class Agent(BaseAgent):
    """Agents are used to control a robot's actions given
    current observations and rewards. This agent communicates with
    a stable-baselines agent through sockets.
    This agent does not implement any RL logic, it just sends the
    actions received from the stable-baselines agent to the environment.
    It also receives observations from the environment and sends them
    to the stable-baselines agent.
    """

    def __init__(self, spec: specs.BoundedArray,
                 portbaselinespart: int,
                 time_step: float,
                 env: Environment,
                 joint_names: list) -> None:
        """Initializes the agent.
        """
        super().__init__(spec, portbaselinespart, time_step, env, joint_names)
        self.reset_time_lasted = env.physics.data.time
        self.array_obs=[]

    def step(self, timestep: dm_env.TimeStep) -> np.ndarray:
        """
        Provides robot actions every control timestep.
        This method is called by the environment at each control timestep.
        It calculates the trajectory to follow, the distance to the trajectory,
        the euclidean distance to the trajectory, and the follow vector.
        It also communicates with the stable-baselines agent to receive the action to be executed 
        by the robot and to send observations.
        It returns the action to be executed by the robot.
        The action is a numpy array with the same shape as the action specification of the environment.
        Args:
            timestep: The current timestep of the environment.
        Returns:
            action: The action to be executed by the robot.
        """
        # Get the current timestep observation
        if self.init:
            self.reset_time_lasted = self.env.physics.data.time
        time_t = np.abs(timestep.observation['time'][0] - self.reset_time_lasted)
        ef_position = [timestep.observation['panda_tcp_pose'][0],  # X
                       timestep.observation['panda_tcp_pose'][1],  # Y
                       timestep.observation['panda_tcp_pose'][2]]  # Z
        print("--"*30)

        print(
            f"\tStep Time: [{time_t:.2f}] | Last Action Time: [{self.time_state:.2f}]")

        # Calculate trajectory on first step and first step(reset and obtain action to do)
        if self.init:
            index_traj = (self.episode_cont // 100) % len(self.traj_dict)
            print(f"Current trajectory is [{self.traj_dict[index_traj]}]")
            self.calculate_trajectory(ef_position, self.traj_dict[index_traj])
            self.init = False
            self.timestep_action = 0
            self.__wait_for_RL(time_t)
            self.__wait_for_RL(time_t)

        else:
            ### COMMUNICATE WITH STABLE-BASELINES ###
            self.__do_action(timestep, time_t)
            if self._observation_sent: 
                self.__wait_for_RL(time_t)
                if self._waitingforrlcommands:
                    # If happened a reset
                    print('-'*30)
                    time_t = self.time_state
                    print(f"\tStep Time: [{time_t:.2f}] | Last Action Time: [{self.time_state:.2f}]")
                    self.__wait_for_RL(time_t)
        
        print("--"*30)
        return self.action

    def __wait_for_RL(self, time_t):
        whattodo = None
        start = time.perf_counter()
        while whattodo is None:
            whattodo = self.agent_side.readWhatToDo()
        end = time.perf_counter()
        print(f"Time waiting for RL data: {(end - start)*1000:.2f} ms")
        self._observation_sent=False
        if whattodo is not None:
            # Select the case
            if whattodo[0] == AgentSide.WhatToDo.REC_ACTION_SEND_OBS:
                sb_action = whattodo[1]
                lat = time_t - self.time_state
                # from now on, we are waiting to execute the action
                self._waitingforrlcommands = False
                self.agent_side.stepSendLastActDur(lat)
                action = np.array(
                    list(sb_action.values()), dtype=np.float32)
                self.timestep_action = action[-1]
                self.action = action[:-1]
                self.time_state = time_t
                print("**"*30)
                print(f"Received action: {sb_action}")
                print(f"After [{lat:.2f}] time")
                print(
                    f"Doing action for [{self.timestep_action:.2f}] seconds")
                print("**"*30)
            elif whattodo[0] == AgentSide.WhatToDo.RESET_SEND_OBS:
                print("\nRESETTING ENV TO START NEW EPISODE...\n")
                self.reset()
            elif whattodo[0] == AgentSide.WhatToDo.FINISH:
                # Finish training
                print("Experiment finished.")
                sys.exit()
            else:
                raise (ValueError("Unknown indicator data"))
        else:
            print("No data received from stable-baselines agent.")

    def __get_current_observations(self, timestep: dm_env.TimeStep, time_t):
        # Get the current timestep observation
        force = timestep.observation['panda_force']
        torque = timestep.observation['panda_torque']
        vel_ef = timestep.observation['panda_tcp_vel_world']
        ef_position = [timestep.observation['panda_tcp_pose'][0],  # X
                        timestep.observation['panda_tcp_pose'][1],  # Y
                        timestep.observation['panda_tcp_pose'][2]]  # Z
        # Calculate distance and follow vector
        dist, eu_dist = self.calculate_distances(time_t, ef_position)
        follow_vector = self.calculate_follow_vector()
        return force, torque, vel_ef, dist, eu_dist, follow_vector

    def __do_action(self, timestep: dm_env.TimeStep, time_t):
        print(f"Not waiting for RL commands...")
        print("Action applied:", self.action[:-1])
        force, torque, vel_ef, dist, eu_dist, follow_vector = self.__get_current_observations(timestep, time_t)
        self.array_obs.append([force, torque, vel_ef, dist, eu_dist, follow_vector])
        d_time = time_t - self.time_state
        if (np.round(d_time*10) >= np.round(self.timestep_action*10)):
            print(f"Sending step obs to Agent-Side...")
            self.__send_obs(d_time)
            
        else:
            to_terminate = self.check_status(force, torque)
            if to_terminate:
                print(f"Early sending step obs to Agent-Side due constrains...")
                self.__send_obs(d_time)

    def __send_obs(self, tau_actual):
        # Create observation dict
        tau_actual = np.round(tau_actual,1)
        self.array_obs = pd.DataFrame(self.array_obs, columns=['force', 'torque', 'vel_ef', 'dist', 'eu_dist', 'follow_vector'])
        obs, invalid_value = self.format_obs(
            self.array_obs['force'], self.array_obs['torque'], self.array_obs['vel_ef'], self.array_obs['dist'], self.array_obs['eu_dist'], self.array_obs['follow_vector'], tau_actual, self.timestep_action)
        if not invalid_value:
            # RL was waiting for this; no reward is actually needed here
            self.agent_side.stepSendObs(obs)
            self._waitingforrlcommands = True
            self._observation_sent = True
            print(f"Obs sent, now waiting for RL commands\n")
        self.array_obs = []

    def check_status(self, force, torque):
        force = np.clip((force/self.max_force_threshold), -1.0, 1.0)
        torque = np.clip((torque/self.max_torque_threshold), -1.0, 1.0)
        force_check = np.any(np.abs(force) >= (
            self.max_force_threshold/self.max_force_threshold))
        torque_check = np.any(np.abs(torque) >= (
            self.max_torque_threshold/self.max_torque_threshold))
        # print("Force limit surpased?", force_check)
        # print("Torque limit surpased?", torque_check)
        return force_check or torque_check

    def reset(self):
        """Reset the environment to start a new episode.
        This method is called by the environment when a new episode starts.
        It resets the episode counter, sets the waiting flag to True,
        resets the environment, recalculates the trajectory, and sends the observation to the agent side.
        It also calculates the distance to the trajectory, the euclidean distance, and the follow vector.
        """
        # Resetting some agent params 
        self.reset_agent()
        # Get the current timestep observation
        timestep = self.env.reset()
        self.reset_time_lasted = 0
        vel_ef = timestep.observation['panda_tcp_vel_world']
        stabilized = False if np.random.rand() < 0.5 else True
        #stabilized = False
        while stabilized and np.linalg.norm(vel_ef) > 0.02:
            print("Robot not stabilized")
            timestep = self.env.step(np.zeros(shape=self._spec.shape, dtype=self._spec.dtype))
            vel_ef = timestep.observation['panda_tcp_vel_world']
        self.reset_time_lasted = timestep.observation['time'][0]
        time_t = np.abs(timestep.observation['time'][0] - self.reset_time_lasted)
        force = timestep.observation['panda_force']
        torque = timestep.observation['panda_torque']
        ef_position = [timestep.observation['panda_tcp_pose'][0],  # X
                       timestep.observation['panda_tcp_pose'][1],  # Y
                       timestep.observation['panda_tcp_pose'][2]]  # Z
        # Recalculate trajectory
        index_traj = (self.episode_cont // 100) % len(self.traj_dict)
        print(f"Current trajectory is [{self.traj_dict[index_traj]}]")
        self.calculate_trajectory(ef_position, self.traj_dict[index_traj])
        # Calculate distance and follow vector
        dist, eu_dist = self.calculate_distances(time_t, ef_position)
        follow_vector = self.calculate_follow_vector()
        # reset time-state (for state machine)
        self.time_state = time_t

        # Create observation dict
        obs, invalid_value = self.format_obs(
            force, torque, vel_ef, dist, eu_dist, follow_vector, 0, 0)
        # Send observation dict
        self.agent_side.resetSendObs(obs)
        # The observation has been sent
        self._observation_sent=True
        print(f"Agent-Side:\tRESET obs send\n")
        print("--"*30)


if __name__ == '__main__':
    # Argument parsing.
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--port", type=int,
                        help="Sockets port communication")
    parser.add_argument("-m", "--max_step", type=int, default=1e11,
                        help="Maximum number of steps (default: 1e9)")

    args = parser.parse_args()

    if args.port is None:
        print("Error: Port number is required. Use -p or --port to specify the port.")
        sys.exit(1)

    # Build the Panda MyoArm environment.
    panda_env, joint_names = init_environment()

    with panda_env.build_task_environment() as env:
        # Print the full action, observation and reward specification
        utils.full_spec(env)
        # Initialize the agent
        agent = Agent(
            spec=env.action_spec(),
            portbaselinespart=args.port,
            time_step=0.1,
            env=env,
            joint_names=joint_names
        )
        # Run the environment and agent inside the GUI.
        # app = utils.ApplicationWithPlot(width=1440, height=860)
        # app.launch(env, policy=agent.step)
        run_loop.run(env, agent, [], max_steps=int(
            args.max_step), real_time=False)
        print("Experiment finished. Closing environment...")
