import os
import sys
import argparse
import random
from abc import ABC, abstractmethod
import csv
import dm_env
import numpy as np
import time
from dm_control import composer, mjcf
from dm_env import specs

from scipy.spatial import KDTree

from dm_robotics.panda import environment, arm_constants
from dm_robotics.panda import parameters as params
from dm_robotics.panda import run_loop, utils
from dm_robotics.moma import entity_initializer, prop
from dm_control.composer.variation import distributions, rotations
from dm_control.rl.control import Environment
from dm_robotics.agentflow import spec_utils
from dm_robotics.geometry import pose_distribution
from dm_control.composer import Entity


sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")))
from rl_spin_decoupler.spindecoupler import AgentSide
from rl_spin_decoupler.socketcomms.comms import BaseCommPoint

class MyoArm(Entity):
    """An entity class that wraps an MJCF model without any additional logic."""

    def _build(self, xml_path):
        self._mjcf_model = mjcf.from_path(xml_path)

    @property
    def mjcf_model(self):
        """Returns the MJCF model associated with this entity."""
        return self._mjcf_model


class BaseAgent(ABC):
    """Agents are used to control a robot's actions given
    current observations and rewards. This agent communicates with
    a stable-baselines agent through sockets.
    This agent does not implement any RL logic, it just sends the
    actions received from the stable-baselines agent to the environment.
    It also receives observations from the environment and sends them
    to the stable-baselines agent.
    This class serves as a base class for specific agent implementations.
    step() and reset() methods must be implemented by child classes.
    """

    def __init__(self, spec: specs.BoundedArray,
                 portbaselinespart: int,
                 time_step: float,
                 env: Environment,
                 joint_names: list) -> None:
        self._spec = spec
        # Initialize variables
        self.time_state = 0.0
        self.init = True
        # Flag to indicate if the agent is waiting for RL commands
        self._waitingforrlcommands = True
        # Flag to indicate if the agent has delivered the observation to execute next action
        self._observation_sent = False
        # Time in seconds that the agent will wait before receiving the next action
        self.step_time = time_step
        # Type of trajectory to follow
        self.traj_dict = ["ah-square", "ah-circle",
                          "h-square", "h-triangle", "h-circle"]
        # self.traj_dict = ["ah-square"]
        self.episode_cont = 0
        self.action = np.zeros(shape=self._spec.shape, dtype=self._spec.dtype)
        # Create an instance of the communication object and start communication
        self.agent_side = AgentSide(BaseCommPoint.get_ip(), portbaselinespart)
        self.points_traj = 5000
        # Magnitude thresholds for normalization
        self.max_vel = 0.25
        self.max_force_threshold = 25
        self.max_torque_threshold = 55
        self.max_dist = 0.075
        # Environment and joint names
        self.env = env
        self.joint_names = joint_names
        self.next_index = 0
        self.limit_t_action = {'min': 0.1, 'max': 1.5}

    def calculate_trajectory(self, ef_position, uc="h-square"):
        """
        Calculate the trajectory to follow based on the end effector position and the trajectory type.
        The trajectory is calculated in a 3D space, with the Z axis being the vertical axis.
        The trajectory is calculated in a way that the end effector will follow the trajectory
        with a constant velocity.
        Args:
            ef_position: The end effector position in the form of a list [x, y, z].
            uc: The trajectory type to follow. It can be "ah-square", "h-square", "ah-triangle", "h-triangle", "h-circle".
        """
        state = 1
        cont = 1
        cycles = 30
        self.__cycles = cycles
        self.__uc = uc
        posX = ef_position[0]
        posY = ef_position[1]
        posZ = ef_position[2]  # + random.uniform(-0.1, 0.1)
        constant_vel = 0.05  # + random.uniform(-0.01, 0.01)
        incT = 0.1
        n_points = self.points_traj
        self.trajectory = np.zeros((n_points, 3), dtype=np.float32)
        self.trajectory[0] = [posX, posY, posZ]
        print(
            f"Computing trajectory {uc} with constant velocity: {constant_vel:.3f} at [{posX:.2f}, {posY:.2f}, {posZ:.2f}]")
        #######################################################
        if uc == "ah-square":
            for step in range(1, n_points):  # Ideal square trajectory
                if state == 0:  # Move through Z axis
                    posZ += incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 1
                        cont = 0
                elif state == 1:  # Move through X axis
                    posX += -incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 2
                        cont = 0
                elif state == 2:  # Move through Y axis
                    posY += incT * (-1*constant_vel)
                    cont += 1
                    if cont >= cycles:
                        state = 3
                        cont = 0
                elif state == 3:  # Move through X axis
                    posX += incT * (constant_vel)
                    cont += 1
                    if cont >= cycles:
                        state = 4
                        cont = 0
                elif state == 4:  # Move through Y axis
                    posY += incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 1
                        cont = 0
                self.trajectory[step] = [posX, posY, posZ]
        #######################################################
        elif uc == "h-square":
            for step in range(1, n_points):  # Ideal square trajectory
                if state == 0:  # Move through Z axis
                    posZ += -incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 1
                        cont = 0
                elif state == 1:  # Move through X axis
                    posX += incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 2
                        cont = 0
                elif state == 2:  # Move through Y axis
                    posY += incT * (-1*constant_vel)
                    cont += 1
                    if cont >= cycles:
                        state = 3
                        cont = 0
                elif state == 3:  # Move through X axis
                    posX += -incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 4
                        cont = 0
                elif state == 4:  # Move through Y axis
                    posY += incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 1
                        cont = 0
                self.trajectory[step] = [posX, posY, posZ]
        #######################################################
        elif uc == "ah-triangle":
            for step in range(1, n_points):  # Ideal square trajectory
                if state == 0:  # Move through Z axis
                    posZ += incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 1
                        cont = 0
                elif state == 1:  # Move through X axis
                    posX += -incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 2
                        cont = 0
                elif state == 2:  # Move through Y axis
                    posY += incT * (-1*constant_vel)
                    posX += incT * (0.5*constant_vel)
                    cont += 1
                    if cont >= cycles:
                        state = 3
                        cont = 0
                elif state == 3:  # Move through X axis
                    posY += incT * constant_vel
                    posX += incT * (0.5*constant_vel)
                    cont += 1
                    if cont >= cycles:
                        state = 1
                        cont = 0
                self.trajectory[step] = [posX, posY, posZ]
        #######################################################
        elif uc == "h-triangle":
            for step in range(1, n_points):  # Ideal square trajectory
                if state == 0:  # Move through Z axis
                    posZ += incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 1
                        cont = 0
                elif state == 1:  # Move through X axis
                    posX += incT * constant_vel
                    cont += 1
                    if cont >= cycles:
                        state = 2
                        cont = 0
                elif state == 2:  # Move through Y axis
                    posY += incT * (-1*constant_vel)
                    posX += -incT * (0.5*constant_vel)
                    cont += 1
                    if cont >= cycles:
                        state = 3
                        cont = 0
                elif state == 3:  # Move through X axis
                    posY += incT * constant_vel
                    posX += -incT * (0.5*constant_vel)
                    cont += 1
                    if cont >= cycles:
                        state = 1
                        cont = 0
                self.trajectory[step] = [posX, posY, posZ]
        #######################################################
        elif uc == "h-circle":
            r = 0.07
            self.trajectory = []
            # Uniformely distributed angles
            thetas = np.linspace(-np.pi/2, 1.5*np.pi, 120)  # h

            laps = n_points // 120
            if (n_points % 120) != 0:
                laps += 1
            for i in range(laps):
                # Circular coordinates on XY plane
                x = posX + r * np.cos(thetas)
                y = posY - r * np.sin(thetas) - r
                z = np.full_like(x, posZ)  # Z constant

                lap_traj = np.stack((x, y, z), axis=1)
                self.trajectory.append(lap_traj)

            self.trajectory = np.vstack(self.trajectory)
        #######################################################
        elif uc == "ah-circle":
            r = 0.07
            self.trajectory = []
            # Uniformely distributed angles
            thetas = np.linspace(-np.pi/2, (-5/2)*np.pi, 120)  # ah

            laps = n_points // 120
            if (n_points % 120) != 0:
                laps += 1
            for i in range(laps):
                # Circular coordinates on XY plane
                x = posX + r * np.cos(thetas)
                y = posY - r * np.sin(thetas) - r
                z = np.full_like(x, posZ)  # Z constant

                lap_traj = np.stack((x, y, z), axis=1)
                self.trajectory.append(lap_traj)

            self.trajectory = np.vstack(self.trajectory)
        #######################################################
        elif uc == "ah-pentagon":
            # Pentagon parameters
            r = 0.07  # Circumscribed circle radius
            num_sides = 5
            points_per_side = 24  # 120 total points / 5 sides
            self.__cycles = points_per_side

            total_vertices = []
            center_x, center_y = posX, posY - r

            # Calculate the vertices of the pentagon (top vertex at 12 o'clock)
            for i in range(num_sides):
                angle = 2 * np.pi * i / num_sides + np.pi / 2  # top vertex
                x = center_x + r * np.cos(angle)
                y = center_y + r * np.sin(angle)
                total_vertices.append((x, y))
            total_vertices.append(total_vertices[0])  # close the figure
            # Create the trajectory with 24 points per side
            trajectory = []
            laps = n_points // 120
            if (n_points % 120) != 0:
                laps += 1
            for i in range(laps):
                for i in range(num_sides):
                    start = np.array(total_vertices[i])
                    end = np.array(total_vertices[i + 1])
                    for t in np.linspace(0, 1, points_per_side, endpoint=False):
                        point = (1 - t) * start + t * end
                        trajectory.append([point[0], point[1], posZ])

            self.trajectory = np.array(trajectory, dtype=np.float32)
        #######################################################
        elif uc == "h-pentagon":
            # Pentagon parameters
            r = 0.07  # Circumscribed circle radius
            num_sides = 5
            points_per_side = 24  # 120 total points / 5 sides
            self.__cycles = points_per_side
            total_vertices = []
            center_x, center_y = posX, posY - r

            # Calculate the vertices of the pentagon (top vertex at 12 o'clock)
            for i in range(num_sides):
                angle = -2 * np.pi * i / num_sides + np.pi / 2  # top vertex
                x = center_x + r * np.cos(angle)
                y = center_y + r * np.sin(angle)
                total_vertices.append((x, y))
            total_vertices.append(total_vertices[0])  # close the figure
            # Create the trajectory with 24 points per side
            trajectory = []
            laps = n_points // 120
            if (n_points % 120) != 0:
                laps += 1
            for i in range(laps):
                for i in range(num_sides):
                    start = np.array(total_vertices[i])
                    end = np.array(total_vertices[i + 1])
                    for t in np.linspace(0, 1, points_per_side, endpoint=False):
                        point = (1 - t) * start + t * end
                        trajectory.append([point[0], point[1], posZ])

            self.trajectory = np.array(trajectory, dtype=np.float32)
        else:
            print("\n\tERROR DURING TRAJECTORY CALCULATION!!!\n")

        self.__KDtree = KDTree(self.trajectory)

    def format_obs(self, force, torque, vel_ef, dist, eu_dist, follow_vector, tau_actual, tau_expected):
        """
        Observation space is conformed by:
        - force: End effector measured force (axis X,Y,Z).
        - torque: End effector measured torque (axis X,Y,Z).
        - ef_vel: End effector measured Cartesian velocity (axis X,Y,Z, roll, pitch, yaw).
        - dist: Distance between end effector position and ideal trajectory position.
        - eu_dist: euclidean distance between end effector position and ideal trajectory position.
        - follow_vector: Vector that indicates the direction of the trajectory at the current step.
        Args:
            force: End effector measured force (axis X,Y,Z).
            torque: End effector measured torque (axis X,Y,Z).
            vel_ef: End effector measured Cartesian velocity (axis X,Y,Z, roll, pitch, yaw).
            dist: Distance between end effector position and ideal trajectory position.
            eu_dist: Euclidean distance between end effector position and ideal trajectory position.
            follow_vector: Vector that indicates the direction of the trajectory at the current step.
            tau_actual: Time consumed by the action.
            tau_expectd: Time that the action should have done.
        Returns:
            obs: Observation dictionary with the normalized values.
            invalid_value: Boolean indicating if there is an invalid value in the observation.
        """

        # Normalize values
        force = np.atleast_2d(np.clip(np.stack(force/self.max_force_threshold), -1.0, 1.0))
        torque = np.atleast_2d(np.clip(np.stack(torque/self.max_torque_threshold), -1.0, 1.0))
        vel_ef = np.atleast_2d(np.clip(np.stack(vel_ef/self.max_vel), -1.0, 1.0))
        dist = np.atleast_2d(np.clip(np.stack(dist/self.max_dist), -1.0, 1.0))
        follow_vector = np.atleast_2d(np.stack(follow_vector))

        if not isinstance(eu_dist, (np.float32, np.float64)):
            eu_dist = eu_dist.values.flatten()
            eu_dist = np.clip(eu_dist/self.max_dist, -1.0, 1.0)
        else:
            eu_dist = np.clip(eu_dist/self.max_dist, -1.0, 1.0)
        tau_norm = np.clip(((tau_actual - self.limit_t_action['min'])/(self.limit_t_action['max'] - self.limit_t_action['min'])), 0.0, 1.0)
        tau_completion_ratio = np.clip((tau_actual/tau_expected), 0.0, 1.0) if tau_expected > 0 else 0.0
        # Create observation dict
        obs = {'F_wristX': force[:,0],
               'F_wristY': force[:,1],
               'F_wristZ': force[:,2],
               'T_wristX': torque[:,0],
               'T_wristY': torque[:,1],
               'T_wristZ': torque[:,2],
               'Vx': vel_ef[:,0],
               'Vy': vel_ef[:,1],
               'Vz': vel_ef[:,2],
               'roll': vel_ef[:,3],
               'pitch': vel_ef[:,4],
               'yaw': vel_ef[:,5],
               'X_dif': dist[:,0],
               'Y_dif': dist[:,1],
               'Z_dif': dist[:,2],
               'euclidean_dist': eu_dist,
               'X_follow_vector': follow_vector[:,0],  # Already normalized
               'Y_follow_vector': follow_vector[:,1],
               'Z_follow_vector': follow_vector[:,2],
               'tau_norm': tau_norm,
               'tau_completion_ratio': tau_completion_ratio
               #'follow_vectors_trajectory': self.__list_trajectory_vectors()
               }
        # Check Inf or NaN posible values
        invalid_value = False
        for key, value in obs.items():
            if not self.__is_finite(value):
                print(f"Invalid observation: {key} = {value}")
        return obs, invalid_value


    def __is_finite(self,value):
        if isinstance(value, dict): return all(self.__is_finite(v) for v in value.values())
        if isinstance(value, (list, tuple)): return all(self.__is_finite(v) for v in value)
        if isinstance(value, np.ndarray):
            if value.dtype == object: return all(self.__is_finite(v) for v in value.flat)
            return bool(np.isfinite(value).all())
        try:
            return bool(np.isfinite(float(value)))
        except (TypeError, ValueError, OverflowError):
            return False

    def save_data(self, file_name, data, mode):
        """Save data to a CSV file.
        Args:
            file_name: The name of the file to save the data.
            data: The data to save in the file.
            mode: The mode to open the file. It can be 'w' for write or 'a' for append.
        """
        with open(file_name, mode=mode, newline="") as file:
            writer = csv.writer(file)
            writer.writerow(data)

    def __list_trajectory_vectors(self):
        """List the trajectory vectors that indicate the direction of the trajectory at each step.
        Returns:
            follow_vectors_trajectory: The list of vectors that indicate the direction of the trajectory at each step.
        """
        follow_vectors_trajectory = []
        for i in range(max(self.__cycles//5,3)):
            idx = (i+self.actual_index) % self.points_traj
            current_ideal_position = self.trajectory[idx]
            next_ideal_position = self.trajectory[(idx+1) % self.points_traj]
            follow_vector= next_ideal_position - current_ideal_position
            follow_vector= follow_vector / np.linalg.norm(follow_vector)
            follow_vectors_trajectory.append(follow_vector)
        return follow_vectors_trajectory

    def __near_index(self, targer_position):
        actual_distance, _ = self.__KDtree.query(targer_position)
        nearest_index = self.__KDtree.query_ball_point(
            targer_position, r=actual_distance + 1e-12)
        i = 1
        while not nearest_index:
            i = i * 10
            nearest_index = self.__KDtree.query_ball_point(
                targer_position, r=actual_distance + 1e-12 * i)
        difference_array = np.absolute(np.array(nearest_index)-self.next_index)
        nearest_index = nearest_index[difference_array.argmin()]
        self.n_index = nearest_index
        return nearest_index

    def __get_position(self, step, ef_position):
        self.actual_index = self.next_index
        if not self.__uc in ["ah-circle", "h-circle"]:
            print("[Base] prev:", self.actual_index)
            self.next_index = (self.next_index+1) % self.points_traj
            near_index = self.__near_index(ef_position)
            if self.next_index < near_index and abs(near_index - self.next_index) <= self.__cycles:
                self.actual_index = near_index
                self.next_index = (near_index+1) % self.points_traj
            print("[Base] post:", self.actual_index)
        else:
            # Timestep advance 0.1 at a time, to get index is mandatory multiply the timestep by 10
            self.next_index = int((np.round(step*10)+1) % self.points_traj)

    def calculate_distances(self, step, ef_position):
        """Calculate the distance and the euclidean distance between the end effector position and the ideal trajectory position.
        Args:
            step: The current step in the trajectory.
            ef_position: The end effector position in the form of a list [x, y, z].
        Returns:
            dist: The distance between the end effector position and the ideal trajectory position.            
            eud: The euclidean distance between the end effector position and the ideal trajectory position.
        """
        self.__get_position(step, ef_position)
        return self.__calculate_dist(ef_position), self.__calculate_eu_dist(ef_position)


    def __calculate_dist(self, ef_position):
        """Calculate the distance between the end effector position and the ideal trajectory position.
        Args:
            ef_position: The end effector position in the form of a list [x, y, z].
        Returns:
            dist: The distance between the end effector position and the ideal trajectory position.
        """
        ideal_position = self.trajectory[self.actual_index]
        # Calculate distance
        dist = ideal_position - ef_position
        return dist

    def __calculate_eu_dist(self, ef_position):
        """Calculate the euclidean distance between the end effector position and the ideal trajectory position.
        Args:
            ef_position: The end effector position in the form of a list [x, y, z].
        Returns:
            eud: The euclidean distance between the end effector position and the ideal trajectory position.
        """
        ideal_position = self.trajectory[self.actual_index]
        # Calculate euclidean distance
        eud = np.linalg.norm(ideal_position - ef_position)
        return eud

    def calculate_follow_vector(self):
        """Calculate the follow vector that indicates the direction of the trajectory at the current step.
        Returns:
            follow_vector: The vector that indicates the direction of the trajectory at the current step.
        """
        print(f"Current index [{self.actual_index}]")
        print(f"Indexes of follow vector: [{self.actual_index}] => [{self.next_index}]")
        print(f"Next index [{self.next_index}]")
        current_ideal_position = self.trajectory[self.actual_index]
        next_ideal_position = self.trajectory[self.next_index]
        follow_vector= next_ideal_position - current_ideal_position
        follow_vector= follow_vector / np.linalg.norm(follow_vector)

        return follow_vector

    def reset_agent(self):
        # Reset the episode counter and waiting flag
        self.episode_cont += 1
        self._waitingforrlcommands = True
        # reset index counter
        self.actual_index=0
        self.next_index=0

    @ abstractmethod
    def step(self, timestep: dm_env.TimeStep) -> np.ndarray:
        """
        Provides robot actions every control timestep.
        This method is called by the environment at each control timestep.
        It communicates with the stable-baselines agent to receive the action to be executed
        by the robot and to send observations.
        It returns the action to be executed by the robot.
        The action is a numpy array with the same shape as the action specification of the environment.
        Args:
            timestep: The current timestep of the environment.
        Returns:
            action: The action to be executed by the robot.
        """
        # to be implemented by the child class
        pass

    def reset(self):
        """Reset the environment to start a new episode.
        This method is called by the environment when a new episode starts.
        """
        # to be implemented by the child class
        pass


def init_environment() -> tuple[Environment, list]:
    """Initialize the simulation environment.
    Returns:
        env: The initialized environment.
        joint_names: The list of joint names of the robot in the environment.
    """
    # Load environment from an MJCF file.
    # Get python script path
    script_dir= os.path.dirname(os.path.abspath(__file__))
    print(script_dir)
    # Form absolute path to the XML file
    XML_ARENA_PATH= os.path.join(
        script_dir, "../../models/myo_sim/arm/myoPandaEnv.xml")
    print(XML_ARENA_PATH)
    arena= composer.Arena(xml_path=XML_ARENA_PATH)

    # Buscar posición del efector final
    robot_param= params.RobotParams(name='panda',
                                     pose = (0.0, 0.04, 0.66,
                                             0.0, 0.0, np.pi/2),
                                     actuation = arm_constants.Actuation.CARTESIAN_VELOCITY)
    panda_env= environment.PandaEnvironment(robot_param, arena=arena)

    # to set the end-effector pose from the distribution above.
    pose0= pose_distribution.ConstantPoseDistribution(
        np.array([0.0, 0.44, 1.05, np.pi, 0.0, np.pi/2]))
    initialize_arm= entity_initializer.PoseInitializer(
        panda_env.robots[robot_param.name].position_gripper,
        pose_sampler = pose0.sample_pose)
    panda_env.add_entity_initializers([
        initialize_arm])

    # Form absolute path to the XML file
    XML_ARM_PATH= os.path.join(
        script_dir, "../../models/myo_sim/arm/myoarmPanda.xml")

    myoarm= MyoArm(xml_path=XML_ARM_PATH)
    panda_env._arena.attach(myoarm)

    # Print the MJCF model of the environment
    # This piece of code is only used to print the MJCF model of the environment to the console.
    bodies= panda_env._arena.mjcf_model.worldbody.find_all('body')
    wrist= None
    ee= None
    for i, body in enumerate(bodies):
        if hasattr(body, "name") and body.name == "panda_hand":
            ee= body
            print(f"[{ee.name}] was found")
            break
    for i, body in enumerate(bodies):
        if hasattr(body, "name") and body.name == "scaphoid":
            wrist= body
            print(f"[{wrist.name}] was found")
            break
    if ee == None or wrist == None:
        print("Error finding wrist or end effector !!")
        exit()

    # Add a weld constraint to the end-effector and the wrist
    # This will make the wrist follow the end-effector position and orientation
    equality_constraint= panda_env._arena.mjcf_model.equality.add(
        'weld',
        body1 = ee,
        body2 = wrist,
        relpose = [0.025, 0.0, 0.115,  # Position of the wrist relative to the end-effector
                 0.0, 0.87, -0.50, 0.0],  # Orientation of the wrist relative to the end-effector (180º,0º,60º)
    )

    # Obtain joint names of the resulting enviroment
    jnts= panda_env._arena.mjcf_model.worldbody.find_all('joint')
    joint_names= []
    for i, jnt in enumerate(jnts):
        if hasattr(jnt, "name"):
            print(f"joint[{i}] : {jnt.name}")
            joint_names.append(jnt.name)

    return panda_env, joint_names
