"""
Traffic network simulator w/ defined sumo files
@author: Tianshu Chu
"""
import logging
import os

import numpy as np
import pandas as pd
import subprocess
from sumolib import checkBinary
import time
import traci
import xml.etree.cElementTree as ET

DEFAULT_PORT = 8000
SEC_IN_MS = 1000#SEC_IN_MS：表示 1 秒等于 1000 毫秒，便于时间单位的转换。

# hard code real-net reward norm
REALNET_REWARD_NORM = 20#奖励归一化值，通常用于归一化实际路网的奖励信号，以稳定模型训练。
#定义信号灯相位集
class PhaseSet:
    def __init__(self, phases):
        self.num_phase = len(phases)# 相位总数
        self.num_lane = len(phases[0])# 每个相位对应的车道数
        self.phases = phases
        # self._init_phase_set()

    @staticmethod
    #获取特定相位（红灯）的车道
    def _get_phase_lanes(phase, signal='r'):
        phase_lanes = []
        for i, l in enumerate(phase):
            if l == signal:
                phase_lanes.append(i)
        return phase_lanes
    #初始化每个相位的红灯车道列表or绿灯。
    def _init_phase_set(self):
        self.red_lanes = []
        # self.green_lanes = []
        for phase in self.phases:
            self.red_lanes.append(self._get_phase_lanes(phase))
            # self.green_lanes.append(self._get_phase_lanes(phase, signal='G'))

#管理多个 PhaseSet
class PhaseMap:
    def __init__(self):
        self.phases = {}# 初始化一个空字典，存储各路口的相位信息

    #获取指定路口的相位配置（获取指定路口 (phase_id) 的第 action 个相位。）
    def get_phase(self, phase_id, action):
        # phase_type is either green or yellow
        return self.phases[phase_id].phases[int(action)]
    #返回指定路口的总相位数。
    def get_phase_num(self, phase_id):
        return self.phases[phase_id].num_phase
    #获取指定路口的车道数
    def get_lane_num(self, phase_id):
        # the lane number is link number
        return self.phases[phase_id].num_lane
    #获取指定路口指定相位下的红灯车道
    def get_red_lanes(self, phase_id, action):
        # the lane number is link number
        return self.phases[phase_id].red_lanes[int(action)]

#定义交通路口节点
class Node:
    def __init__(self, name, neighbor=[], control=False):
        self.control = control # disabled
        # self.edges_in = []  # for reward
        self.lanes_in = []# 输入车道列表
        self.ilds_in = [] # for state# 输入车道对应的检测器列表（用于状态监测）？
        self.fingerprint = [] # local policy# 本地策略的指纹（在强化学习中可用于多智能体的去中心化训练）
        self.name = name# 路口的名称
        self.neighbor = neighbor# 邻近路口的名称
        self.num_state = 0 # wave and wait should have the same dim# 状态维度（波动和等待的维度）
        self.num_fingerprint = 0## 策略指纹维度
        self.wave_state = [] # local state
        self.wait_state = [] # local state
        # self.waits = [] 
        self.phase_id = -1# 当前相位的索引
        self.n_a = 0# 可选动作数
        self.prev_action = -1# 上一个动作

        # 新增方向感知属性
        self.lanes_out = {}  # 出站车道映射 {邻居节点: [车道列表]}



class TrafficSimulator:
    def __init__(self, config, output_path, is_record, record_stats, port=0):
        #基本配置参数
        self.name = config.get('scenario')#仿真场景的名称，可能用于加载特定的 SUMO 文件。
        self.seed = config.getint('seed')
        self.control_interval_sec = config.getint('control_interval_sec')#控制周期（即信号灯相位切换的时间间隔）
        self.yellow_interval_sec = config.getint('yellow_interval_sec')#黄灯的持续时间
        self.episode_length_sec = config.getint('episode_length_sec')#每个仿真周期（Episode）的总时长，单位为秒
        self.T = np.ceil(self.episode_length_sec / self.control_interval_sec)#仿真周期内的控制步数（向上取整），即每个 Episode 中的决策次数
        self.port = DEFAULT_PORT + port
        self.sim_thread = port
        self.obj = config.get('objective')#目标函数，可能是流量优化、等待时间最小化、污染物排放最小化等。
        self.data_path = config.get('data_path')
        self.agent = config.get('agent')
        #self.coop_gamma = config.getfloat('coop_gamma')#合作因子，通常用于 MARL（多智能体强化学习）中的合作策略，表示邻近路口之间的奖励折扣因子。
        #self.coop_gamma = 0
        self.cur_episode = 0#记录当前进行到的 Episode 号，便于跟踪训练进度
        #状态归一化及裁剪
        self.norms = {'wave': config.getfloat('norm_wave'),
                      'wait': config.getfloat('norm_wait')}
        self.clips = {'wave': config.getfloat('clip_wave'),
                      'wait': config.getfloat('clip_wait')}
        self.coef_wait = config.getfloat('coef_wait')#等待时间的加权系数，可能用于计算奖励函数时对等待时间的惩罚。
        self.train_mode = True
        test_seeds = config.get('test_seeds').split(',')
        test_seeds = [int(s) for s in test_seeds]
        #调用私有初始化函数
        self._init_map()#初始化路网结构。
        self.init_data(is_record, record_stats, output_path)#初始化仿真结果数据，is_record是判断是否记录交通信息的标志（排队时间等），record_stat是记录交通状态的标志
        self.init_test_seeds(test_seeds)
        self._init_sim(self.seed)
        self._init_nodes()#初始化交通节点信息
        self.terminate()

        self.xi = 270 #车道容量阈值


    #记录每个节点在每一步的交通流量、信号灯状态和其他调试信息，方便开发人员排查问题。（调用排队长度）
    def _debug_traffic_step(self):
        for node_name in self.node_names:
            node = self.nodes[node_name]
            phase = self.sim.trafficlight.getRedYellowGreenState(self.node_names[0])
            cur_traffic = {'episode': self.cur_episode,
                           'time_sec': self.cur_sec,
                           'node': node_name,
                           'action': node.prev_action,
                           'phase': phase}
            for i, ild in enumerate(node.ilds_in):
                cur_name = 'lane%d_' % i
                cur_traffic[cur_name + 'queue'] = self.sim.lane.getLastStepHaltingNumber(ild)
                cur_traffic[cur_name + 'flow'] = self.sim.lane.getLastStepVehicleNumber(ild)
                # cur_traffic[cur_name + 'wait'] = node.waits[i]
            self.traffic_data.append(cur_traffic)

    #该函数根据当前节点的动作，判断是否需要切换相位
    #当信号灯从当前相位切换到新相位时：
    #所有需要从绿灯变为红灯的车道必须经历黄灯过渡
    #所有需要从红灯变为绿灯的车道必须保持红灯直到黄灯结束
    #灯色不变的车道保持原状态
    def _get_node_phase(self, action, node_name, phase_type):
        node = self.nodes[node_name]
        #通过 self.phase_map 获取当前节点在指定 action 下的信号灯相位
        cur_phase = self.phase_map.get_phase(node.phase_id, action)
        if phase_type == 'green':
            return cur_phase
        #记录该节点之前的动作（prev_action），并更新当前动作为 prev-action。
        prev_action = node.prev_action
        node.prev_action = action
        if (prev_action < 0) or (action == prev_action):
            return cur_phase
        prev_phase = self.phase_map.get_phase(node.phase_id, prev_action)#获取上一时刻的相位 prev_phase
        switch_reds = []
        switch_greens = []
        for i, (p0, p1) in enumerate(zip(prev_phase, cur_phase)):
            if (p0 in 'Gg') and (p1 == 'r'):
                #若原相位是绿灯（'Gg'）且新相位变成红灯（'r'），加入 switch_reds 列表。
                switch_reds.append(i)
            elif (p0 in 'r') and (p1 in 'Gg'):
                #若原相位是红灯（'r'）且新相位变成绿灯（'Gg'），加入 switch_greens 列表。
                switch_greens.append(i)
        if not len(switch_reds):
            #如果没有绿灯变成红灯的情况（无需过渡至黄灯），直接返回 cur_phase
            return cur_phase
        yellow_phase = list(cur_phase)#将 cur_phase 转换为列表，便于修改元素。
        for i in switch_reds:
            yellow_phase[i] = 'y'#对所有由绿变红的位置，替换成黄灯 'y'
        for i in switch_greens:
            yellow_phase[i] = 'r'#对所有由红变绿的位置，替换成红灯 'r'，确保黄灯时没有绿灯。
        return ''.join(yellow_phase)#将 yellow_phase 转回字符串格式并返回

    def _get_node_phase_id(self, node_name):
        # needs to be overwriteen
        raise NotImplementedError()

    def _get_node_state_num(self, node):
        assert len(node.lanes_in) == self.phase_map.get_lane_num(node.phase_id)
        #该断言用于验证数据的一致性，避免信号灯控制的车道数与节点实际车道数不匹配。
        # wait / wave states for each lane
        return len(node.ilds_in)
    #每个 node.ilds_in 代表该节点的“检测器 ID”（Inductive Loop Detector），通常用于测量车辆流量、等待时间等数据。
    #返回值表示该节点的状态维度（每个 ild 对应一个状态变量）

    #该方法用于构造环境的状态向量(从后面每步状态空间获得)
    # ma2c 策略：组合自身和邻居节点的 wave_state、wait_state、fingerprint。
    def _get_state(self):
        # hard code the state ordering as wave, wait, fp
        state = []#初始化一个空列表，用于存储每个节点的状态
        # measure the most recent state
        self._measure_state_step()#调用该方法来更新每个节点的最新状态数据。

        # get the appropriate state vectors
        for node_name in self.node_names:
            node = self.nodes[node_name]#遍历每个节点，逐步构造每个节点的状态
            # wave is required in state
            if self.agent == 'greedy':
                state.append(node.wave_state)
            elif self.agent == 'a2c':
                if 'wait' in self.state_names:
                    state.append(np.concatenate([node.wave_state, node.wait_state]))
                else:
                    state.append(node.wave_state)
            else:#（MA2C）
                cur_state = [node.wave_state]
                #cur_state 初始仅包含当前节点的 wave_state
                # include wave states of neighbors
                for nnode_name in node.neighbor:#遍历当前节点的邻居节点
                    if self.agent != 'ma2c':
                        cur_state.append(self.nodes[nnode_name].wave_state)
                    else:
                        #若当前策略为 ma2c，则邻居的 wave_state 需乘以 self.coop_gamma（邻居状态的折扣系数）。
                        #ps：可在折扣系数上进行改动
                        # discount the neigboring states
                        coop_gamma = self.calculate_coop_coeff(node_name, nnode_name)
                        cur_state.append(self.nodes[nnode_name].wave_state * coop_gamma)
                # include wait state
                #若 'wait' 在 state_names 中，则在状态向量中加入 wait_state
                if 'wait' in self.state_names:
                    cur_state.append(node.wait_state)
                # include fingerprints of neighbors
                #在 ma2c 策略下，需额外加入邻居节点的 fingerprint
                if self.agent == 'ma2c':
                    for nnode_name in node.neighbor:
                        cur_state.append(self.nodes[nnode_name].fingerprint)
                state.append(np.concatenate(cur_state))
                # 将 cur_state 转换为一维数组并添加到 state 列表。

        if self.agent == 'a2c':
            state = np.concatenate(state)

        # # clean up the state and fingerprint measurements
        # for node in self.node_names:
        #     self.nodes[node].state = np.zeros(self.nodes[node].num_state)
        #     self.nodes[node].fingerprint = np.zeros(self.nodes[node].num_fingerprint)
        return state

    #初始化每个节点的信息
    def _init_nodes(self):
        nodes = {}#以字典形式存储


        for node_name in self.sim.trafficlight.getIDList():
            if node_name in self.neighbor_map:
                neighbor = self.neighbor_map[node_name]#获取该节点的邻居节点
            else:
                logging.info('node %s can not be found!' % node_name)
                neighbor = []
            nodes[node_name] = Node(node_name,
                                    neighbor=neighbor,
                                    control=True)
            #创建 Node 对象，并将其存储到 nodes 字典中
            # controlled lanes: l:j,i_k
            #获取该节点的受控车道信息并存储
            lanes_in = self.sim.trafficlight.getControlledLanes(node_name)
            nodes[node_name].lanes_in = lanes_in

            #logging.info(f"Node {node_name} 受控车道 lanes_in: {lanes_in}")  # 关键调试信息

            # 初始化方向感知数据结构
            nodes[node_name].lanes_out = {n: [] for n in neighbor}  # 按邻居分组的出站车道


            # # 解析车道方向
            # for lane in lanes_in:
            #     # 车道方向解析（示例：E2-N3_0 → 目标节点N3）
            #     try:
            #         _, direction_part = lane.split('_', 1)
            #         edge_part = direction_part.split('-')[1]
            #         target_node = edge_part.split('_')[0]
            #     except Exception as e:
            #         logging.warning(f"Failed to parse lane direction: {lane}, {str(e)}")
            #         target_node = None
            #
            #     # 按方向分类车道
            #     if target_node in neighbor:
            #         nodes[node_name].lanes_out[target_node].append(lane)

            # 解析车道方向(5*5版本)
            # for lane in lanes_in:
            #     try:
            #         # 分割车道ID（示例：nt25_nt20_0）
            #         parts = lane.split('_')
            #         if len(parts) < 3:
            #             raise ValueError("车道ID格式不完整，缺少节点或车道编号")
            #
            #         # 提取目标节点（第二部分：nt20）
            #         target_node = parts[1]  # 格式：起始节点_目标节点_车道编号
            #
            #     except Exception as e:
            #         logging.warning(f"解析车道方向失败: 车道ID={lane}, 错误类型={type(e).__name__}, 详情={str(e)}")
            #         target_node = None
            #
            #     # 按方向分类车道（仅当目标节点是邻居时）
            #     if target_node and target_node in neighbor:
            #         nodes[node_name].lanes_out[target_node].append(lane)
            #     else:
            #         logging.debug(f"忽略无效车道方向: 车道={lane}, 目标节点={target_node} 不存在于邻居列表 {neighbor}")

            #解析车道（3*3版本）
            # 第一步：构建edge到节点映射的字典（预先处理）
            edge_map = {
                "0Ei": {"from": "1", "to": "0"},"0Ni": {"from": "15", "to": "0"},"0No": {"from": "0", "to": "15"},
                "0Si": {"from": "3", "to": "0"},"0Wi": {"from": "14", "to": "0"},"0Wo": {"from": "0", "to": "14"},
                "1Ei": {"from": "2", "to": "1"},"1Ni": {"from": "16", "to": "1"},"1No": {"from": "1", "to": "16"},
                "1Si": {"from": "4", "to": "1"},"1Wi": {"from": "0", "to": "1"},
                "2Ei": {"from": "18", "to": "2"},"2Eo": {"from": "2", "to": "18"},"2Ni": {"from": "17", "to": "2"},
                "2No": {"from": "2", "to": "17"},"2Si": {"from": "5", "to": "2"},"2Wi": {"from": "1", "to": "2"},
                "3Ei": {"from": "4", "to": "3"},"3Ni": {"from": "0", "to": "3"},"3Si": {"from": "6", "to": "3"},
                "3Wi": {"from": "13", "to": "3"},"3Wo": {"from": "3", "to": "13"},
                "4Ei": {"from": "5", "to": "4"},"4Ni": {"from": "1", "to": "4"},"4Si": {"from": "7", "to": "4"},
                "4Wi": {"from": "3", "to": "4"},
                "5Ei": {"from": "19", "to": "5"},"5Eo": {"from": "5", "to": "19"},"5Ni": {"from": "2", "to": "5"},
                "5Si": {"from": "8", "to": "5"},"5Wi": {"from": "4", "to": "5"},
                "6Ei": {"from": "7", "to": "6"},"6Ni": {"from": "3", "to": "6"},"6Si": {"from": "11", "to": "6"},
                "6So": {"from": "6", "to": "11"},"6Wi": {"from": "12", "to": "6"},"6Wo": {"from": "6", "to": "12"},
                "7Ei": {"from": "8", "to": "7"},"7Ni": {"from": "4", "to": "7"},"7Si": {"from": "10", "to": "7"},
                "7So": {"from": "7", "to": "10"},"7Wi": {"from": "6", "to": "7"},
                "8Ei": {"from": "20", "to": "8"},"8Eo": {"from": "8", "to": "20"},"8Ni": {"from": "5", "to": "8"},
                "8Si": {"from": "9", "to": "8"},"8So": {"from": "8", "to": "9"},"8Wi": {"from": "7", "to": "8"}
            }

            # 第二步：解析车道方向
            for lane in lanes_in:
                try:
                    # 分割车道ID (示例: "0Ei_0" -> ["0Ei", "0"])
                    parts = lane.split('_', 1)  # 只分割第一个下划线
                    if len(parts) < 2:
                        raise ValueError("车道ID格式不完整，缺少车道编号")

                    edge_id = parts[0]  # 提取edge ID (如 "0Ei")


                    # 从映射表获取方向信息
                    if edge_id not in edge_map:
                        raise ValueError(f"未知的edge ID: {edge_id}")

                    direction_info = edge_map[edge_id]
                    target_node = direction_info["to"]  # 目标节点
                    #source_node = direction_info["from"]  # 源节点（备选）

                except Exception as e:
                    logging.warning(f"解析车道方向失败: 车道ID={lane}, 错误类型={type(e).__name__}, 详情={str(e)}")
                    target_node = None

                # 按方向分类车道（核心逻辑不变）
                if target_node and target_node in neighbor:
                    nodes[node_name].lanes_out[target_node].append(lane)
                else:
                    logging.debug(f"忽略无效车道方向: 车道={lane}, 目标节点={target_node} 不存在于邻居列表 {neighbor}")






            # controlled edges: e:j,i
            # lane ilds: ild:j,i_k for road ji, lane k.
            # edges_in = []

            #提取每个受控车道的 ild（检测器 ID）并存储在 ilds_in 列表中
            ilds_in = []
            for lane_name in lanes_in:
                ild_name = lane_name
                if ild_name not in ilds_in:
                    ilds_in.append(ild_name)
            # nodes[node_name].edges_in = edges_in
            nodes[node_name].ilds_in = ilds_in

        self.nodes = nodes
        self.node_names = sorted(list(nodes.keys()))
        #将节点信息存储在 self.nodes 中，并按名称排序



        #生成日志，输出每个节点的邻居节点和 ild 信息
        s = 'Env: init %d node information:\n' % len(self.node_names)
        for node in self.nodes.values():
            s += node.name + ':\n'
            s += '\tneigbor: %r\n' % node.neighbor
            # s += '\tlanes_in: %r\n' % node.lanes_in
            s += '\tilds_in: %r\n' % node.ilds_in
            # s += '\tedges_in: %r\n' % node.edges_in
        logging.info(s)
        self._init_action_space()
        self._init_state_space()
 # 该函数初始化动作空间（切换至一个相位就是一个动作），定义每个节点（交通信号灯）的可选动作数量。
    def _init_action_space(self):
        # for local and neighbor coop level
        self.n_a_ls = []## 存储每个节点的动作数
        for node_name in self.node_names:
            node = self.nodes[node_name]
            phase_id = self._get_node_phase_id(node_name)## 获取节点的相位ID
            node.phase_id = phase_id
            node.n_a = self.phase_map.get_phase_num(phase_id)## 获取该相位ID的相位数
            self.n_a_ls.append(node.n_a)#每个节点的相位数记录在 self.n_a_ls 中
        # for global coop level
        self.n_a = np.prod(np.array(self.n_a_ls))
        #用于将 self.n_a_ls 中的所有值相乘，以计算全局动作空间的总数（多智能体联合动作数）。

    def _init_map(self):
        # needs to be overwriteen
        self.neighbor_map = None
        self.phase_map = None
        self.state_names = None
        raise NotImplementedError()

    def _init_policy(self):
        policy = []#用于存储每个节点的策略（每个相位的初始概率）
        for node_name in self.node_names:
            phase_num = self.nodes[node_name].n_a## 获取当前节点的相位数
            p = 1. / phase_num# 为每个相位分配相等的初始概率
            policy.append(np.array([p] * phase_num))#[列表] * n 会将列表中的元素重复 n 次，并返回一个新的列表
        return policy

    # 该函数初始化 SUMO 仿真环境。
    def _init_sim(self, seed, gui=False):
        sumocfg_file = self._init_sim_config(seed)
        if gui:
            app = 'sumo-gui'
        else:
            app = 'sumo'
        command = [checkBinary(app), '-c', sumocfg_file]
        command += ['--seed', str(seed)]
        command += ['--remote-port', str(self.port)]
        command += ['--no-step-log', 'True']
        if self.name != 'real_net':
            command += ['--time-to-teleport', '600'] # long teleport for safety
        else:
            command += ['--time-to-teleport', '300']
        command += ['--no-warnings', 'True']
        command += ['--duration-log.disable', 'True']
        # collect trip info if necessary
        # if self.is_record:
        #     command += ['--tripinfo-output',
        #                 self.output_path + ('%s_%s_trip.xml' % (self.name, self.agent))]
        # ========== ✅ 仅在特定 episode 保存 tripinfo ==========
        if self.is_record and (self.cur_episode == 1 or self.cur_episode % 10 == 0):
            tripinfo_filename = f"{self.name}_{self.agent}_trip_ep{self.cur_episode}.xml"
            tripinfo_path = os.path.join(self.output_path, tripinfo_filename)
            command += ['--tripinfo-output', tripinfo_path]
            print(f"✅ 当前 episode={self.cur_episode}, 保存 tripinfo 到: {tripinfo_filename}")
        subprocess.Popen(command)
        # wait 2s to establish the traci server
        time.sleep(2)
        self.sim = traci.connect(port=self.port)

    def _init_sim_config(self):
        # needs to be overwriteen
        raise NotImplementedError()

    def _init_sim_traffic(self):
        #该函数初始化交通流。当前版本为空函数，表示在默认情况下没有特定的交通流初始化逻辑。(后续涉及公交优先等方面，需要考虑)
        return

    #该函数初始化每个节点的状态空间，定义每个节点的状态维度信息
    def _init_state_space(self):
        self._reset_state()
        self.n_s_ls = []
        self.n_w_ls = []
        self.n_f_ls = []
        for node_name in self.node_names:
            node = self.nodes[node_name]
            num_wave = node.num_state#等于状态维度
            num_fingerprint = 0
            for nnode_name in node.neighbor:
                if self.agent not in ['a2c', 'greedy']:
                    # all marl agents have neighborhood communication
                    num_wave += self.nodes[nnode_name].num_state#状态维度要加上邻居节点的
                if self.agent == 'ma2c':
                    # only ma2c uses neighbor's policy
                    num_fingerprint += self.nodes[nnode_name].num_fingerprint#加上邻居节点的策略指纹维度
            num_wait = 0 if 'wait' not in self.state_names else node.num_state#如果 state_names 包含 'wait'，则等待状态数等于节点状态数。
            self.n_s_ls.append(num_wave + num_wait + num_fingerprint)#状态空间维度
            self.n_f_ls.append(num_fingerprint)#策略指纹维度
            self.n_w_ls.append(num_wait)#wait维度
        self.n_s = np.sum(np.array(self.n_s_ls))

    #测量奖励值
    def _measure_reward_step(self):
        rewards = []#创建一个空列表 rewards，用于存储每个节点的奖励值
        for node_name in self.node_names:
            queues = []#用于存储每个 ild（检测器）上的排队车辆数
            waits = []#用于存储每个 ild 上的最大等待时间。
            for ild in self.nodes[node_name].ilds_in:
                #根据目标选择是用等待时间还是排队长度
                if self.obj in ['queue', 'hybrid']:
                    if self.name == 'real_net':
                        cur_queue = min(10, self.sim.lane.getLastStepHaltingNumber(ild))
                    else:
                        #否则，使用 SUMO 仿真器的 lanearea API 获取该 ild 上的静止车辆数。
                        cur_queue = self.sim.lanearea.getLastStepHaltingNumber(ild)
                    queues.append(cur_queue)
                if self.obj in ['wait', 'hybrid']:
                    #初始化 max_pos（车道上最远车辆的位置）和 car_wait（等待时间）。
                    max_pos = 0
                    car_wait = 0
                    if self.name == 'real_net':
                        cur_cars = self.sim.lane.getLastStepVehicleIDs(ild)
                    else:
                        #获取当前 ild 上的所有车辆 ID（根据网络类型选择合适的 API）
                        cur_cars = self.sim.lanearea.getLastStepVehicleIDs(ild)
                    #遍历每个车辆,获取其在车道上的位置 (car_pos),
                    # 如果当前位置超过了记录的 max_pos，更新 max_pos 并将其等待时间 (car_wait) 记录下来。
                    # 将最大等待时间存入 waits 列表
                    for vid in cur_cars:
                        car_pos = self.sim.vehicle.getLanePosition(vid)
                        if car_pos > max_pos:
                            max_pos = car_pos
                            car_wait = self.sim.vehicle.getWaitingTime(vid)
                    waits.append(car_wait)
                # if self.name == 'real_net':
                #     lane_name = ild.split(':')[1]
                # else:
                #     lane_name = 'e:' + ild.split(':')[1]
                # queues.append(self.sim.lane.getLastStepHaltingNumber(lane_name))
            #计算总排队车辆数 (queue) 和总等待时间 (wait)。若无数据，则置为 0。
            queue = np.sum(np.array(queues)) if len(queues) else 0
            wait = np.sum(np.array(waits)) if len(waits) else 0
            # if self.obj in ['wait', 'hybrid']:
            #     wait = np.sum(self.nodes[node_name].waits * (queues > 0))
            #根据目标类型选择奖励值
            if self.obj == 'queue':
                reward = - queue
            elif self.obj == 'wait':
                reward = - wait
            else:
                #若目标为 hybrid：奖励 = 负的排队数 + 等待时间的加权值
                reward = - queue - self.coef_wait * wait
            rewards.append(reward)#最终将每个节点的奖励值存入 rewards
        return np.array(rewards)

    #该函数获取每个训练步上每个节点的车道上车辆数 (wave) 或最长等待时间 (wait) 作为状态空间，并进行归一化。
    def _measure_state_step(self):
        for node_name in self.node_names:
            node = self.nodes[node_name]
            for state_name in self.state_names:
                #遍历每种状态类型（如 wave 或 wait）
                if state_name == 'wave':#车道上的车辆数
                    cur_state = []
                    for ild in node.ilds_in:
                        if self.name == 'real_net':
                            cur_wave = self.sim.lane.getLastStepVehicleNumber(ild)
                        else:
                            cur_wave = self.sim.lanearea.getLastStepVehicleNumber(ild)
                        cur_state.append(cur_wave)
                        #遍历 ild 并根据环境类型选择 API，收集车道上的车辆数并转换为 NumPy 数组
                    cur_state = np.array(cur_state)
                else:#wait是最大等待时间
                    cur_state = []
                    for ild in node.ilds_in:
                        max_pos = 0
                        car_wait = 0
                        if self.name == 'real_net':
                            cur_cars = self.sim.lane.getLastStepVehicleIDs(ild)
                        else:
                            cur_cars = self.sim.lanearea.getLastStepVehicleIDs(ild)
                        for vid in cur_cars:
                            car_pos = self.sim.vehicle.getLanePosition(vid)
                            if car_pos > max_pos:
                                max_pos = car_pos
                                car_wait = self.sim.vehicle.getWaitingTime(vid)
                        cur_state.append(car_wait)
                    cur_state = np.array(cur_state)
                if self.record_stats:
                    self.state_stat[state_name] += list(cur_state)
                # normalization
                #将获取的 cur_state 归一化并裁剪，使其值落在一定范围内
                norm_cur_state = self._norm_clip_state(cur_state,
                                                       self.norms[state_name],
                                                       self.clips[state_name])
                #将归一化后的状态值赋值给对应节点的 wave_state 或 wait_state 属性
                if state_name == 'wave':
                    node.wave_state = norm_cur_state
                else:
                    node.wait_state = norm_cur_state

    #测量全局交通数据(注意：记录结构traffic_data的初始化在后面)
    def _measure_traffic_step(self):
        #获取当前仿真中的所有车辆 ID，并统计相关数量数据
        cars = self.sim.vehicle.getIDList()
        num_tot_car = len(cars)
        num_in_car = self.sim.simulation.getDepartedNumber()
        num_out_car = self.sim.simulation.getArrivedNumber()
        if num_tot_car > 0:
            #如果有车辆存在，计算其平均等待时间和平均速度；否则将这两个指标置为 0。
            avg_waiting_time = np.mean([self.sim.vehicle.getWaitingTime(car) for car in cars])
            avg_speed = np.mean([self.sim.vehicle.getSpeed(car) for car in cars])
        else:
            avg_speed = 0
            avg_waiting_time = 0
        # all trip-related measurements are not supported by traci,
        # need to read from outputfile afterwards

        #遍历每个 ild 并统计每个 ild 的排队车辆数，计算其均值和标准差
        queues = []
        for node_name in self.node_names:
            for ild in self.nodes[node_name].ilds_in:
                queues.append(self.sim.lane.getLastStepHaltingNumber(ild))
        avg_queue = np.mean(np.array(queues))
        std_queue = np.std(np.array(queues))

        #将所有指标汇总为字典，追加至 traffic_data 列表中
        cur_traffic = {'episode': self.cur_episode,
                       'time_sec': self.cur_sec,
                       'number_total_car': num_tot_car,
                       'number_departed_car': num_in_car,
                       'number_arrived_car': num_out_car,
                       'avg_wait_sec': avg_waiting_time,
                       'avg_speed_mps': avg_speed,
                       'std_queue': std_queue,
                       'avg_queue': avg_queue}
        self.traffic_data.append(cur_traffic)

    @staticmethod
    #将状态数据按指定的规范化值 norm 进行归一化处理，并可选地按 clip 限制最大值
    def _norm_clip_state(x, norm, clip=-1):
        x = x / norm
        return x if clip < 0 else np.clip(x, 0, clip)

    #在每次环境重置时，初始化各个交通信号控制节点的状态。
    def _reset_state(self):
        for node_name in self.node_names:
            node = self.nodes[node_name]
            # prev action for yellow phase before each switch
            node.prev_action = 0
            # fingerprint is previous policy[:-1]
            node.num_fingerprint = node.n_a - 1
            node.num_state = self._get_node_state_num(node)
            # node.waves = np.zeros(node.num_state)
            # node.waits = np.zeros(node.num_state)

    #设置每个交通节点的信号灯相位
    def _set_phase(self, action, phase_type, phase_duration):
        for node_name, a in zip(self.node_names, list(action)):
            phase = self._get_node_phase(a, node_name, phase_type)
            self.sim.trafficlight.setRedYellowGreenState(node_name, phase)
            #setRedYellowGreenState：SUMO提供的API，用于控制信号灯状态
            self.sim.trafficlight.setPhaseDuration(node_name, phase_duration)
            #setPhaseDuration：设置当前相位的持续时长

    #模拟指定步数的交通信号控制过程，并在每一步中更新当前时间
    def _simulate(self, num_step):
        # reward = np.zeros(len(self.control_node_names))
        for _ in range(num_step):
            self.sim.simulationStep()## 运行SUMO的一个时间步
            # self._measure_state_step()
            # reward += self._measure_reward_step()
            self.cur_sec += 1
            if self.is_record:#（注意is_record在largeenv中要修改为true）
                # self._debug_traffic_step()
                self._measure_traffic_step()
        # return reward

    #将全局动作转换为每个控制节点的局部动作（针对多信号灯节点环境）
    def _transfer_action(self, action):
        '''Transfer global action to a list of local actions'''
        phase_nums = []
        for node in self.control_node_names:
            phase_nums.append(self.nodes[node].phase_num)
        action_ls = []
        for i in range(len(phase_nums) - 1):
            action, cur_action = divmod(action, phase_nums[i])
            action_ls.append(cur_action)
        action_ls.append(action)
        return action_ls

    #更新各车道的等待时间
    def _update_waits(self, action):
        for node_name, a in zip(self.node_names, action):
            red_lanes = set()
            node = self.nodes[node_name]
            for i in self.phase_map.get_red_lanes(node.phase_id, a):
                red_lanes.add(node.lanes_in[i])
            for i in range(len(node.waits)):
                lane = node.ilds_in[i]
                if lane in red_lanes:
                    #若车道为红灯，则等待时间累加。
                    node.waits[i] += self.control_interval_sec
                else:
                    #若车道非红灯，则等待时间重置为0
                    node.waits[i] = 0

    #收集车辆行程信息
    # def collect_tripinfo(self):
    #     # read trip xml, has to be called externally to get complete file
    #     trip_file = self.output_path + ('%s_%s_trip.xml' % (self.name, self.agent))
    #     tree = ET.ElementTree(file=trip_file)
    #     for child in tree.getroot():
    #         cur_trip = child.attrib
    #         cur_dict = {}
    #         cur_dict['episode'] = self.cur_episode
    #         cur_dict['id'] = cur_trip['id']
    #         cur_dict['depart_sec'] = cur_trip['depart']
    #         cur_dict['arrival_sec'] = cur_trip['arrival']
    #         cur_dict['duration_sec'] = cur_trip['duration']
    #         cur_dict['wait_step'] = cur_trip['waitingCount']
    #         cur_dict['wait_sec'] = cur_trip['waitingTime']
    #         self.trip_data.append(cur_dict)
    #     # delete the current xml
    #     cmd = 'rm ' + trip_file
    #     subprocess.check_call(cmd, shell=True)

    def collect_tripinfo(self,tripinfo_outputpath):
        # 初始化时只在第一次创建 self.trip_data
        if not hasattr(self, 'trip_data'):
            self.trip_data = []

        # read trip xml, has to be called externally to get complete file
        trip_file = self.output_path + ('%s_%s_trip.xml' % (self.name, self.agent))
        tree = ET.ElementTree(file=trip_file)
        for child in tree.getroot():
            cur_trip = child.attrib
            cur_dict = {}
            cur_dict['episode'] = self.cur_episode
            cur_dict['id'] = cur_trip['id']
            cur_dict['duration_sec'] = cur_trip['duration']
            cur_dict['wait_step'] = cur_trip['waitingCount']
            cur_dict['wait_sec'] = cur_trip['waitingTime']
            #新增指标
            #cur_dict['vType'] = cur_trip['vType']#车辆类型
            #cur_dict['routeLength'] = cur_trip['routeLength']#形式路线长度
            self.trip_data.append(cur_dict)


        # 保存为 CSV
        df = pd.DataFrame(self.trip_data)

        # 如果文件存在则追加，否则新建
        if os.path.exists(tripinfo_outputpath + 'tripinfo_all_episodes.csv'):
            df.to_csv(tripinfo_outputpath + 'tripinfo_all_episodes.csv', mode='a', index=False, header=False)
        else:
            df.to_csv(tripinfo_outputpath + 'tripinfo_all_episodes.csv', index=False, header=True)

        # 删除xml文件，避免堆积
        os.remove(trip_file)

    #初始化数据记录结构。
    def init_data(self, is_record, record_stats, output_path):
        self.is_record = is_record
        self.record_stats = record_stats
        self.output_path = output_path
        if self.is_record:
            self.traffic_data = []
            self.control_data = []
            self.trip_data = []
        if self.record_stats:
            self.state_stat = {}
            for state_name in self.state_names:
                self.state_stat[state_name] = []

    def init_test_seeds(self, test_seeds):
        self.test_num = len(test_seeds)
        self.test_seeds = test_seeds

    #将已记录的 控制数据、交通数据、行程数据 输出为CSV文件
    def output_data(self):
        if not self.is_record:
            logging.error('Env: no record to output!')
        control_data = pd.DataFrame(self.control_data)
        control_data.to_csv(self.output_path + ('%s_%s_control.csv' % (self.name, self.agent)))
        traffic_data = pd.DataFrame(self.traffic_data)
        traffic_data.to_csv(self.output_path + ('%s_%s_traffic.csv' % (self.name, self.agent)))
        trip_data = pd.DataFrame(self.trip_data)
        trip_data.to_csv(self.output_path + ('%s_%s_trip.csv' % (self.name, self.agent)))

    #初始化
    def reset(self, gui=False, test_ind=0):
        # have to terminate previous sim before calling reset
        self._reset_state()
        if self.train_mode:
            seed = self.seed
        else:
            seed = self.test_seeds[test_ind]
        # self._init_sim(gui=True)
        self._init_sim(seed, gui=gui)
        self.cur_sec = 0
        self.cur_episode += 1
        # initialize fingerprint
        if self.agent == 'ma2c':
            self.update_fingerprint(self._init_policy())
        self._init_sim_traffic()
        # next environment random condition should be different
        self.seed += 1
        return self._get_state()

    ## 关闭仿真环境
    def terminate(self):
        self.sim.close()

    #执行一步环境交互，更新环境状态
    def step(self, action):
        if self.agent == 'a2c':
            action = self._transfer_action(action)
        # self._update_waits(action)
        #设置黄灯相位
        self._set_phase(action, 'yellow', self.yellow_interval_sec)
        self._simulate(self.yellow_interval_sec)
        #设置绿灯相位
        rest_interval_sec = self.control_interval_sec - self.yellow_interval_sec
        self._set_phase(action, 'green', rest_interval_sec)
        self._simulate(rest_interval_sec)
        #获取当前状态与奖励
        state = self._get_state()
        reward = self._measure_reward_step()

        #新增:获取平均等待时间\平均排队长度

        latest_traffic = self.traffic_data[-1]  # 取最后一个条目
        avg_waiting_time = latest_traffic['avg_wait_sec']
        avg_queue = latest_traffic['avg_queue']


        #判断回合是否结束
        done = False
        if self.cur_sec >= self.episode_length_sec:
            done = True
        #记录控制数据
        global_reward = np.sum(reward) # for fair comparison
        if self.is_record:
            action_r = ','.join(['%d' % a for a in action])
            cur_control = {'episode': self.cur_episode,
                           'time_sec': self.cur_sec,
                           'step': self.cur_sec / self.control_interval_sec,
                           'action': action_r,
                           'reward': global_reward}
            self.control_data.append(cur_control)

        # use local rewards in test
        #奖励机制的选择
        if not self.train_mode:
            return state, reward, done, global_reward
        if self.agent in ['a2c', 'greedy']:
            reward = global_reward
        elif self.agent != 'ma2c':
            # global reward is shared in independent rl
            new_reward = [global_reward] * len(reward)
            reward = np.array(new_reward)
            if self.name == 'real_net':
                # reward normalization in env for realnet
                reward = reward / (len(self.node_names) * REALNET_REWARD_NORM)
        else:
            # discounted global reward for ma2c
            #每个节点的奖励由自身奖励 r 及其邻居节点的奖励组成（γ折扣奖励）
            new_reward = []
            for node_name, r in zip(self.node_names, reward):
                cur_reward = r

                for nnode_name in self.nodes[node_name].neighbor:
                    i = self.node_names.index(nnode_name)
                    coop_gamma = self.calculate_coop_coeff(node_name, nnode_name)
                    cur_reward += coop_gamma * reward[i]


                # for i, nnode in enumerate(self.node_names):
                #     if nnode == node:
                #         continue
                #     if nnode in self.nodes[node].neighbor:
                #         cur_reward += self.coop_gamma * reward[i]
                #     elif self.name == 'small_grid':
                #         # in small grid, agent is at most 2 steps away
                #         cur_reward += (self.coop_gamma ** 2) * reward[i]
                #     else:
                #         # in large grid, a distance map is used
                #         if nnode in self.distance_map[node]:
                #             distance = self.distance_map[node][nnode]
                #             cur_reward += (self.coop_gamma ** distance) * reward[i]
                #         else:
                #             cur_reward += (self.coop_gamma ** self.max_distance) * reward[i]
                if self.name != 'real_net':
                    new_reward.append(cur_reward)#以列表形式输出全部节点的奖励
                else:
                    n_node = 1 + len(self.nodes[node_name].neighbor)
                    new_reward.append(cur_reward / (n_node * REALNET_REWARD_NORM))
            reward = np.array(new_reward)
        return state, reward, done, global_reward, avg_waiting_time, avg_queue

    #更新策略指纹
    def update_fingerprint(self, policy):
        #遍历每个节点（node_name）和其对应的策略（pi），policy 参数通常是一个列表，包含每个节点的策略
        for node_name, pi in zip(self.node_names, policy):
            self.nodes[node_name].fingerprint = np.array(pi)[:-1]
            #将 pi 转换为 NumPy 数组，并去除最后一个元素（[:-1]）。

    #新增方法
    def calculate_coop_coeff(self, node_i_name, node_j_name):
        """计算节点i与j之间的双向关联度
        Args:
            node_i_name (str): 主节点名称
            node_j_name (str): 邻居节点名称

        Returns:
            tuple: (c_ij, c_ji) 两个方向的关联度
        """
        # 获取节点对象
        node_i = self.nodes[node_i_name]
        node_j = self.nodes[node_j_name]

        # 校验相邻关系
        if node_j_name not in node_i.neighbor or node_i_name not in node_j.neighbor:
            logging.warning(f"节点 {node_i_name} 与 {node_j_name} 非直接相邻！")
            return (0.0, 0.0)

        # 获取单向等待车辆数
        #sum_ij = sum(self.sim.lane.getLastStepHaltingNumber(lane)
        #             for lane in node_i.lanes_out[node_j_name])
        # sum_ji = sum(self.sim.lane.getLastStepHaltingNumber(lane)
        #               for lane in node_j.lanes_out[node_i_name])

        #计算一个时间步内从交叉口j到交叉口i车道上所有车辆数（行驶+停止）
        sum_ji = sum(self.sim.lane.getLastStepVehicleNumber(lane)
                     for lane in node_j.lanes_out[node_i_name])

        # 计算双向关联度
        xi = self.xi  # 从类属性获取阈值
        c_ji = self._threshold_mapping(sum_ji, xi)
        # c_ji = self._threshold_mapping(sum_ji, xi)

        return (c_ji)

    def _threshold_mapping(self, sum_flow, xi):
        """阈值分段映射函数（私有方法）"""
        if sum_flow < xi / 3:
            return 0.0
        elif sum_flow < 2 * xi / 3:
            return 0.5
        else:
            return 1.0
