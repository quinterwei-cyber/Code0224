"""
A2C, IA2C, MA2C models
@author: Tianshu Chu
"""

import os
from agents.utils import *
from agents.policies import *
import logging
import multiprocessing as mp
import numpy as np
import tensorflow as tf


class A2C:
    def __init__(self, n_s, n_a, total_step, model_config, seed=0, n_f=None):
        # 参数加载
        self.name = 'a2c'
        self.n_agent = 1# 单智能体（智能体数量）
        ## 奖励裁剪与归一化
        self.reward_clip = model_config.getfloat('reward_clip')
        self.reward_norm = model_config.getfloat('reward_norm')
        self.n_s = n_s# 状态空间维度
        self.n_a = n_a# 动作空间维度
        self.n_step = model_config.getint('batch_size')# 每次训练的步数
        # TensorFlow初始化
        tf.reset_default_graph()
        tf.set_random_seed(seed)
        config = tf.ConfigProto(allow_soft_placement=True)
        self.sess = tf.Session(config=config)
        # 初始化策略网络（Actor-Critic架构）见_init_policy函数
        self.policy = self._init_policy(n_s, n_a, n_f, model_config)
        self.saver = tf.train.Saver(max_to_keep=5)
        if total_step:
            # training
            # 训练模式初始化
            self.total_step = total_step
            self._init_scheduler(model_config)# 学习率调度器  见函数init-scheduler（model_config：配置文件，包含学习率、熵系数等超参数。）
            self._init_train(model_config)# 训练相关参数设置（见函数init-train）
        self.sess.run(tf.global_variables_initializer())# 变量初始化

    #策略网络初始化
    def _init_policy(self, n_s, n_a, n_w, n_f, model_config, agent_name=None):
        n_fw = model_config.getint('num_fw')# 全连接层1单元数
        n_ft = model_config.getint('num_ft')# 全连接层2单元数
        n_lstm = model_config.getint('num_lstm')# LSTM层单元数
        if self.name == 'ma2c':# 多智能体策略（此处未使用）
            n_fp = model_config.getint('num_fp')
            # policy = FPLstmACPolicy(n_s, n_a, n_w, n_f, self.n_step, n_fc_wave=n_fw,
            #                         n_fc_wait=n_ft, n_fc_fp=n_fp, n_lstm=n_lstm, name=agent_name)

            policy = FPGruACPolicy(n_s, n_a, n_w, n_f, self.n_step, n_fc_wave=n_fw, n_fc_wait=n_ft, n_fc_fp=n_fp, n_lstm=n_lstm, name=agent_name)

            # policy = FPRnnACPolicy(n_s, n_a, n_w, n_f, self.n_step, n_fc_wave=n_fw,
            #                        n_fc_wait=n_ft, n_fc_fp=n_fp, n_lstm=n_lstm, name=agent_name)
        else:# 单智能体策略（LSTM + Actor-Critic）
            policy = LstmACPolicy(n_s, n_a, n_w, self.n_step, n_fc_wave=n_fw,
                                  n_fc_wait=n_ft, n_lstm=n_lstm, name=agent_name)
        return policy

    #学习率与熵系数调度（动态调整学习率和熵正则化系数）
    def _init_scheduler(self, model_config):
        lr_init = model_config.getfloat('lr_init')# 初始学习率
        lr_decay = model_config.get('lr_decay')# 衰减方式
        beta_init = model_config.getfloat('entropy_coef_init')# 初始熵系数
        beta_decay = model_config.get('entropy_decay')# 熵衰减方式
        # 学习率调度器（Scheduler见utils）（学习率：可能线性衰减或指数衰减，避免后期震荡）
        if lr_decay == 'constant':
            self.lr_scheduler = Scheduler(lr_init, decay=lr_decay)
        else:
            lr_min = model_config.getfloat('LR_MIN')
            self.lr_scheduler = Scheduler(lr_init, lr_min, self.total_step, decay=lr_decay)
        # 熵系数调度器（熵系数：随时间减少，逐渐降低策略的随机性）
        if beta_decay == 'constant':
            self.beta_scheduler = Scheduler(beta_init, decay=beta_decay)
        else:
            beta_min = model_config.getfloat('ENTROPY_COEF_MIN')
            beta_ratio = model_config.getfloat('ENTROPY_RATIO')
            self.beta_scheduler = Scheduler(beta_init, beta_min, self.total_step * beta_ratio,
                                            decay=beta_decay)

    # 训练初始化 _init_train
    def _init_train(self, model_config):
        # init loss
        v_coef = model_config.getfloat('value_coef')# 价值函数权重（Critic部分）
        max_grad_norm = model_config.getfloat('max_grad_norm')# 梯度裁剪
        alpha = model_config.getfloat('rmsp_alpha')# RMSProp衰减率（优化器：使用RMSProp优化算法。）
        epsilon = model_config.getfloat('rmsp_epsilon')# RMSProp平滑项
        self.policy.prepare_loss(v_coef, max_grad_norm, alpha, epsilon)

        # init replay buffer
        # 初始化经验回放缓冲区：缓冲区内的(reward, value, done)序列（计算优势函数）
        gamma = model_config.getfloat('gamma')# 折扣因子γ，计算累积回报的折扣因子
        self.trans_buffer = OnPolicyBuffer(gamma)# 在线策略缓冲区

    #模型保存与加载
    def save(self, model_dir, global_step):
        self.saver.save(self.sess, model_dir + 'checkpoint', global_step=global_step)

    #load 函数：加载预训练模型（从指定目录加载已保存的模型参数）
    def load(self, model_dir, checkpoint=None):
        save_file = None# 初始化保存文件名为空
        save_step = 0# 初始化保存步数为0
        # 检查模型目录是否存在
        if os.path.exists(model_dir):
            # 如果未指定具体检查点，自动寻找最新检查点
            if checkpoint is None:
                for file in os.listdir(model_dir):
                    # 筛选以'checkpoint'开头的文件（如checkpoint-1000.index）
                    if file.startswith('checkpoint'):
                        prefix = file.split('.')[0]
                        tokens = prefix.split('-')
                        if len(tokens) != 2:
                            continue
                        cur_step = int(tokens[1])
                        # 选择步数最大的检查点
                        if cur_step > save_step:
                            save_file = prefix
                            save_step = cur_step
            else:
                save_file = 'checkpoint-' + str(int(checkpoint))
        # 如果找到有效检查点，加载模型
        if save_file is not None:
            # 从文件中恢复模型参数到当前会话（self.sess）
            self.saver.restore(self.sess, model_dir + save_file)
            logging.info('Checkpoint loaded: %s' % save_file)
            return True
        logging.error('Can not find old checkpoint for %s' % model_dir)
        return False

    def reset(self):
        self.policy._reset()# 调用策略网络的内部重置方法（每个训练回合（episode）开始时，清除历史状态，避免不同回合间的状态干扰）


    #执行策略网络的反向传播：功能：利用采集的经验数据更新策略网络参数。
    def backward(self, R, summary_writer=None, global_step=None):
        # 获取当前学习率和熵系数
        cur_lr = self.lr_scheduler.get(self.n_step)
        cur_beta = self.beta_scheduler.get(self.n_step)
        # 从缓冲区采样数据
        obs, acts, dones, Rs, Advs = self.trans_buffer.sample_transition(R)
        ## 调用策略网络的训练方法
        # obs状态观测、acts动作、dones结束标志、Rs折扣回报、Advs优势函数、cur-lr当前学习率、beta当前熵系数
        #调用policy.backward()，计算Actor和Critic的损失
        self.policy.backward(self.sess, obs, acts, dones, Rs, Advs, cur_lr, cur_beta,
                             summary_writer=summary_writer, global_step=global_step)

    #执行策略网络的前向传播：根据当前状态生成动作概率分布（Actor）和/或状态价值（Critic）
    def forward(self, ob, done, out_type='pv'):
        return self.policy.forward(self.sess, ob, done, out_type)

    #经验收集与更新
    def add_transition(self, ob, action, reward, value, done):
        # 奖励归一化与裁剪
        # Hard code the reward norm for negative reward only“仅针对负奖励”
        if (self.reward_norm):#若配置中定义了 self.reward_norm（例如设为10），则所有奖励（无论正负）会被除以该值
            reward /= self.reward_norm# 对所有奖励进行归一化，无论正负
        if self.reward_clip:
            # 限制奖励范围
            reward = np.clip(reward, -self.reward_clip, self.reward_clip)
        # 将处理后的经验存入缓冲区（A2C有经验缓冲区，只是不会二次使用）
        self.trans_buffer.add_transition(ob, action, reward, value, done)


class IA2C(A2C):
    def __init__(self, n_s_ls, n_a_ls, n_w_ls, total_step,
                 model_config, seed=0):
        self.name = 'ia2c'
        self.agents = []
        self.n_agent = len(n_s_ls)
        self.reward_clip = model_config.getfloat('reward_clip')
        self.reward_norm = model_config.getfloat('reward_norm')
        self.n_s_ls = n_s_ls# 各智能体的状态空间维度列表
        self.n_a_ls = n_a_ls# 各智能体的动作空间维度列表
        self.n_w_ls = n_w_ls#（可能用于LSTM输入）
        self.n_step = model_config.getint('batch_size')
        # init tf
        tf.reset_default_graph()
        tf.set_random_seed(seed)
        config = tf.ConfigProto(allow_soft_placement=True)
        self.sess = tf.Session(config=config)
        # 为每个智能体创建独立策略网络
        self.policy_ls = []
        for i, (n_s, n_w, n_a) in enumerate(zip(self.n_s_ls, self.n_w_ls, self.n_a_ls)):
            # agent_name is needed to differentiate multi-agents
            # 计算实际输入状态维度
            self.policy_ls.append(self._init_policy(n_s - n_w, n_a, n_w, 0, model_config,
                                  agent_name='{:d}a'.format(i)))
        self.saver = tf.train.Saver(max_to_keep=5)
        # 训练模式初始化
        if total_step:
            # training
            self.total_step = total_step
            self._init_scheduler(model_config)
            self._init_train(model_config)
        self.sess.run(tf.global_variables_initializer())

    #训练初始化
    def _init_train(self, model_config):
        # init loss
        v_coef = model_config.getfloat('value_coef')# Critic损失权重
        max_grad_norm = model_config.getfloat('max_grad_norm')# 梯度裁剪阈值
        alpha = model_config.getfloat('rmsp_alpha')
        epsilon = model_config.getfloat('rmsp_epsilon')
        gamma = model_config.getfloat('gamma')
        # 为每个智能体初始化训练组件
        self.trans_buffer_ls = []# 经验缓冲区列表
        for i in range(self.n_agent):
            # 配置策略网络的损失函数和优化器
            self.policy_ls[i].prepare_loss(v_coef, max_grad_norm, alpha, epsilon)
            # 创建独立的经验回放缓冲区：每个智能体拥有自己的 OnPolicyBuffer（见utils），存储其经验 (obs, action, reward, value, done)。
            self.trans_buffer_ls.append(OnPolicyBuffer(gamma))

    def backward(self, R_ls, summary_writer=None, global_step=None):
        # 获取当前学习率和熵系数（全局共享）
        cur_lr = self.lr_scheduler.get(self.n_step)
        cur_beta = self.beta_scheduler.get(self.n_step)
        # 遍历所有智能体，逐个更新策略
        for i in range(self.n_agent):
            # 从缓冲区采样数据（R_ls[i]为当前智能体的最终回报）
            obs, acts, dones, Rs, Advs = self.trans_buffer_ls[i].sample_transition(R_ls[i])
            # 仅第一个智能体记录TensorBoard日志（避免重复）
            if i == 0:#（policies中的backward函数）
                self.policy_ls[i].backward(self.sess, obs, acts, dones, Rs, Advs, cur_lr, cur_beta,
                                           summary_writer=summary_writer, global_step=global_step)
            else:
                self.policy_ls[i].backward(self.sess, obs, acts, dones, Rs, Advs, cur_lr, cur_beta)

    def forward(self, obs, done, out_type='pv'):
        if len(out_type) == 1:
            out = []
        elif len(out_type) == 2:
            out1, out2 = [], []
        # 遍历所有智能体执行前向推理
        for i in range(self.n_agent):
            # 调用policies的forward方法（传入当前智能体的obs[i]）
            cur_out = self.policy_ls[i].forward(self.sess, obs[i], done, out_type)
            if len(out_type) == 1:
                out.append(cur_out)
            else:
                out1.append(cur_out[0])
                out2.append(cur_out[1])
        if len(out_type) == 1:
            return out
        else:
            return out1, out2

    #多进程反向传播
    def backward_mp(self, R_ls, summary_writer=None, global_step=None):
        # 获取全局学习率和熵系数
        cur_lr = self.lr_scheduler.get(self.n_step)
        cur_beta = self.beta_scheduler.get(self.n_step)

        # 定义单个智能体的更新函数
        def worker(i):
            obs, acts, dones, Rs, Advs = self.trans_buffer_ls[i].sample_transition(R_ls[i])
            self.policy_ls[i].backward(self.sess, obs, acts, dones, Rs, Advs, cur_lr, cur_beta,
                                       summary_writer=summary_writer, global_step=global_step)

        # 创建多进程列表
        mps = []
        # 为每个智能体创建独立进程
        for i in range(self.n_agent):
            p = mp.Process(target=worker, args=(i))
            p.start()
            mps.append(p)
        for p in mps:
            p.join()


    def reset(self):
        # 遍历所有智能体的策略网络，重置内部状态（如LSTM的隐藏状态）
        for policy in self.policy_ls:
            policy._reset()

    #经验收集
    def add_transition(self, obs, actions, rewards, values, done):
        # 奖励归一化与裁剪（与A2C相同）
        if (self.reward_norm):
            rewards = rewards / self.reward_norm
        if self.reward_clip:
            rewards = np.clip(rewards, -self.reward_clip, self.reward_clip)
        for i in range(self.n_agent):
            # 第i个智能体的状态。。。（done标记全局共享）
            self.trans_buffer_ls[i].add_transition(obs[i], actions[i],
                                                   rewards[i], values[i], done)

#论文核心智能体模型MA2C
class MA2C(IA2C):
    #通过main看MA2C参数含义！
    def __init__(self, n_s_ls, n_a_ls, n_w_ls, n_f_ls, total_step,
                 model_config, seed=0):
        self.name = 'ma2c'
        self.agents = []
        self.n_agent = len(n_s_ls)
        # 奖励处理参数（与IA2C相同）
        self.reward_clip = model_config.getfloat('reward_clip')
        self.reward_norm = model_config.getfloat('reward_norm')
        # 环境参数列表（新增n_f_ls）
        self.n_s_ls = n_s_ls# 各智能体的总状态维度
        self.n_a_ls = n_a_ls# 各智能体的动作空间维度
        self.n_f_ls = n_f_ls# 各智能体的邻居特征维度（用于协作）？
        self.n_w_ls = n_w_ls# 各智能体的等待时间特征维度（时序特征）？
        self.n_step = model_config.getint('batch_size')
        # init tf
        tf.reset_default_graph()
        tf.set_random_seed(seed)
        config = tf.ConfigProto(allow_soft_placement=True)
        self.sess = tf.Session(config=config)
        # 为每个智能体创建策略网络（关键改动）
        self.policy_ls = []
        for i, (n_s, n_a, n_w, n_f) in enumerate(zip(self.n_s_ls, self.n_a_ls, self.n_w_ls, self.n_f_ls)):
            # agent_name is needed to differentiate multi-agents
            # 初始化策略网络（使用FPLstmACPolicy，支持邻居特征融合）
            # # n_s - n_f - n_w输入基础状态维度：总状态 - 邻居特征 - 等待特征
            self.policy_ls.append(self._init_policy(n_s - n_f - n_w, n_a, n_w, n_f, model_config,
                                                    agent_name='{:d}a'.format(i)))# 智能体唯一标识符（如 "0a"）
        self.saver = tf.train.Saver(max_to_keep=5)
        if total_step:
            # training
            self.total_step = total_step
            self._init_scheduler(model_config)
            self._init_train(model_config)
        self.sess.run(tf.global_variables_initializer())


class IQL(A2C):
    def __init__(self, n_s_ls, n_a_ls, n_w_ls, total_step, model_config, seed=0, model_type='dqn'):
        self.name = 'iql'
        self.model_type = model_type
        self.agents = []
        self.n_agent = len(n_s_ls)
        self.reward_clip = model_config.getfloat('reward_clip')
        self.reward_norm = model_config.getfloat('reward_norm')
        self.n_s_ls = n_s_ls
        self.n_a_ls = n_a_ls
        self.n_w_ls = n_w_ls
        self.n_step = model_config.getint('batch_size')
        # init tf
        tf.reset_default_graph()
        tf.set_random_seed(seed)
        config = tf.ConfigProto(allow_soft_placement=True)
        self.sess = tf.Session(config=config)
        self.policy_ls = []
        for i, (n_s, n_a, n_w) in enumerate(zip(self.n_s_ls, self.n_a_ls, self.n_w_ls)):
            # agent_name is needed to differentiate multi-agents
            self.policy_ls.append(self._init_policy(n_s, n_a, n_w, model_config,
                                                    agent_name='{:d}a'.format(i)))
        self.saver = tf.train.Saver(max_to_keep=5)
        if total_step:
            # training
            self.total_step = total_step
            self._init_scheduler(model_config)
            self._init_train(model_config)
        self.cur_step = 0
        self.sess.run(tf.global_variables_initializer())

    def _init_policy(self, n_s, n_a, n_w, model_config, agent_name=None):
        if self.model_type == 'dqn':
            n_h = model_config.getint('num_h')
            n_fc = model_config.getint('num_fc')
            policy = DeepQPolicy(n_s - n_w, n_a, n_w, self.n_step, n_fc0=n_fc, n_fc=n_h,
                                 name=agent_name)
        else:
            policy = LRQPolicy(n_s, n_a, self.n_step, name=agent_name)
        return policy

    def _init_scheduler(self, model_config):
        lr_init = model_config.getfloat('lr_init')
        lr_decay = model_config.get('lr_decay')
        eps_init = model_config.getfloat('epsilon_init')
        eps_decay = model_config.get('epsilon_decay')
        if lr_decay == 'constant':
            self.lr_scheduler = Scheduler(lr_init, decay=lr_decay)
        else:
            lr_min = model_config.getfloat('lr_min')
            self.lr_scheduler = Scheduler(lr_init, lr_min, self.total_step, decay=lr_decay)
        if eps_decay == 'constant':
            self.eps_scheduler = Scheduler(eps_init, decay=eps_decay)
        else:
            eps_min = model_config.getfloat('epsilon_min')
            eps_ratio = model_config.getfloat('epsilon_ratio')
            self.eps_scheduler = Scheduler(eps_init, eps_min, self.total_step * eps_ratio,
                                           decay=eps_decay)

    def _init_train(self, model_config):
        # init loss
        max_grad_norm = model_config.getfloat('max_grad_norm')
        gamma = model_config.getfloat('gamma')
        buffer_size = model_config.getfloat('buffer_size')
        self.trans_buffer_ls = []
        for i in range(self.n_agent):
            self.policy_ls[i].prepare_loss(max_grad_norm, gamma)
            self.trans_buffer_ls.append(ReplayBuffer(buffer_size, self.n_step))

    def backward(self, summary_writer=None, global_step=None):
        cur_lr = self.lr_scheduler.get(self.n_step)
        if self.trans_buffer_ls[0].size < self.trans_buffer_ls[0].batch_size:
            return
        for i in range(self.n_agent):
            for k in range(10):
                obs, acts, next_obs, rs, dones = self.trans_buffer_ls[i].sample_transition()
                if i == 0:
                    self.policy_ls[i].backward(self.sess, obs, acts, next_obs, dones, rs, cur_lr,
                                               summary_writer=summary_writer,
                                               global_step=global_step + k)
                else:
                    self.policy_ls[i].backward(self.sess, obs, acts, next_obs, dones, rs, cur_lr)

    def forward(self, obs, mode='act', stochastic=False):
        if mode == 'explore':
            eps = self.eps_scheduler.get(1)
        action = []
        qs_ls = []
        for i in range(self.n_agent):
            qs = self.policy_ls[i].forward(self.sess, obs[i])
            if (mode == 'explore') and (np.random.random() < eps):
                action.append(np.random.randint(self.n_a_ls[i]))
            else:
                if not stochastic:
                    action.append(np.argmax(qs))
                else:
                    qs = qs / np.sum(qs)
                    action.append(np.random.choice(np.arange(len(qs)), p=qs))
            qs_ls.append(qs)
        return action, qs_ls

    def reset(self):
        # do nothing
        return

    def add_transition(self, obs, actions, rewards, next_obs, done):
        if (self.reward_norm):
            rewards = rewards / self.reward_norm
        if self.reward_clip:
            rewards = np.clip(rewards, -self.reward_clip, self.reward_clip)
        for i in range(self.n_agent):
            self.trans_buffer_ls[i].add_transition(obs[i], actions[i],
                                                   rewards[i], next_obs[i], done)
