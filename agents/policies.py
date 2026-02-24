import numpy as np
import tensorflow as tf
from agents.utils import *
import bisect

#基础策略类
class ACPolicy:
    #初始化方法
    def __init__(self, n_a, n_s, n_step, policy_name, agent_name):
        self.name = policy_name
        if agent_name is not None:
            # for multi-agent system 如果是多智能体系统，为每个agent单独命名
            self.name += '_' + str(agent_name)
        self.n_a = n_a# 动作空间的维度
        self.n_s = n_s# 状态空间的维度
        self.n_step = n_step# 每个训练周期内的步数

    def forward(self, ob, *_args, **_kwargs):
        #此方法负责将环境状态 (ob) 输入到策略网络中，输出动作概率分布 (π) 和状态值 (V)。
        #该方法是一个抽象方法 (NotImplementedError 表明子类需重写该方法)。
        raise NotImplementedError()

    def _build_out_net(self, h, out_type):
        #h: 表示输入的特征。
        if out_type == 'pi':
            pi = fc(h, out_type, self.n_a, act=tf.nn.softmax)# 输出动作概率分布
            return tf.squeeze(pi)
        else:
            v = fc(h, out_type, 1, act=lambda x: x)# 输出状态值
            return tf.squeeze(v)

    def _get_forward_outs(self, out_type):
        #根据 out_type 返回策略 (π) 和/或值 (V) 输出。
        outs = []
        if 'p' in out_type:
            outs.append(self.pi)
        if 'v' in out_type:
            outs.append(self.v)
        return outs

    def _return_forward_outs(self, out_values):
        if len(out_values) == 1:
            return out_values[0]
        return out_values

    #核心损失函数
    def prepare_loss(self, v_coef, max_grad_norm, alpha, epsilon):
        self.A = tf.placeholder(tf.int32, [self.n_step])#A：表示实际选择的动作。
        self.ADV = tf.placeholder(tf.float32, [self.n_step])#ADV：优势函数 (Advantage) — 用于衡量实际动作与策略网络预测值的偏差。
        self.R = tf.placeholder(tf.float32, [self.n_step])#R：每个时间步上的真实奖励值。
        self.entropy_coef = tf.placeholder(tf.float32, [])#entropy_coef：熵系数，用于调整熵的权重，平衡探索和利用。
        A_sparse = tf.one_hot(self.A, self.n_a)## 将动作转换为one-hot（独热编码）形式
        log_pi = tf.log(tf.clip_by_value(self.pi, 1e-10, 1.0))# 避免log(0)错误
        entropy = -tf.reduce_sum(self.pi * log_pi, axis=1)#计算熵
        #熵损失、策略损失和值损失
        entropy_loss = -tf.reduce_mean(entropy) * self.entropy_coef
        #entropy_loss：熵损失，鼓励更平滑的概率分布，避免策略过于自信。
        policy_loss = -tf.reduce_mean(tf.reduce_sum(log_pi * A_sparse, axis=1) * self.ADV)
        #policy_loss：策略损失，基于策略梯度优化，利用 ADV 调整动作选择。
        value_loss = tf.reduce_mean(tf.square(self.R - self.v)) * 0.5 * v_coef
        #value_loss：值损失，衡量预测的值函数 (V) 与真实奖励 (R) 的误差。
        self.loss = policy_loss + value_loss + entropy_loss
        #最终损失函数 (self.loss) 将三者加权组合。

        #梯度计算与优化器
        wts = tf.trainable_variables(scope=self.name)#wts 用于存储当前策略网络的所有可训练参数。
        #这些参数随后会被用于计算梯度 (grads = tf.gradients(self.loss, wts))，并通过优化器 (self.optimizer.apply_gradients(...)) 进行更新。
        grads = tf.gradients(self.loss, wts)#tf.gradients()：计算损失对参数的梯度。
        if max_grad_norm > 0:
            grads, self.grad_norm = tf.clip_by_global_norm(grads, max_grad_norm)#tf.clip_by_global_norm()：防止梯度爆炸。
        self.lr = tf.placeholder(tf.float32, [])
        self.optimizer = tf.train.RMSPropOptimizer(learning_rate=self.lr, decay=alpha,
                                                   epsilon=epsilon)#RMSPropOptimizer：自适应学习率优化器，控制参数更新。
        self._train = self.optimizer.apply_gradients(list(zip(grads, wts)))#使用 apply_gradients() 更新模型参数。

        # monitor training监控与日志
        if self.name.endswith('_0a'):
            summaries = []
            # summaries.append(tf.summary.scalar('loss/%s_entropy_loss' % self.name, entropy_loss))
            summaries.append(tf.summary.scalar('loss/%s_policy_loss' % self.name, policy_loss))
            summaries.append(tf.summary.scalar('loss/%s_value_loss' % self.name, value_loss))
            summaries.append(tf.summary.scalar('loss/%s_total_loss' % self.name, self.loss))
            # summaries.append(tf.summary.scalar('train/%s_lr' % self.name, self.lr))
            # summaries.append(tf.summary.scalar('train/%s_entropy_beta' % self.name, self.entropy_coef))
            summaries.append(tf.summary.scalar('train/%s_gradnorm' % self.name, self.grad_norm))
            self.summary = tf.summary.merge(summaries)

#单智能体使用的策略
class LstmACPolicy(ACPolicy):
    def __init__(self, n_s, n_a, n_w, n_step, n_fc_wave=128, n_fc_wait=32, n_lstm=64, name=None):
        super().__init__(n_a, n_s, n_step, 'lstm', name)
        self.n_lstm = n_lstm
        self.n_fc_wait = n_fc_wait
        self.n_fc_wave = n_fc_wave
        self.n_w = n_w
        #ob_fw / ob_bw：前向/反向传播时的观测状态（包括状态和等待队列信息）
        #done_fw / done_bw：指示当前步是否为结束状态
        #states：LSTM 的隐藏状态（2 个状态对应 pi 和 v 两个网络的状态）
        self.ob_fw = tf.placeholder(tf.float32, [1, n_s + n_w]) # forward 1-step
        self.done_fw = tf.placeholder(tf.float32, [1])
        self.ob_bw = tf.placeholder(tf.float32, [n_step, n_s + n_w]) # backward n-step
        self.done_bw = tf.placeholder(tf.float32, [n_step])
        self.states = tf.placeholder(tf.float32, [2, n_lstm * 2])
        with tf.variable_scope(self.name):
            # pi and v use separate nets
            self.pi_fw, pi_state = self._build_net('forward', 'pi')
            self.v_fw, v_state = self._build_net('forward', 'v')
            pi_state = tf.expand_dims(pi_state, 0)
            v_state = tf.expand_dims(v_state, 0)
            self.new_states = tf.concat([pi_state, v_state], 0)
        with tf.variable_scope(self.name, reuse=True):
            self.pi, _ = self._build_net('backward', 'pi')
            self.v, _ = self._build_net('backward', 'v')
        self._reset()

    def _build_net(self, in_type, out_type):
        #根据 in_type 选择正确的输入占位符和结束标志（数据流动选择，是前向传播还是反向传播）
        if in_type == 'forward':
            ob = self.ob_fw
            done = self.done_fw
        else:
            ob = self.ob_bw
            done = self.done_bw
        #LSTM 状态选择
        if out_type == 'pi':
            states = self.states[0]
        else:
            states = self.states[1]

        #特征提取网络
        #如果 n_w == 0，直接将输入送入全连接层
        #否则，将输入拆分为状态特征 (h0) 和等待特征 (h1)，再拼接在一起
        if self.n_w == 0:
            #self.n_w 表示等待时间相关的特征数量（n_w = 0 表示没有等待时间特征）？要进一步弄清self的有关属性
            h = fc(ob, out_type + '_fcw', self.n_fc_wave)
        else:
            #在 self.n_w > 0 时，意味着输入 ob 包含两种不同类型的特征：
            #✅ ob[:, :self.n_s] — 提取第 0 列到第 n_s - 1 列的特征（交通流量等环境特征）
            #✅ ob[:, self.n_s:] — 提取第 n_s 列到最后一列的特征（等待时间等特定特征）
            h0 = fc(ob[:, :self.n_s], out_type + '_fcw', self.n_fc_wave)
            h1 = fc(ob[:, self.n_s:], out_type + '_fct', self.n_fc_wait)#切片语法ob[:, self.n_s:] 表示从第 n_s 列到最后一列
            h = tf.concat([h0, h1], 1)

        #LSTM 层及输出层
        h, new_states = lstm(h, done, states, out_type + '_lstm')
        out_val = self._build_out_net(h, out_type)
        return out_val, new_states

    def _reset(self):
        # forget the cumulative states every cum_step
        self.states_fw = np.zeros((2, self.n_lstm * 2), dtype=np.float32)
        self.states_bw = np.zeros((2, self.n_lstm * 2), dtype=np.float32)

    def forward(self, sess, ob, done, out_type='pv'):
        outs = self._get_forward_outs(out_type)
        # update state only when p is called
        #两个都是if ‘p’，可能有错？
        if 'p' in out_type:
            outs.append(self.new_states)
        out_values = sess.run(outs, {self.ob_fw:np.array([ob]),
                                     self.done_fw:np.array([done]),
                                     self.states:self.states_fw})
        if 'p' in out_type:
            self.states_fw = out_values[-1]
            out_values = out_values[:-1]
        return self._return_forward_outs(out_values)

    def backward(self, sess, obs, acts, dones, Rs, Advs, cur_lr, cur_beta,
                 summary_writer=None, global_step=None):
        #检查 summary_writer 是否存在，存在就既要训练，也要记录日志信息；否则，只进行训练
        if summary_writer is None:
            ops = self._train
        else:
            ops = [self.summary, self._train]

        #sess.run() 会同时更新策略网络和值函数网络的参数，并返回 outs 结果。
        outs = sess.run(ops,
                        {self.ob_bw: obs,
                         self.done_bw: dones,#传入终止标志 dones（指示是否为 episode 结束）
                         self.states: self.states_bw,
                         self.A: acts,
                         self.ADV: Advs,
                         self.R: Rs,
                         self.lr: cur_lr,#cur_lr：学习率
                         self.entropy_coef: cur_beta})#cur_beta：熵系数（控制策略的探索程度）
        self.states_bw = np.copy(self.states_fw)
        if summary_writer is not None:
            summary_writer.add_summary(outs[0], global_step=global_step)

    #获取前向输出
    def _get_forward_outs(self, out_type):
        outs = []
        if 'p' in out_type:
            outs.append(self.pi_fw)
        if 'v' in out_type:
            outs.append(self.v_fw)
        return outs

#多智能体使用策略
class FPLstmACPolicy(LstmACPolicy):
    def __init__(self, n_s, n_a, n_w, n_f, n_step, n_fc_wave=128, n_fc_wait=32, n_fc_fp=32, n_lstm=64, name=None):
        #新增特征n-f
        ACPolicy.__init__(self, n_a, n_s, n_step, 'fplstm', name)
        self.n_lstm = n_lstm
        self.n_fc_wave = n_fc_wave
        self.n_fc_wait = n_fc_wait
        self.n_fc_fp = n_fc_fp
        self.n_w = n_w
        self.ob_fw = tf.placeholder(tf.float32, [1, n_s + n_w + n_f]) # forward 1-step
        self.done_fw = tf.placeholder(tf.float32, [1])
        self.ob_bw = tf.placeholder(tf.float32, [n_step, n_s + n_w + n_f]) # backward n-step
        self.done_bw = tf.placeholder(tf.float32, [n_step])
        #self.states：存储 LSTM 的隐藏状态（h_t）和细胞状态（c_t）。
        self.states = tf.placeholder(tf.float32, [2, n_lstm * 2])
        with tf.variable_scope(self.name):
            # pi and v use separate nets
            #pi_state 和 v_state 是 LSTM 的状态输出
            #self.pi_fw 和 self.v_fw 分别表示策略网络 (π) 和价值网络 (v) 的输出
            self.pi_fw, pi_state = self._build_net('forward', 'pi')
            self.v_fw, v_state = self._build_net('forward', 'v')
            pi_state = tf.expand_dims(pi_state, 0)# tf.expand_dims 将其维度扩展，以便于后续拼接
            v_state = tf.expand_dims(v_state, 0)
            self.new_states = tf.concat([pi_state, v_state], 0)
        #复用网络状态参数由于 forward() 和 backward() 共用参数，故使用 reuse=True 复用变量
        with tf.variable_scope(self.name, reuse=True):
            self.pi, _ = self._build_net('backward', 'pi')
            self.v, _ = self._build_net('backward', 'v')
        self._reset()

    def _build_net(self, in_type, out_type):
        if in_type == 'forward':
            ob = self.ob_fw
            done = self.done_fw
        else:
            ob = self.ob_bw
            done = self.done_bw
        if out_type == 'pi':
            states = self.states[0]
        else:
            states = self.states[1]
        h0 = fc(ob[:, :self.n_s], out_type + '_fcw', self.n_fc_wave)
        #h1 提取新增特征（n_f）
        h1 = fc(ob[:, (self.n_s + self.n_w):], out_type + '_fcf', self.n_fc_fp)
        if self.n_w == 0:#如果 n_w == 0（无等待特征），仅拼接 h0 和 h1
            h = tf.concat([h0, h1], 1)
        else:#否则，还要将 h2（等待特征）拼接进去
            #fc() 通常是一个定义了全连接层（fully connected layer）操作的函数。
            #它的参数通常包括输入数据、层的名称（在这里由 out_type + '_fcw' 动态生成）和该层的输出维度（这里是 self.n_fc_wave）。
            h2 = fc(ob[:, self.n_s: (self.n_s + self.n_w)], out_type + '_fct', self.n_fc_wait)
            h = tf.concat([h0, h1, h2], 1)
        h, new_states = lstm(h, done, states, out_type + '_lstm')
        out_val = self._build_out_net(h, out_type)
        return out_val, new_states

#新增GRU版本
class FPGruACPolicy(LstmACPolicy):
    def _reset(self):

        # GRU 只有一个隐状态 h，所以不需要 * 2
        # 保持变量名 states_fw 和 states_bw 与父类一致，防止外部调用报错
        self.states_fw = np.zeros((2, self.n_lstm), dtype=np.float32)
        self.states_bw = np.zeros((2, self.n_lstm), dtype=np.float32)

    def __init__(self, n_s, n_a, n_w, n_f, n_step, n_fc_wave=128, n_fc_wait=32, n_fc_fp=32, n_lstm=64, name=None):
        ACPolicy.__init__(self, n_a, n_s, n_step, 'fpgru', name)
        self.n_lstm = n_lstm  # 这里其实是 n_hidden，为保持变量名一致未改名
        self.n_fc_wave = n_fc_wave
        self.n_fc_wait = n_fc_wait
        self.n_fc_fp = n_fc_fp
        self.n_w = n_w
        self.ob_fw = tf.placeholder(tf.float32, [1, n_s + n_w + n_f])
        self.done_fw = tf.placeholder(tf.float32, [1])
        self.ob_bw = tf.placeholder(tf.float32, [n_step, n_s + n_w + n_f])
        self.done_bw = tf.placeholder(tf.float32, [n_step])

        # 【修改点1】GRU 只有一个状态，不需要 * 2
        self.states = tf.placeholder(tf.float32, [2, n_lstm])

        with tf.variable_scope(self.name):
            # 【修改点2】调用 _build_net 时，内部会使用 gru
            self.pi_fw, pi_state = self._build_net('forward', 'pi')
            self.v_fw, v_state = self._build_net('forward', 'v')

            pi_state = tf.expand_dims(pi_state, 0)
            v_state = tf.expand_dims(v_state, 0)
            self.new_states = tf.concat([pi_state, v_state], 0)

        with tf.variable_scope(self.name, reuse=True):
            self.pi, _ = self._build_net('backward', 'pi')
            self.v, _ = self._build_net('backward', 'v')
        self._reset()



    def _build_net(self, in_type, out_type):
        if in_type == 'forward':
            ob = self.ob_fw
            done = self.done_fw
        else:
            ob = self.ob_bw
            done = self.done_bw

        # 获取对应的初始状态
        if out_type == 'pi':
            states = self.states[0]
        else:
            states = self.states[1]

        # 特征提取层 (FC) - 保持不变
        h0 = fc(ob[:, :self.n_s], out_type + '_fcw', self.n_fc_wave)
        h1 = fc(ob[:, (self.n_s + self.n_w):], out_type + '_fcf', self.n_fc_fp)
        if self.n_w == 0:
            h = tf.concat([h0, h1], 1)
        else:
            h2 = fc(ob[:, self.n_s: (self.n_s + self.n_w)], out_type + '_fct', self.n_fc_wait)
            h = tf.concat([h0, h1, h2], 1)

        # 【修改点3】使用 gru 函数 (函数定义见下方)
        h, new_states = gru(h, done, states, out_type + '_gru', self.n_lstm)

        out_val = self._build_out_net(h, out_type)
        return out_val, new_states

#新增RNN版本
class FPRnnACPolicy(LstmACPolicy):
    def _reset(self):

        # RNN 也只有一个隐状态 h，不需要 * 2
        self.states_fw = np.zeros((2, self.n_lstm), dtype=np.float32)
        self.states_bw = np.zeros((2, self.n_lstm), dtype=np.float32)

    def __init__(self, n_s, n_a, n_w, n_f, n_step, n_fc_wave=128, n_fc_wait=32, n_fc_fp=32, n_lstm=64, name=None):
        ACPolicy.__init__(self, n_a, n_s, n_step, 'fprnn', name)
        # ... (中间变量初始化同上) ...
        self.n_lstm = n_lstm  # 这里其实是 n_hidden，为保持变量名一致未改名
        self.n_fc_wave = n_fc_wave
        self.n_fc_wait = n_fc_wait
        self.n_fc_fp = n_fc_fp
        self.n_w = n_w
        self.ob_fw = tf.placeholder(tf.float32, [1, n_s + n_w + n_f])
        self.done_fw = tf.placeholder(tf.float32, [1])
        self.ob_bw = tf.placeholder(tf.float32, [n_step, n_s + n_w + n_f])
        self.done_bw = tf.placeholder(tf.float32, [n_step])

        # 【修改点1】RNN 只有一个状态，不需要 * 2
        self.states = tf.placeholder(tf.float32, [2, n_lstm])

        with tf.variable_scope(self.name):
            self.pi_fw, pi_state = self._build_net('forward', 'pi')
            self.v_fw, v_state = self._build_net('forward', 'v')
            pi_state = tf.expand_dims(pi_state, 0)
            v_state = tf.expand_dims(v_state, 0)
            self.new_states = tf.concat([pi_state, v_state], 0)


        with tf.variable_scope(self.name, reuse=True):
            self.pi, _ = self._build_net('backward', 'pi')
            self.v, _ = self._build_net('backward', 'v')
        self._reset()

    def _build_net(self, in_type, out_type):
        if in_type == 'forward':
            ob = self.ob_fw
            done = self.done_fw
        else:
            ob = self.ob_bw
            done = self.done_bw

        # 获取对应的初始状态
        if out_type == 'pi':
            states = self.states[0]
        else:
            states = self.states[1]

        # 特征提取层 (FC) - 保持不变
        h0 = fc(ob[:, :self.n_s], out_type + '_fcw', self.n_fc_wave)
        h1 = fc(ob[:, (self.n_s + self.n_w):], out_type + '_fcf', self.n_fc_fp)
        if self.n_w == 0:
            h = tf.concat([h0, h1], 1)
        else:
            h2 = fc(ob[:, self.n_s: (self.n_s + self.n_w)], out_type + '_fct', self.n_fc_wait)
            h = tf.concat([h0, h1, h2], 1)

        # 【修改点2】使用 basic_rnn 函数
        h, new_states = basic_rnn(h, done, states, out_type + '_rnn', self.n_lstm)

        out_val = self._build_out_net(h, out_type)
        return out_val, new_states

class FcACPolicy(ACPolicy):
    def __init__(self, n_s, n_a, n_w, n_step, n_fc_wave=128, n_fc_wait=32, n_lstm=64, name=None):
        super().__init__(n_a, n_s, n_step, 'fc', name)
        self.n_fc_wave = n_fc_wave
        self.n_fc_wait = n_fc_wait
        self.n_fc = n_lstm
        self.n_w = n_w
        self.obs = tf.placeholder(tf.float32, [None, n_s + n_w])
        with tf.variable_scope(self.name):
            # pi and v use separate nets
            self.pi = self._build_net('pi')
            self.v = self._build_net('v')

    def _build_net(self, out_type):
        if self.n_w == 0:
            h = fc(self.obs, out_type + '_fcw', self.n_fc_wave)
        else:
            h0 = fc(self.obs[:, :self.n_s], out_type + '_fcw', self.n_fc_wave)
            h1 = fc(self.obs[:, self.n_s:], out_type + '_fct', self.n_fc_wait)
            h = tf.concat([h0, h1], 1)
        h = fc(h, out_type + '_fc', self.n_fc)
        return self._build_out_net(h, out_type)

    def forward(self, sess, ob, done, out_type='pv'):
        outs = self._get_forward_outs(out_type)
        out_values = sess.run(outs, {self.obs: np.array([ob])})
        return self._return_forward_outs(out_values)

    def backward(self, sess, obs, acts, dones, Rs, Advs, cur_lr, cur_beta,
                 summary_writer=None, global_step=None):
        if summary_writer is None:
            ops = self._train
        else:
            ops = [self.summary, self._train]
        outs = sess.run(ops,
                        {self.obs: obs,
                         self.A: acts,
                         self.ADV: Advs,
                         self.R: Rs,
                         self.lr: cur_lr,
                         self.entropy_coef: cur_beta})
        if summary_writer is not None:
            summary_writer.add_summary(outs[0], global_step=global_step)

#这个方法没有被调用所以报错也没事(self.ob)
class FPFcACPolicy(FcACPolicy):
    def __init__(self, n_s, n_a, n_w, n_f, n_step, n_fc_wave=128, n_fc_wait=32, n_fc_fp=32, n_lstm=64, name=None):
        ACPolicy.__init__(self, n_a, n_s, n_step, 'fpfc', name)
        self.n_fc_wave = n_fc_wave
        self.n_fc_wait = n_fc_wait
        self.n_fc_fp = n_fc_fp
        self.n_fc = n_lstm
        self.n_w = n_w
        self.obs = tf.placeholder(tf.float32, [None, n_s + n_w + n_f])
        with tf.variable_scope(self.name):
            # pi and v use separate nets
            self.pi = self._build_net('pi')
            self.v = self._build_net('v')

    def _build_net(self, out_type):
        h0 = fc(ob[:, :self.n_s], out_type + '_fcw', self.n_fc_wave)
        h1 = fc(ob[:, (self.n_s + self.n_w):], out_type + '_fcf', self.n_fc_fp)
        if self.n_w == 0:
            h = tf.concat([h0, h1], 1)
        else:
            h2 = fc(ob[:, self.n_s: (self.n_s + self.n_w)], out_type + '_fct', self.n_fc_wait)
            h = tf.concat([h0, h1, h2], 1)
        h = fc(h, out_type + '_fc', self.n_fc)
        return self._build_out_net(h, out_type)


class QPolicy:
    def __init__(self, n_a, n_s, n_step, policy_name, agent_name):
        self.name = policy_name
        if agent_name is not None:
            # for multi-agent system
            self.name += '_' + str(agent_name)
        self.n_a = n_a
        self.n_s = n_s
        self.n_step = n_step

    def forward(self, ob, *_args, **_kwargs):
        raise NotImplementedError()

    def _build_fc_net(self, h, n_fc_ls):
        for i, n_fc in enumerate(n_fc_ls):
            h = fc(h, 'q_fc_%d' % i, n_fc)
        q = fc(h, 'q', self.n_a, act=lambda x: x)
        return tf.squeeze(q)

    def _build_net(self):
        raise NotImplementedError()

    def prepare_loss(self, max_grad_norm, gamma):
        self.A = tf.placeholder(tf.int32, [self.n_step])
        self.S1 = tf.placeholder(tf.float32, [self.n_step, self.n_s + self.n_w])
        self.R = tf.placeholder(tf.float32, [self.n_step])
        self.DONE = tf.placeholder(tf.bool, [self.n_step])
        A_sparse = tf.one_hot(self.A, self.n_a)

        # backward
        with tf.variable_scope(self.name + '_q', reuse=True):
            q0s = self._build_net(self.S)
            q0 = tf.reduce_sum(q0s * A_sparse, axis=1)
        with tf.variable_scope(self.name + '_q', reuse=True):
            q1s = self._build_net(self.S1)
            q1 = tf.reduce_max(q1s, axis=1)
        tq = tf.stop_gradient(tf.where(self.DONE, self.R, self.R + gamma * q1))
        self.loss = tf.reduce_mean(tf.square(q0 - tq))

        wts = tf.trainable_variables(scope=self.name)
        grads = tf.gradients(self.loss, wts)
        if max_grad_norm > 0:
            grads, self.grad_norm = tf.clip_by_global_norm(grads, max_grad_norm)
        self.lr = tf.placeholder(tf.float32, [])
        self.optimizer = tf.train.AdamOptimizer(learning_rate=self.lr)
        self._train = self.optimizer.apply_gradients(list(zip(grads, wts)))
        # monitor training
        if self.name.endswith('_0a'):
            summaries = []
            summaries.append(tf.summary.scalar('train/%s_loss' % self.name, self.loss))
            summaries.append(tf.summary.scalar('train/%s_q' % self.name, tf.reduce_mean(q0)))
            summaries.append(tf.summary.scalar('train/%s_tq' % self.name, tf.reduce_mean(tq)))
            summaries.append(tf.summary.scalar('train/%s_gradnorm' % self.name, self.grad_norm))
            self.summary = tf.summary.merge(summaries)


class DeepQPolicy(QPolicy):
    def __init__(self, n_s, n_a, n_w, n_step, n_fc0=128, n_fc=64, name=None):
        super().__init__(n_a, n_s, n_step, 'dqn', name)
        self.n_fc = n_fc
        self.n_fc0 = n_fc0
        self.n_w = n_w
        self.S = tf.placeholder(tf.float32, [None, n_s + n_w])
        with tf.variable_scope(self.name + '_q'):
            self.qvalues = self._build_net(self.S)

    def _build_net(self, S):
        if self.n_w == 0:
            h = fc(S, 'q_fcw', self.n_fc0)
        else:
            h0 = fc(S[:, :self.n_s], 'q_fcw', self.n_fc0)
            h1 = fc(S[:, self.n_s:], 'q_fct', self.n_fc0 / 4)
            h = tf.concat([h0, h1], 1)
        return self._build_fc_net(h, [self.n_fc])

    def forward(self, sess, ob):
        return sess.run(self.qvalues, {self.S: np.array([ob])})

    def backward(self, sess, obs, acts, next_obs, dones, rs, cur_lr,
                 summary_writer=None, global_step=None):
        if summary_writer is None:
            ops = self._train
        else:
            ops = [self.summary, self._train]
        outs = sess.run(ops,
                        {self.S: obs,
                         self.A: acts,
                         self.S1: next_obs,
                         self.DONE: dones,
                         self.R: rs,
                         self.lr: cur_lr})
        if summary_writer is not None:
            summary_writer.add_summary(outs[0], global_step=global_step)


class LRQPolicy(DeepQPolicy):
    def __init__(self, n_s, n_a, n_step, name=None):
        QPolicy.__init__(self, n_a, n_s, n_step, 'lr', name)
        self.S = tf.placeholder(tf.float32, [None, n_s])
        self.n_w = 0
        with tf.variable_scope(self.name + '_q'):
            self.qvalues = self._build_net(self.S)

    def _build_net(self, S):
        return self._build_fc_net(S, [])
