import numpy as np
import random
import tensorflow as tf

"""
initializers
"""
DEFAULT_SCALE = np.sqrt(2)
DEFAULT_MODE = 'fan_in'

def ortho_init(scale=DEFAULT_SCALE, mode=None):
    def _ortho_init(shape, dtype, partition_info=None):
        # lasagne ortho init for tf
        shape = tuple(shape)
        if len(shape) == 2: # fc: in, out
            flat_shape = shape
        elif (len(shape) == 3) or (len(shape) == 4): # 1d/2dcnn: (in_h), in_w, in_c, out
            flat_shape = (np.prod(shape[:-1]), shape[-1])
        a = np.random.standard_normal(flat_shape)
        u, _, v = np.linalg.svd(a, full_matrices=False)
        q = u if u.shape == flat_shape else v # pick the one with the correct shape
        q = q.reshape(shape)
        return (scale * q).astype(np.float32)
    return _ortho_init


def norm_init(scale=DEFAULT_SCALE, mode=DEFAULT_MODE):
    def _norm_init(shape, dtype, partition_info=None):
        shape = tuple(shape)
        if len(shape) == 2:
            n_in = shape[0]
        elif (len(shape) == 3) or (len(shape) == 4):
            n_in = np.prod(shape[:-1])
        a = np.random.standard_normal(shape)
        if mode == 'fan_in':
            n = n_in
        elif mode == 'fan_out':
            n = shape[-1]
        elif mode == 'fan_avg':
            n = 0.5 * (n_in + shape[-1])
        return (scale * a / np.sqrt(n)).astype(np.float32)

DEFAULT_METHOD = ortho_init
"""
layers
"""
def conv(x, scope, n_out, f_size, stride=1, pad='VALID', f_size_w=None, act=tf.nn.relu,
         conv_dim=1, init_scale=DEFAULT_SCALE, init_mode=None, init_method=DEFAULT_METHOD):
    with tf.variable_scope(scope):
        b = tf.get_variable("b", [n_out], initializer=tf.constant_initializer(0.0))
        if conv_dim == 1:
            n_c = x.shape[2].value
            w = tf.get_variable("w", [f_size, n_c, n_out],
                                initializer=init_method(init_scale, init_mode))
            z = tf.nn.conv1d(x, w, stride=stride, padding=pad) + b
        elif conv_dim == 2:
            n_c = x.shape[3].value
            if f_size_w is None:
                f_size_w = f_size
            w = tf.get_variable("w", [f_size, f_size_w, n_c, n_out],
                                initializer=init_method(init_scale, init_mode))
            z = tf.nn.conv2d(x, w, strides=[1, stride, stride, 1], padding=pad) + b
        return act(z)


def fc(x, scope, n_out, act=tf.nn.relu, init_scale=DEFAULT_SCALE,
       init_mode=DEFAULT_MODE, init_method=DEFAULT_METHOD):
    with tf.variable_scope(scope):
        n_in = x.shape[1].value
        #创建可训练的权重矩阵 w
        w = tf.get_variable("w", [n_in, n_out],
                            initializer=init_method(init_scale, init_mode))
        # 创建可训练的偏置项p，initializer=tf.constant_initializer(0.0) 表示将偏置项初始化为全零
        b = tf.get_variable("b", [n_out], initializer=tf.constant_initializer(0.0))
        z = tf.matmul(x, w) + b#加权和z=xW+b
        return act(z)

#batch_to_seq() 通常用于将批次数据转换成按时间步分割的序列数据
def batch_to_seq(x):
    n_step = x.shape[0].value
    if len(x.shape) == 1:
        x = tf.expand_dims(x, -1)
    return tf.split(axis=0, num_or_size_splits=n_step, value=x)

#将一个按时间步切分的序列 (Python 列表) 转换回一个完整的批次 (Batch) 数据。
def seq_to_batch(x):
    return tf.concat(axis=0, values=x)


def lstm(xs, dones, s, scope, init_scale=DEFAULT_SCALE, init_mode=DEFAULT_MODE,
         init_method=DEFAULT_METHOD):
    xs = batch_to_seq(xs)#将 xs 转换为按时间步分割的序列数据（列表形式），每个元素表示一个时间步的数据。
    # need dones to reset states
    dones = batch_to_seq(dones)
    #参数初始化
    n_in = xs[0].shape[1].value#输入特征数
    n_out = s.shape[0] // 2#输出特征数
    with tf.variable_scope(scope):
        #输入 x 的权重矩阵，形状 [n_in, n_out * 4]（对应 LSTM 的四个门：输入门、遗忘门、输出门、候选状态）。
        wx = tf.get_variable("wx", [n_in, n_out*4],
                             initializer=init_method(init_scale, init_mode))
        #隐藏状态 h 的权重矩阵，形状 [n_out, n_out * 4]
        wh = tf.get_variable("wh", [n_out, n_out*4],
                             initializer=init_method(init_scale, init_mode))
        #偏置项，形状 [n_out * 4]，用于四个门的偏置。
        b = tf.get_variable("b", [n_out*4], initializer=tf.constant_initializer(0.0))

    #状态初始化
    s = tf.expand_dims(s, 0)
    c, h = tf.split(axis=1, num_or_size_splits=2, value=s)#将 s 拆分为 c（细胞状态）和 h（隐藏状态）

    #LSTM主循环：遍历每个时间步的数据。
    #如果 done == 1，表示该时间步的序列结束，因此将 c 和 h 置零以清除历史状态。
    for ind, (x, done) in enumerate(zip(xs, dones)):
        c = c * (1-done)
        h = h * (1-done)
        z = tf.matmul(x, wx) + tf.matmul(h, wh) + b#将输入 x 和前一时间步的隐藏状态 h 经过全连接层加上偏置。
        i, f, o, u = tf.split(axis=1, num_or_size_splits=4, value=z)#将 z 分解成 4 个部分，对应：
        i = tf.nn.sigmoid(i)#（输入门）
        f = tf.nn.sigmoid(f)#（遗忘门）
        o = tf.nn.sigmoid(o)#（输出门）
        u = tf.tanh(u)#（候选状态）
        #细胞状态与隐藏状态更新
        c = f*c + i*u## 细胞状态
        h = o*tf.tanh(c)## 隐藏状态
        xs[ind] = h
    s = tf.concat(axis=1, values=[c, h])
    return seq_to_batch(xs), tf.squeeze(s)

#补充gru和basic-rnn
def gru(xs, dones, s, scope, init_scale=DEFAULT_SCALE, init_mode=DEFAULT_MODE,
        init_method=DEFAULT_METHOD):
    xs = batch_to_seq(xs)
    dones = batch_to_seq(dones)

    # 参数初始化
    n_in = xs[0].shape[1].value
    n_out = s.shape[0]

    with tf.variable_scope(scope):
        # 1. 更新门(z) 和 重置门(r) 的权重
        # wx (输入到门) 保持原有的初始化方法 (通常是 Xavier)
        wx_gates = tf.get_variable("wx_gates", [n_in, n_out * 2],
                                   initializer=init_method(init_scale, init_mode))

        # 【关键修改】wh (隐藏状态到门) 改为正交初始化
        # gain=1.0 对于 Sigmoid 门是安全的
        wh_gates = tf.get_variable("wh_gates", [n_out, n_out * 2],
                                   initializer=tf.orthogonal_initializer(gain=1.0))

        b_gates = tf.get_variable("b_gates", [n_out * 2],
                                  initializer=tf.constant_initializer(0.0))

        # 2. 候选隐藏状态 (h_hat) 的权重
        # wx (输入到候选) 保持原有初始化
        wx_cand = tf.get_variable("wx_cand", [n_in, n_out],
                                  initializer=init_method(init_scale, init_mode))

        # 【关键修改】wh (隐藏状态到候选) 改为正交初始化
        wh_cand = tf.get_variable("wh_cand", [n_out, n_out],
                                  initializer=tf.orthogonal_initializer(gain=1.0))

        b_cand = tf.get_variable("b_cand", [n_out],
                                 initializer=tf.constant_initializer(0.0))

    # 状态初始化
    h = tf.expand_dims(s, 0)

    # GRU 主循环
    for ind, (x, done) in enumerate(zip(xs, dones)):
        h = h * (1 - done)

        # 第一步：计算更新门 z 和重置门 r
        gates_val = tf.matmul(x, wx_gates) + tf.matmul(h, wh_gates) + b_gates
        r, z = tf.split(axis=1, num_or_size_splits=2, value=gates_val)

        r = tf.nn.sigmoid(r)
        z = tf.nn.sigmoid(z)

        # 第二步：计算候选隐藏状态 h_hat
        h_weighted = r * h
        cand_val = tf.matmul(x, wx_cand) + tf.matmul(h_weighted, wh_cand) + b_cand
        h_hat = tf.tanh(cand_val)

        # 第三步：最终状态更新
        h = (1 - z) * h + z * h_hat

        xs[ind] = h

    return seq_to_batch(xs), tf.squeeze(h)


def basic_rnn(xs, dones, s, scope, init_scale=DEFAULT_SCALE, init_mode=DEFAULT_MODE,
              init_method=DEFAULT_METHOD):
    xs = batch_to_seq(xs)
    dones = batch_to_seq(dones)

    # 参数初始化
    n_in = xs[0].shape[1].value
    n_out = s.shape[0]

    with tf.variable_scope(scope):
        # 输入权重 (保持不变)
        wx = tf.get_variable("wx", [n_in, n_out],
                             initializer=init_method(init_scale, init_mode))

        # 【关键修改】隐藏层权重 wh 改为正交初始化
        # 对于 Tanh 激活函数，通常 gain=1.0 或 sqrt(2) 是合适的，这里保守设为 1.0
        wh = tf.get_variable("wh", [n_out, n_out],
                             initializer=tf.orthogonal_initializer(gain=1.0))

        # 偏置
        b = tf.get_variable("b", [n_out], initializer=tf.constant_initializer(0.0))

    # 状态初始化
    h = tf.expand_dims(s, 0)

    # RNN 主循环
    for ind, (x, done) in enumerate(zip(xs, dones)):
        h = h * (1 - done)

        # 核心计算
        z = tf.matmul(x, wx) + tf.matmul(h, wh) + b

        # 如果依然出现 NaN，可以尝试在这里加一步 clip (可选)
        # z = tf.clip_by_value(z, -10.0, 10.0)

        h = tf.tanh(z)
        xs[ind] = h

    return seq_to_batch(xs), tf.squeeze(h)


def test_layers():
    print(tf.__version__)
    tf.reset_default_graph()
    sess = tf.Session()
    n_step = 5
    fc_x = tf.placeholder(tf.float32, [None, 10])
    lstm_x = tf.placeholder(tf.float32, [n_step, 2])
    lstm_done = tf.placeholder(tf.float32, [n_step])
    lstm_s = tf.placeholder(tf.float32, [20])
    conv1_x = tf.placeholder(tf.float32, [None, 8, 1])
    conv2_x = tf.placeholder(tf.float32, [None, 8, 8, 1])
    fc_out = fc(fc_x, 'fc', 10)
    lstm_out, lstm_ns = lstm(lstm_x, lstm_done, lstm_s, 'lstm')
    conv1_out = conv(conv1_x, 'conv1', 10, 4, conv_dim=1)
    conv2_out = conv(conv2_x, 'conv2', 10, 4, conv_dim=2)
    sess.run(tf.global_variables_initializer())
    inputs = {'fc': {fc_x:np.random.randn(n_step, 10)},
              'lstm_done': {lstm_x:np.zeros((n_step, 2)),
                            lstm_done:np.ones(n_step),
                            lstm_s:np.random.randn(20)},
              'lstm': {lstm_x:np.random.randn(n_step, 2),
                       lstm_done:np.zeros(n_step),
                       lstm_s:np.random.randn(20)},
              'conv1': {conv1_x:np.random.randn(n_step, 8, 1)},
              'conv2': {conv2_x:np.random.randn(n_step, 8, 8, 1)}}
    outputs = {'fc': [fc_out], 'lstm_done': [lstm_out, lstm_ns],
               'conv1': [conv1_out], 'conv2': [conv2_out],
               'lstm': [lstm_out, lstm_ns]}
    for scope in ['fc', 'lstm', 'conv1', 'conv2']:
        print(scope)
        wts = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=scope)
        for wt in wts:
            wt_val = wt.eval(sess)
            print(wt_val.shape)
            print(np.mean(wt_val), np.std(wt_val), np.min(wt_val), np.max(wt_val))
    print('=====================================')
    for x_name in inputs:
        print(x_name)
        out = sess.run(outputs[x_name], inputs[x_name])
        if x_name.startswith('lstm'):
            print(out[0])
            print(out[1])
        else:
            print(out[0].shape)

"""
buffers
"""
class TransBuffer:
    def reset(self):
        self.buffer = []

    @property
    def size(self):
        return len(self.buffer)

    def add_transition(self, ob, a, r, *_args, **_kwargs):
        raise NotImplementedError()

    def sample_transition(self, *_args, **_kwargs):
        raise NotImplementedError()


class OnPolicyBuffer(TransBuffer):
    def __init__(self, gamma):
        self.gamma = gamma
        self.reset()

    def reset(self, done=False):
        # the done before each step is required
        self.obs = []
        self.acts = []
        self.rs = []
        self.vs = []
        self.dones = [done]

    def add_transition(self, ob, a, r, v, done):
        self.obs.append(ob)
        self.acts.append(a)
        self.rs.append(r)
        self.vs.append(v)
        self.dones.append(done)

    def _add_R_Adv(self, R):
        Rs = []
        Advs = []
        # use post-step dones here
        for r, v, done in zip(self.rs[::-1], self.vs[::-1], self.dones[:0:-1]):
            R = r + self.gamma * R * (1.-done)
            Adv = R - v
            Rs.append(R)
            Advs.append(Adv)
        Rs.reverse()
        Advs.reverse()
        self.Rs = Rs
        self.Advs = Advs

    def sample_transition(self, R, discrete=True):
        self._add_R_Adv(R)
        obs = np.array(self.obs, dtype=np.float32)
        if discrete:
            acts = np.array(self.acts, dtype=np.int32)
        else:
            acts = np.array(self.acts, dtype=np.float32)
        Rs = np.array(self.Rs, dtype=np.float32)
        Advs = np.array(self.Advs, dtype=np.float32)
        # use pre-step dones here
        dones = np.array(self.dones[:-1], dtype=np.bool)
        self.reset(self.dones[-1])
        return obs, acts, dones, Rs, Advs


class ReplayBuffer(TransBuffer):
    def __init__(self, buffer_size, batch_size):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.cum_size = 0
        self.buffer = []

    def add_transition(self, ob, a, r, next_ob, done):
        experience = (ob, a, r, next_ob, done)
        if self.cum_size < self.buffer_size:
            self.buffer.append(experience)
        else:
            ind = int(self.cum_size % self.buffer_size)
            self.buffer[ind] = experience
        self.cum_size += 1

    def reset(self):
        self.buffer = []
        self.cum_size = 0

    def sample_transition(self):
        # Randomly sample batch_size examples
        minibatch = random.sample(self.buffer, self.batch_size)
        state_batch = np.asarray([data[0] for data in minibatch])
        action_batch = np.asarray([data[1] for data in minibatch])
        next_state_batch = np.asarray([data[3] for data in minibatch])
        reward_batch = np.asarray([data[2] for data in minibatch])
        done_batch = np.asarray([data[4] for data in minibatch])
        return state_batch, action_batch, next_state_batch, reward_batch, done_batch

    @property
    def size(self):
        return min(self.buffer_size, self.cum_size)

"""
util functions
"""
class Scheduler:
    def __init__(self, val_init, val_min=0, total_step=0, decay='linear'):
        self.val = val_init
        self.N = float(total_step)
        self.val_min = val_min
        self.decay = decay
        self.n = 0

    def get(self, n_step):
        self.n += n_step
        if self.decay == 'linear':
            return max(self.val_min, self.val * (1 - self.n / self.N))
        else:
            return self.val


if __name__ == '__main__':
    test_layers()
