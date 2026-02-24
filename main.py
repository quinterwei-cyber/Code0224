"""
Main function for training and evaluating agents in traffic envs
@author: Tianshu Chu
"""

import argparse
import configparser
import logging
import tensorflow as tf
import threading
from envs.test_env import GymEnv
from envs.small_grid_env import SmallGridEnv, SmallGridController
from envs.large_grid_env import LargeGridEnv, LargeGridController
from envs.real_net_env import RealNetEnv, RealNetController
from agents.models import A2C, IA2C, MA2C, IQL
from utils import (Counter, Trainer, Tester, Evaluator,
                   check_dir, copy_file, find_file,
                   init_dir, init_log, init_test_flag,
                   plot_evaluation, plot_train)

#命令行参数解析函数
def parse_args():
    #设置实验结果保存路径：
    default_base_dir = './tscresult/20260224'
    default_config_dir = './config/33grid.ini'#自己调整训练对象，是使用哪个网络下的哪个算法
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-dir', type=str, required=False,
                        default=default_base_dir, help="experiment base dir")
    subparsers = parser.add_subparsers(dest='option', help="train or evaluate")
    sp = subparsers.add_parser('train', help='train a single agent under base dir')
    # 添加训练时的测试模式参数
    sp.add_argument('--test-mode', type=str, required=False,
                    default='no_test',
                    help="test mode during training",
                    choices=['no_test', 'in_train_test', 'after_train_test', 'all_test'])
    sp.add_argument('--config-dir', type=str, required=False,
                    default=default_config_dir, help="experiment config path")
    sp = subparsers.add_parser('evaluate', help="evaluate and compare agents under base dir")
    sp.add_argument('--agents', type=str, required=False,
                    default='naive', help="agent folder names for evaluation, split by ,")
    sp.add_argument('--evaluation-policy-type', type=str, required=False, default='default',
                    help="inference policy type in evaluation: default, stochastic, or deterministic")
    sp.add_argument('--evaluation-seeds', type=str, required=False,
                    default=','.join([str(i) for i in range(10000, 100001, 10000)]),
                    help="random seeds for evaluation, split by ,")
    sp.add_argument('--demo', action='store_true', help="shows SUMO gui")
    args = parser.parse_args()
    if not args.option:
        parser.print_help()
        exit(1)
    return args


#环境初始化
def init_env(config, port=0, naive_policy=False):
    # 场景判断：小型网格路网（config文件中‘scenario’字段）
    if config.get('scenario') == 'small_grid':
        # 当不需要基础策略时
        if not naive_policy:
            return SmallGridEnv(config, port=port)
        else:# 需要基础策略时
            env = SmallGridEnv(config, port=port)
            # 创建对应的基础控制策略（如固定相位信号灯）
            policy = SmallGridController(env.node_names)
            return env, policy
    elif config.get('scenario') == 'large_grid':
        if not naive_policy:#（一般是不需要基础控制策略）
            return LargeGridEnv(config, port=port)
        else:
            env = LargeGridEnv(config, port=port)
            policy = LargeGridController(env.node_names)#基础控制策略贪婪算法
            return env, policy
    elif config.get('scenario') == 'real_net':
        if not naive_policy:
            return RealNetEnv(config, port=port)
        else:
            env = RealNetEnv(config, port=port)
            policy = RealNetController(env.node_names, env.nodes)
            return env, policy
    elif config.get('scenario') in ['Acrobot-v1', 'CartPole-v0', 'MountainCar-v0']:
        return GymEnv(config.get('scenario'))
    else:
        if not naive_policy:
            return None
        else:
            return None, None


#模型训练
def train(args):
    base_dir = args.base_dir#结果存放路径
    dirs = init_dir(base_dir)
    init_log(dirs['log'])# 初始化日志系统（写入到log目录）
    config_dir = args.config_dir# 获取配置文件路径（来自命令行参数）
    copy_file(config_dir, dirs['data'])# 将配置文件复制到data目录存档
    config = configparser.ConfigParser() # 创建配置解析器
    config.read(config_dir)#读取配置
    in_test, post_test = init_test_flag(args.test_mode)# 解析测试模式标志（返回两个布尔值：训练中测试/训练后测试）


    # ==== 环境初始化 ====
    # 根据ENV_CONFIG配置创建交通环境
    env = init_env(config['ENV_CONFIG'])
    # 记录环境维度信息（状态空间/动作空间）
    logging.info('Training: s dim: %d, a dim %d, s dim ls: %r, a dim ls: %r' %
                 (env.n_s, env.n_a, env.n_s_ls, env.n_a_ls))

    # ==== 训练计数器初始化 ====
    # 从配置读取总训练步数
    total_step = int(config.getfloat('TRAIN_CONFIG', 'total_step'))
    # 从配置读取测试间隔步数
    test_step = int(config.getfloat('TRAIN_CONFIG', 'test_interval'))
    # 从配置读取日志记录间隔步数
    log_step = int(config.getfloat('TRAIN_CONFIG', 'log_interval'))
    # 创建全局步数计数器（管理训练进度）
    global_counter = Counter(total_step, test_step, log_step)


    # ==== 模型初始化 ====
    # 读取随机种子配置（保证实验可复现）
    seed = config.getint('ENV_CONFIG', 'seed')
    # coord = tf.train.Coordinator()

    # if env.agent == 'a2c':
    #     model = A2C(env.n_s, env.n_a, total_step,
    #                 config['MODEL_CONFIG'], seed=seed)
    if env.agent == 'ia2c':
        model = IA2C(env.n_s_ls, env.n_a_ls, env.n_w_ls, total_step,
                     config['MODEL_CONFIG'], seed=seed)
    # 多智能体A2C（论文提出的方法）
    # env.n_s_ls各节点状态维度列表
    # env.n_a_ls各节点动作维度列表
    # env.n_w_ls邻接节点数量列表
    # env.n_f_ls特征维度列表（新增）
    # total_step总训练步数
    # 模型结构配置
    elif env.agent == 'ma2c':
        model = MA2C(env.n_s_ls, env.n_a_ls, env.n_w_ls, env.n_f_ls, total_step,
                     config['MODEL_CONFIG'], seed=seed)
    elif env.agent == 'iqld':
        model = IQL(env.n_s_ls, env.n_a_ls, env.n_w_ls, total_step, config['MODEL_CONFIG'],
                    seed=0, model_type='dqn')
    else:
        model = IQL(env.n_s_ls, env.n_a_ls, env.n_w_ls, total_step, config['MODEL_CONFIG'],
                    seed=0, model_type='lr')

    # disable multi-threading for safe SUMO implementation
    # threads = []

    # ==== 训练组件初始化 ====
    # 创建TensorBoard日志写入器（训练可视化）
    summary_writer = tf.summary.FileWriter(dirs['log'])
    # 创建训练器（核心训练逻辑封装）
    trainer = Trainer(env, model, global_counter, summary_writer, in_test, output_path=dirs['data'])
    trainer.run()
    # if in_test or post_test:
    #     # assign a different port for test env
    #     test_env = init_env(config['ENV_CONFIG'], port=1)
    #     tester = Tester(test_env, model, global_counter, summary_writer, dirs['data'])

    # def train_fn():
    #     trainer.run(coord)

    # thread = threading.Thread(target=train_fn)
    # thread.start()
    # threads.append(thread)
    # if in_test:
    #     def test_fn():
    #         tester.run_online(coord)
    #     thread = threading.Thread(target=test_fn)
    #     thread.start()
    #     threads.append(thread)
    # coord.join(threads)


    # ==== 训练后测试 ====
    if post_test:
        tester = Tester(env, model, global_counter, summary_writer, dirs['data'])
        tester.run_offline(dirs['data'])


    # ==== 模型保存 ====
    # 获取最终训练步数
    final_step = global_counter.cur_step
    # 记录模型保存信息
    logging.info('Training: save final model at step %d ...' % final_step)
    # 将模型参数保存到model目录
    model.save(dirs['model'], final_step)

#模型评估
#evaluate 作为调度中心（多线程），evaluate_fn 作为执行单元（每个线程进行的操作）
def evaluate_fn(agent_dir, output_dir, seeds, port, demo, policy_type):
    agent = agent_dir.split('/')[-1]# 解析智能体名称（从路径中提取最后一段）
    if not check_dir(agent_dir): # 检查智能体目录是否存在
        logging.error('Evaluation: %s does not exist!' % agent)
        return
    # load config file for env
    # 在结果目录的data子目录中查找配置文件
    config_dir = find_file(agent_dir + '/data/')
    if not config_dir:
        return
    config = configparser.ConfigParser()
    config.read(config_dir)

    # init env
    # 初始化环境（返回环境实例和基础策略）
    env, greedy_policy = init_env(config['ENV_CONFIG'], port=port, naive_policy=True)
    # 记录环境维度信息
    logging.info('Evaluation: s dim: %d, a dim %d, s dim ls: %r, a dim ls: %r' %
                 (env.n_s, env.n_a, env.n_s_ls, env.n_a_ls))
    env.init_test_seeds(seeds)

    # load model for agent
    # 加载智能体模型
    if agent != 'greedy':
        # init centralized or multi agent
        if agent == 'a2c':
            model = A2C(env.n_s, env.n_a, 0, config['MODEL_CONFIG'])
        elif agent == 'ia2c':
            model = IA2C(env.n_s_ls, env.n_a_ls, env.n_w_ls, 0, config['MODEL_CONFIG'])
        elif agent == 'ma2c':
            model = MA2C(env.n_s_ls, env.n_a_ls, env.n_w_ls, env.n_f_ls, 0, config['MODEL_CONFIG'])
        elif agent == 'iqld':
            model = IQL(env.n_s_ls, env.n_a_ls, env.n_w_ls, 0, config['MODEL_CONFIG'],
                        seed=0, model_type='dqn')
        else:
            model = IQL(env.n_s_ls, env.n_a_ls, env.n_w_ls, 0, config['MODEL_CONFIG'],
                        seed=0, model_type='lr')
        if not model.load(agent_dir + '/model/'): # 加载预训练模型
            return
    else:
        model = greedy_policy
    env.agent = agent
    # collect evaluation data
    # 创建评估器并运行
    evaluator = Evaluator(env, model, output_dir, demo=demo, policy_type=policy_type)
    evaluator.run()


def evaluate(args):
    base_dir = args.base_dir
    dirs = init_dir(base_dir, pathes=['eva_data', 'eva_log'])
    init_log(dirs['eva_log'])# 初始化评估日志
    agents = args.agents.split(',')# 解析要评估的智能体列表
    # enforce the same evaluation seeds across agents
    # 确保所有智能体使用相同的评估种子
    seeds = args.evaluation_seeds
    policy_type = args.evaluation_policy_type
    logging.info('Evaluation: policy type: %s, random seeds: %s' % (policy_type, seeds))# 记录评估参数
    if not seeds:
        seeds = []
    else:
        seeds = [int(s) for s in seeds.split(',')]
    threads = []# 创建线程池
    # 为每个智能体创建评估线程
    for i, agent in enumerate(agents):
        agent_dir = base_dir + '/' + agent
        thread = threading.Thread(target=evaluate_fn,
                                  args=(agent_dir, dirs['eva_data'], seeds, i, args.demo, policy_type))
        thread.start()
        threads.append(thread)
    for thread in threads:# 等待所有线程完成
        thread.join()


if __name__ == '__main__':
    args = parse_args()
    if args.option == 'train':
        train(args)
    else:
        evaluate(args)
        #python main.py train  训练命令
        #python main.py evaluate 评估命令
