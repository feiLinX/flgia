import os
import random
import logging
import datetime
import json
import argparse
import torch
from utils import *
from data_utils import *
from models import ResNet18Small, ResNet34Small, ResNet50Small, MobileNetV2, FangCNN
from aggregations import fedavg_local, fedavg_global


_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_CODES_DIR)  # repository root holding codes/, logs/, saved_models/


def _resolve_default_data_dir():
    candidates = [
        os.path.join(_CODES_DIR, 'data'),
        os.path.normpath(os.path.join(_PROJECT_DIR, os.pardir, os.pardir, 'data')),
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            return cand + os.sep
    return candidates[-1] + os.sep


def args_parser():
    parser = argparse.ArgumentParser()

    # Model
    parser.add_argument("--dataset", help="dataset", default='cifar10', type=str,
                        choices=['cifar10', 'cifar100'])
    parser.add_argument("--model", help="training model", default="resnet34", type=str,
                        choices=['cnn','resnet18', 'resnet34', 'resnet50', 'mobilenetv2'])
    parser.add_argument("--lr", help="learning rate", default=5e-4, type=float,
                        choices=[5e-4, 1e-2, 5e-2])
    parser.add_argument("--momentum", help="SGD momentum", default=0.9, type=float)
    parser.add_argument("--wd", help="weight decay", default=1e-5, type=float,
                        choices=[1e-5, 4e-5, 5e-4])
    parser.add_argument("--batch_size", help="batch size", default=64, type=int)
    parser.add_argument('--device', help="cpu, cuda", default="cuda", type=str)
    parser.add_argument("--gpu", help="index of gpu", default=0, type=int)

    # FL
    parser.add_argument("--aggregation", help="aggregation rule", default='fedavg', type=str,
                        choices=['fedavg'])
    parser.add_argument("--nrounds", help="# global rounds", default=35, type=int)
    parser.add_argument("--epochs", help="# local epochs", default=5, type=int)
    parser.add_argument("--nclients", help="# clients", default=20, type=int)
    parser.add_argument("--fraction", help="fraction of clients", default=1, type=float)
    parser.add_argument("--bias", help="degree of label non-iidness", default=1, type=float)
    parser.add_argument('--init_seed', type=int, default=0, help="Random seed")
    parser.add_argument('--partition', type=str, default='noniid', help='the data partitioning strategy, iid or noniid')

    parser.add_argument('--auto_aug', action='store_true', help='whether to apply auto augmentation')

    # Logging
    parser.add_argument("--data_dir", type=str, required=False,
                        default=_resolve_default_data_dir())

    parser.add_argument('--logdir', type=str, required=False,
                        default=os.path.join(_PROJECT_DIR, 'logs') + os.sep)

    parser.add_argument('--log_file_name', type=str, default=None, help='The log file name')
    parser.add_argument('--ckptdir', type=str, required=False,
                        default=os.path.join(_PROJECT_DIR, 'saved_models') + os.sep)

    parser.add_argument('--print_interval', type=int, default=5,
                        help='how many comm round to print results on screen')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='how many rounds do we save the checkpoint one time')

    args, unknown = parser.parse_known_args()

    return args


def init_model(nclients, args):
    nets = {net_i: None for net_i in range(nclients)}
    num_classes = 100 if args.dataset == 'cifar100' else 10
    for net_i in range(nclients):
        if args.model == 'cnn':
            net = FangCNN(num_classes=num_classes)
            net.apply(net.init_xavier)
        elif args.model == 'resnet18':
            net = ResNet18Small(num_classes=num_classes)
        elif args.model == 'resnet34':
            net = ResNet34Small(num_classes=num_classes)
        elif args.model == 'resnet50':
            net = ResNet50Small(num_classes=num_classes)
        elif args.model == 'mobilenetv2':
            net = MobileNetV2(num_classes=num_classes)
        else:
            raise NotImplementedError("model not implemented")
        nets[net_i] = net

    return nets


def main(args):
    print(args)
    #=============== Logging setup ===============
    mkdirs(args.logdir)
    mkdirs(args.ckptdir)
    mkdirs(os.path.join(args.ckptdir, args.aggregation))

    if args.log_file_name is None:
        argument_path = 'exp_args-%s' % datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S")
    else:
        argument_path = 'exp_args-%s' % args.log_file_name

    argument_path = argument_path + '.json'

    with open(os.path.join(args.logdir, argument_path), 'w') as f:
        json.dump(str(args), f)

    if args.log_file_name is None:
        args.log_file_name = 'exp_log-%s' % (datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S"))

    log_path = args.log_file_name + '.log'
    print('log path: ', log_path)

    for handler in logging.root.handlers[:]:
        handler.close()
        logging.root.removeHandler(handler)

    logging.basicConfig(
        filename=os.path.join(args.logdir, log_path),
        format='%(asctime)s %(levelname)-8s %(message)s',
        datefmt='%m-%d %H:%M', level=logging.INFO, filemode='w')

    logger = logging.getLogger()
    #=============== Logging setup ===============

    #=============== Dataset setup ===============
    logger.info("Partitioning data")
    seed_everything(args.init_seed)

    client2dataidx = partition_data(dataset=args.dataset, datadir=args.data_dir, partition=args.partition,
                                     n_clients=args.nclients, alpha=args.bias)

    client2loaders = {}
    for client_id in range(args.nclients):
        train_dl_local, _ = get_dataloader(args, dataset=args.dataset, data_dir=args.data_dir,
                                        train_bs=args.batch_size, test_bs=args.batch_size, dataidxs=client2dataidx[client_id])
        client2loaders[client_id] = train_dl_local

    global_train_dl, test_dl = get_dataloader(args, dataset=args.dataset, data_dir=args.data_dir,
                                                train_bs = args.batch_size, test_bs = args.batch_size)

    # Random client sampling support
    clients_per_round = int(args.nclients * args.fraction)
    client_ls = [i for i in range(args.nclients)]
    client_ls_rounds = []
    if clients_per_round != args.nclients:
        for i in range(args.nrounds):
            client_ls_rounds.append(random.sample(client_ls, clients_per_round))
    else:
        for i in range(args.nrounds):
            client_ls_rounds.append(client_ls)
    #=============== Dataset setup =================

    #=============== Model setup ===================
    logger.info("Initializing models")
    client2nets = init_model(args.nclients, args)
    global_net = init_model(1, args)[0]
    #=============== Model setup ===================

    #============== Training setup =================
    for comm_round in range(args.nrounds):
        logger.info("Communication round %d" % comm_round)

        nets_current = fedavg_local(args, global_net, logger, client2nets, client2loaders,
                                    client_ls_rounds, comm_round, test_dl)

        fedavg_global(global_net, client2loaders, nets_current)

        global_net.cuda()
        train_acc, train_loss = compute_accuracy(global_net, global_train_dl)
        test_acc, test_loss = compute_accuracy(global_net, test_dl)
        global_net.to('cpu')

        logger.info('>> Global Model Train Acc: %f' % train_acc)
        logger.info('>> Global Model Test Acc: %f' % test_acc)
        logger.info('>> Global Model Train Loss: %f' % train_loss)

        if (comm_round + 1) % args.print_interval == 0:
            print('round: ', str(comm_round))
            print('>> Global Model Train accuracy: %f' % train_acc)
            print('>> Global Model Test accuracy: %f' % test_acc)
            print('>> Global Model Train loss: %f' % train_loss)

        if (comm_round + 1) % args.save_interval == 0:
            torch.save(global_net.state_dict(),
                os.path.join(args.ckptdir, args.aggregation, 'globalmodel_'+args.log_file_name+'.pth'))
            torch.save(client2nets[0].state_dict(),
                os.path.join(args.ckptdir, args.aggregation, 'localmodel0_'+args.log_file_name+'.pth'))

    return global_net


if __name__ == "__main__":
    args = args_parser()
    main(args)
