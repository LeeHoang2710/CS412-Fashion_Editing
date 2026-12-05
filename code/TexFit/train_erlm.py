import argparse
import logging
import time
import torch
import os
import os.path as osp
from dataset.dfmm_spotlight import DFMMSpotlight
from models import create_model
from utils.logger import MessageLogger, get_root_logger, init_tb_logger
from utils.options import dict2str, dict_to_nonedict, parse
from utils.util import make_exp_dirs


def main():
    # options
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, help='Path to option YAML file.')
    args = parser.parse_args()
    opt = parse(args.opt, is_train=True)

    # resume: true continues after the last epoch saved in the run folder
    state_path = osp.join(opt['path']['experiments_root'], 'training-state.pth')
    resuming = bool(opt.get('resume')) and osp.isfile(state_path)

    # mkdir and loggers
    make_exp_dirs(opt)
    log_file = osp.join(opt['path']['log'], f"train_{opt['name']}.log")
    logger = get_root_logger(
        logger_name='base', log_level=logging.INFO, log_file=log_file,
        file_mode='a' if resuming else 'w')
    logger.info(dict2str(opt))
    # initialize tensorboard logger
    tb_logger = None
    if opt['use_tb_logger'] and 'debug' not in opt['name']:
        tb_logger = init_tb_logger(log_dir='./tb_logger/' + opt['name'])

    # convert to NoneDict, which returns None for missing keys
    opt = dict_to_nonedict(opt)

    # set up data loader
    train_dataset = DFMMSpotlight(
        mask_dir=opt['mask_dir'],
        img_dir=opt['train_img_dir'],
        ann_file=opt['train_ann_file'],
        flip_prob=opt['flip_prob'] or 0.0)
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=opt['batch_size'],
        shuffle=True,
        num_workers=opt['num_workers'],
        drop_last=True)
    logger.info(f'Number of train set: {len(train_dataset)}.')
    opt['max_iters'] = opt['num_epochs'] * len(
        train_dataset) // opt['batch_size']

    test_dataset = DFMMSpotlight(
        mask_dir=opt['mask_dir'],
        img_dir=opt['test_img_dir'],
        ann_file=opt['test_ann_file'])
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=opt['num_workers'])
    logger.info(f'Number of test set: {len(test_dataset)}.')

    current_iter = 0
    best_epoch = None
    best_acc = 0

    model = create_model(opt)
    start_epoch = 0
    if resuming:
        # Weights, optimizer state and learning-rate schedule continue after the last saved epoch.
        last_epoch = model.load_training_state(state_path)
        model.load_network(f"{opt['path']['models']}/region_generation_epoch{last_epoch}.pth")
        start_epoch = last_epoch + 1
        logger.info(f'Resumed after epoch {last_epoch}, continuing at epoch {start_epoch}.')
    elif opt['pretrained_model_path']:
        # Fine-tune from an existing checkpoint instead of training from scratch.
        model.load_network()
        logger.info(f"Loaded pretrained model from {opt['pretrained_model_path']}.")

    data_time, iter_time = 0, 0
    current_iter = start_epoch * len(train_loader)

    # create message logger (formatted outputs)
    msg_logger = MessageLogger(opt, current_iter, tb_logger)

    for epoch in range(start_epoch, opt['num_epochs']):
        lr = model.update_learning_rate(epoch)

        for _, batch_data in enumerate(train_loader):
            data_time = time.time() - data_time

            current_iter += 1

            model.feed_data(batch_data)
            model.optimize_parameters()

            iter_time = time.time() - iter_time
            if current_iter % opt['print_freq'] == 0:
                log_vars = {'epoch': epoch, 'iter': current_iter}
                log_vars.update({'lrs': [lr]})
                log_vars.update({'time': iter_time, 'data_time': data_time})
                log_vars.update(model.get_current_log())
                msg_logger(log_vars)

            data_time = time.time()
            iter_time = time.time()

        # val_freq 0 skips validation (it writes a picture for every test pair).
        if opt['val_freq'] and epoch % opt['val_freq'] == 0:
            save_dir = f'{opt["path"]["visualization"]}/testset/epoch_{epoch:03d}'
            os.makedirs(save_dir, exist_ok=opt['debug'])
            test_acc = model.inference(test_loader, save_dir)

            logger.info(f'Epoch: {epoch}, '
                        f'test_acc: {test_acc: .4f}.')

            if test_acc > best_acc:
                best_epoch = epoch
                best_acc = test_acc

            logger.info(f'Best epoch: {best_epoch}, '
                        f'Best test acc: {best_acc: .4f}.')

        # save model (every save_freq epochs, defaulting to val_freq, and at the end)
        save_freq = opt['save_freq'] or opt['val_freq']
        is_last_epoch = epoch == opt['num_epochs'] - 1
        if (save_freq and epoch % save_freq == 0) or is_last_epoch:
            model.save_network(
                f'{opt["path"]["models"]}/region_generation_epoch{epoch}.pth')
            # written after the weights, so it never points to a missing checkpoint
            model.save_training_state(state_path, epoch)


if __name__ == '__main__':
    main()
