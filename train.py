import glob, os, csv, subprocess

import torch, time, numpy as np
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from shutil import copy2

from model_fan.model import model as mymodel
from database.databases import Full_DB
from utils_fan.utils import *
from utils_fan.train_options import Options
from utils_fan.helper_functions import store_landmark_features
from utils_gcn import create_logger
from vegcn.gcn_main import gcn_main


def main():
    # parse args
    global args
    args = Options().args
    
    # copy all files from experiment
    cwd = os.getcwd()
    for ff in glob.glob("*.py"):
        copy2(os.path.join(cwd,ff), os.path.join(args.folder,'code'))

    # initialise seeds
    torch.manual_seed(3407)
    torch.cuda.manual_seed(3407)
    np.random.seed(3407)


    # parameters
    sigma = float(args.s)
    temperature = float(args.t)
    gradclip = int(args.gc)
    npts = int(args.npts)
    bSize = int(args.bSize)
    angle = float(args.angle)
    flip = eval(str(args.flip))
    tight = int(args.tight)

    # load the losses class
    loss_cf = loss_to_use(args)

    model = mymodel(sigma=sigma, temperature=temperature, 
                    gradclip=gradclip,  npts=npts, 
                    option=args.option, size=args.size, 
                    path_to_check=args.checkpoint, for_clustering = True)
    
    losskeys = list(model.loss.keys())
            
    # prepare average meters
    global meters
    meterskey = ['batch_time'] 
    meters = dict([(key,AverageMeter()) for key in meterskey])
    meters['losses'] = dict([(key,AverageMeter()) for key in losskeys])
     
  
    # define data
    video_dataset = Full_DB(path=args.data_path, sigma=sigma, size=args.size, flip=flip, angle=angle, tight=tight, db=args.db)
    if args.val_split > 0:
        val_len = max(1, int(len(video_dataset) * args.val_split))
        train_len = len(video_dataset) - val_len
        split_gen = torch.Generator().manual_seed(3407)
        train_dataset, val_dataset = random_split(video_dataset, [train_len, val_len], generator=split_gen)
    else:
        train_dataset, val_dataset = video_dataset, None
    videoloader = DataLoader(train_dataset, batch_size=bSize, shuffle=True, num_workers=int(args.num_workers), pin_memory=True)
    valloader = None
    if val_dataset is not None:
        valloader = DataLoader(val_dataset, batch_size=bSize, shuffle=False, num_workers=int(args.num_workers), pin_memory=True)
    print('Number of workers is {:d}, and bSize is {:d}'.format(int(args.num_workers),bSize))
       
    # define optimizers
    lr_fan = args.lr_fan
    lr_gan = args.lr_gan
    print('Using learning rate {} for FAN, and {} for GAN'.format(lr_fan,lr_gan))
    optimizerFAN = torch.optim.Adam(model.FAN.parameters(), lr=lr_fan, betas=(0, 0.9), weight_decay=5*1e-4)
    schedulerFAN = torch.optim.lr_scheduler.StepLR(optimizerFAN, step_size=args.step_size, gamma=args.gamma)
    optimizerGEN = torch.optim.Adam(model.GEN.parameters(), lr=lr_gan, betas=(0, 0.9), weight_decay=5*1e-4)
    schedulerGEN = torch.optim.lr_scheduler.StepLR(optimizerGEN, step_size=args.step_size, gamma=args.gamma)
    myoptimizers = {'FAN' : optimizerFAN, 'GEN' : optimizerGEN}

    # path to save models and images
    path_to_model = os.path.join(args.folder,args.file)

    # gcn logger 
    gcn_logger = create_logger(log_file= os.path.join(args.folder, 'gcn_log.txt'))

    # tensorboard writer
    tb_writer = SummaryWriter(log_dir=os.path.join(args.folder, 'tb'))
    
    # train model and extract representations (of landmarks)
    initial = True
    n_epochs = 5
    tot_epochs = 145
    astart = 10
    # n_epochs = 1
    # tot_epochs = 10
    # astart = 1
    rounds = int(tot_epochs/n_epochs)-1
    ne_epoches = [astart+(r*n_epochs) for r in range(0, rounds)]
    ne_epoches = [0] + ne_epoches

    loss_log_path = os.path.join(args.folder, 'train_loss.csv')
    val_log_path = os.path.join(args.folder, 'val_loss.csv')
    test_log_path = os.path.join(args.folder, 'test_results.csv')
    loss_headers = ['epoch'] + (['rec', 'ada_rec'] if args.ada_rec else ['rec'])
    _init_csv(loss_log_path, loss_headers)
    _init_csv(val_log_path, loss_headers)
    _init_csv(test_log_path, ['epoch', 'fwd_error', 'bwd_error'])

    start_epoch = 0
    if args.resume_ckpt:
        start_epoch, initial = _load_checkpoint(args.resume_ckpt, model, myoptimizers, schedulerFAN, schedulerGEN)
        if not model.for_clustering:
            if model.labels_pred_dir is None:
                raise RuntimeError('Resume requires predictions_dir for full model mode.')
            model._engage_full(loss_cf=loss_cf)
            losskeys = list(model.loss.keys())
            meters['losses'] = dict([(key,AverageMeter()) for key in losskeys])

    for r in range(0,int(rounds)):
        lo_repr_all = []
        for epoch in range(ne_epoches[r], ne_epoches[r+1], 1):
            if epoch < start_epoch:
                continue
            lo_rp = train_epoch(videoloader, model, myoptimizers, epoch, bSize, loss_cf, initial= initial)
            lo_repr_all.append(lo_rp)
            schedulerFAN.step()
            schedulerGEN.step()
            _log_losses(loss_log_path, loss_headers, epoch, tb_writer, tag_prefix='train')
            if valloader is not None:
                validate_epoch(valloader, model, epoch, bSize, loss_cf, initial=initial, max_iters=args.val_iters)
                _log_losses(val_log_path, loss_headers, epoch, tb_writer, tag_prefix='val')
            if epoch == tot_epochs-1 or (epoch % args.save_freq == 0 and epoch != 0):
                model._save(path_to_model,epoch)
                _save_checkpoint(args.folder, epoch, model, myoptimizers, schedulerFAN, schedulerGEN, initial)
            if epoch == tot_epochs-1 or (epoch % args.test_freq == 0 and epoch != 0):
                _run_test_and_log(test_log_path, args, epoch, tb_writer)

        lo_repr_all = torch.cat(lo_repr_all, dim = 0)

        # run gcn except for last round
        if r != rounds-1:
            store_landmark_features(lo_repr_all, d = 256)
            gcn_logger.info('-------------------------------------------')
            gcn_logger.info('Total Landmark Fts : {}'.format(lo_repr_all.shape))
            gcn_logger.info('Processing Round {}'.format(r))
            predictions_dir = gcn_main(args.folder, gcn_logger)
            del lo_repr_all 
        
        # engage the full model after initial round
        if r == 0:
            initial = False
            model.for_clustering = False
            model._set_pred_dir(predictions_dir)
            model._engage_full(loss_cf=loss_cf)
            losskeys = list(model.loss.keys())
            meters['losses'] = dict([(key,AverageMeter()) for key in losskeys])
        else:
            model.new_round = True

    tb_writer.close()


    

def train_epoch(dataloader, model, myoptimizers, epoch, bSize, loss_cf, initial):
    
    itervideo = iter(dataloader)
    log_epoch = {}
    end = time.time()

    lo_repr_fts = []
    _reset_meters()
    
    for i in range(0,2500): 
    
        # - get data
        all_data = next(itervideo,None) 
        if all_data is None:
            itervideo = iter(dataloader)
            all_data = next(itervideo, None)
        elif all_data['Im'].shape[0] < bSize:
            itervideo = iter(dataloader)
            all_data = next(itervideo, None)
        
        # - set batch
        model._set_batch(all_data)
        
        # - forward
        output = model.forward(backward=True)

        # - update parameters
        myoptimizers['GEN'].step()
        myoptimizers['FAN'].step()

        if initial:
            meters['losses']['rec'].update(model.loss['rec'].item(), bSize)

        else:
            if loss_cf.ada_rec:
                meters['losses']['ada_rec'].update(model.loss['ada_rec'].item(), bSize)
            
        
        if i % 250 == 0:
            # - storing the representations 
            lo_repr_fts.append(output['Repr'].cpu())
            
        
        log_epoch[i] = model.loss       
        meters['batch_time'].update(time.time()-end)
        end = time.time()
        if i % args.print_freq == 0:
            mystr = 'Epoch [{}][{}/{}] '.format(epoch, i, len(dataloader))
            mystr += 'Time {:.2f} ({:.2f}) '.format(meters['batch_time'].val , meters['batch_time'].avg )
            mystr += ' '.join(['Loss: {:s} {:.3f} ({:.3f}) '.format(k, meters['losses'][k].val , meters['losses'][k].avg ) for k in meters['losses'].keys()])
            print( mystr )
            with open(args.folder + '/args_' + args.file[0:-8] + 'log.txt','a') as f: 
                print( mystr , file=f)


    lo_repr_fts= torch.cat(lo_repr_fts, dim= 0)
    
    return lo_repr_fts


def validate_epoch(dataloader, model, epoch, bSize, loss_cf, initial, max_iters=200):
    model.FAN.eval()
    model.BOT.eval()
    model.GEN.eval()
    if hasattr(model, 'Ada_Distill'):
        model.Ada_Distill.eval()
    itervideo = iter(dataloader)
    end = time.time()
    _reset_meters()
    for i in range(0, max_iters):
        all_data = next(itervideo, None)
        if all_data is None:
            break
        elif all_data['Im'].shape[0] < bSize:
            continue
        model._set_batch(all_data)
        with torch.no_grad():
            model.forward(backward=False)
        if initial:
            meters['losses']['rec'].update(model.loss['rec'].item(), bSize)
        else:
            if loss_cf.ada_rec:
                meters['losses']['ada_rec'].update(model.loss['ada_rec'].item(), bSize)
        meters['batch_time'].update(time.time()-end)
        end = time.time()
        if i % args.print_freq == 0:
            mystr = 'Val Epoch [{}][{}/{}] '.format(epoch, i, max_iters)
            mystr += 'Time {:.2f} ({:.2f}) '.format(meters['batch_time'].val , meters['batch_time'].avg )
            mystr += ' '.join(['Loss: {:s} {:.3f} ({:.3f}) '.format(k, meters['losses'][k].val , meters['losses'][k].avg ) for k in meters['losses'].keys()])
            print(mystr)
            with open(args.folder + '/args_' + args.file[0:-8] + 'log.txt','a') as f:
                print(mystr, file=f)
    model.FAN.train()
    model.BOT.train()
    model.GEN.train()
    if hasattr(model, 'Ada_Distill'):
        model.Ada_Distill.train()


def _reset_meters():
    meters['batch_time'].reset()
    for k in meters['losses'].keys():
        meters['losses'][k].reset()


def _init_csv(path, headers):
    if not os.path.exists(path):
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)


def _log_losses(path, headers, epoch, tb_writer, tag_prefix):
    row = [epoch]
    for k in headers[1:]:
        if k in meters['losses']:
            avg_val = meters['losses'][k].avg
            row.append(avg_val)
            tb_writer.add_scalar(f'{tag_prefix}/{k}', avg_val, epoch)
        else:
            row.append('')
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row)


def _run_test_and_log(path, args, epoch, tb_writer):
    cmd = [
        'python', 'test.py',
        '--folder', args.folder,
        '--db', args.test_db,
        '--epoch', str(epoch),
        '--tight', str(args.test_tight),
        '--data_path', args.data_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    fwd = ''
    bwd = ''
    for line in result.stdout.splitlines():
        if 'mean fwd error=' in line:
            fwd = line.split('mean fwd error=')[-1].strip()
        if 'mean bwd error=' in line:
            bwd = line.split('mean bwd error=')[-1].strip()
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([epoch, fwd, bwd])
    try:
        if fwd != '':
            tb_writer.add_scalar('test/fwd_error', float(fwd), epoch)
        if bwd != '':
            tb_writer.add_scalar('test/bwd_error', float(bwd), epoch)
    except ValueError:
        pass


def _save_checkpoint(folder, epoch, model, myoptimizers, schedulerFAN, schedulerGEN, initial):
    ckpt_path = os.path.join(folder, f'checkpoint_epoch_{epoch}.pth')
    torch.save({
        'epoch': epoch,
        'initial': initial,
        'for_clustering': model.for_clustering,
        'new_round': model.new_round,
        'predictions_dir': getattr(model, 'labels_pred_dir', None),
        'fan': model.FAN.state_dict(),
        'gen': model.GEN.state_dict(),
        'opt_fan': myoptimizers['FAN'].state_dict(),
        'opt_gen': myoptimizers['GEN'].state_dict(),
        'sch_fan': schedulerFAN.state_dict(),
        'sch_gen': schedulerGEN.state_dict(),
    }, ckpt_path)


def _load_checkpoint(path, model, myoptimizers, schedulerFAN, schedulerGEN):
    ckpt = torch.load(path, map_location='cuda')
    # Full training checkpoint
    if isinstance(ckpt, dict) and 'fan' in ckpt and 'gen' in ckpt:
        model.FAN.load_state_dict(ckpt['fan'])
        model.GEN.load_state_dict(ckpt['gen'])
        myoptimizers['FAN'].load_state_dict(ckpt['opt_fan'])
        myoptimizers['GEN'].load_state_dict(ckpt['opt_gen'])
        schedulerFAN.load_state_dict(ckpt['sch_fan'])
        schedulerGEN.load_state_dict(ckpt['sch_gen'])
        model.for_clustering = ckpt.get('for_clustering', True)
        model.new_round = ckpt.get('new_round', False)
        predictions_dir = ckpt.get('predictions_dir', None)
        if predictions_dir:
            model._set_pred_dir(predictions_dir)
        return int(ckpt['epoch']) + 1, bool(ckpt.get('initial', True))

    # FAN-only checkpoint (legacy) - resume weights only, reset optimizers/schedulers
    model.FAN.load_state_dict(ckpt)
    model.for_clustering = True
    model.new_round = False
    return 0, True



class loss_to_use():
    '''
    set loss to use.
    '''
    def __init__(self, args):
        self.ada_rec = args.ada_rec
        





if __name__ == '__main__':
    main()


