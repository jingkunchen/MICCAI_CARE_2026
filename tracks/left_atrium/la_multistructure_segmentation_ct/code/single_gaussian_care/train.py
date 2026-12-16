"""Train prepared Dataset505 with the original CARE trainer; fold0 only."""
import os,sys
from pathlib import Path
if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workdir',type=Path,required=True);p.add_argument('--gpus',default='0,1');p.add_argument('--resume',action='store_true');a=p.parse_args()
    for key,sub in [('nnUNet_raw','nnUnet_raw'),('nnUNet_preprocessed','nnUnet_preprocessed'),('nnUNet_results','nnUnet_results')]:os.environ[key]=str(a.workdir.resolve()/sub)
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpus,nnUNet_compile='True',nnUNet_n_proc_DA='2',nnUNet_extTrainer=str(Path(__file__).resolve().parent))
    from register_trainer import register
    register()
    from nnunetv2.run.run_training import run_training_entry
    sys.argv=['nnUNetv2_train','505','3d_fullres','0','-tr','G_M_B_T_trainer','-num_gpus',str(len(a.gpus.split(',')))] + (['--c'] if a.resume else [])
    run_training_entry()
