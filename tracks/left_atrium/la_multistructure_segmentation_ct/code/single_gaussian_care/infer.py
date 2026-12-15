"""Offline, fixed-weight raw CT inference. No adaptation or training."""
import argparse,json,os,tempfile
from pathlib import Path
os.environ['nnUNet_compile']='False'
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--folds',default='0,1,2,3,4');p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--postprocess',action='store_true');a=p.parse_args()
    import torch,numpy as np,nibabel as nib
    from register_trainer import register
    register()
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from gaussian_preprocess import load_params_and_create_model
    conf=Path(__file__).resolve().parent/'configs'
    stats=json.loads((conf/'global_stats.json').read_text());model=load_params_and_create_model(str(conf/'gaussian_window_params.json'))
    predictor=nnUNetPredictor(tile_step_size=.5,use_gaussian=True,use_mirroring=True,perform_everything_on_device=a.device=='cuda',device=torch.device(a.device))
    predictor.initialize_from_trained_model_folder(str(a.model),use_folds=tuple(int(f) for f in a.folds.split(',')),checkpoint_name='checkpoint_final.pth')
    inputs=sorted(a.input.glob('*.nii.gz'));assert inputs,'No input NIfTI files'
    with tempfile.TemporaryDirectory(prefix='care_gaussian_') as tmp:
        folder=Path(tmp)
        names=set()
        for path in inputs:
            name=path.name[:-7];name=name[:-5] if name.endswith('_0000') else name
            if name in names:raise ValueError('Duplicate case name')
            names.add(name);image=nib.load(str(path));x=torch.from_numpy(image.get_fdata(dtype=np.float32))
            with torch.no_grad():enhanced=model.weighted_ct(x)[0].numpy()
            for c,volume in enumerate(enhanced):
                normalized=((volume-stats['global_mean'])/stats['global_std']).astype(np.float32)
                nib.save(nib.Nifti1Image(normalized,image.affine,image.header),str(folder/f'{name}_{c:04d}.nii.gz'))
        a.output.mkdir(parents=True,exist_ok=True)
        predictor.predict_from_files(str(folder),str(a.output),save_probabilities=False,num_processes_preprocessing=1,num_processes_segmentation_export=1)
    if a.postprocess:
        from scipy import ndimage
        for name in names:
            path=a.output/f'{name}.nii.gz';im=nib.load(str(path));arr=np.asarray(im.dataobj).copy();cc,n=ndimage.label(arr>0,structure=np.ones((3,3,3),dtype=bool))
            if n:
                sizes=np.bincount(cc.ravel());sizes[0]=0;arr[cc!=sizes.argmax()]=0
            nib.save(nib.Nifti1Image(arr.astype(np.uint8),im.affine,im.header),str(path))
if __name__=='__main__':main()
