FROM care26-liseg-cutmix-cascade-sictta-v2:latest

WORKDIR /workspace

COPY app/ /workspace/app/
COPY DATASET/ /workspace/DATASET/
COPY models_id/ /workspace/models_id/

RUN conda run -n nnunet_docker python /workspace/app/install_custom_nnunet.py

ENV nnUNet_raw=/workspace/work/nnUNet_raw
ENV nnUNet_preprocessed=/workspace/work/nnUNet_preprocessed
ENV nnUNet_results=/workspace/models/nnUNet_result
ENV CARE26_ID_TTA_MODE=off
ENV CARE26_OOD_TTA_MODE=sictta_all
ENV CARE26_SICTTA_LR=1e-5
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1

ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "nnunet_docker", "/bin/bash", "/workspace/app/entrypoint.sh"]
