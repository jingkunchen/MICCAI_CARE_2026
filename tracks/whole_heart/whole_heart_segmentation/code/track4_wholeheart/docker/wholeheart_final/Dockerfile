FROM nvidia/cuda:11.0-base

ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1

WORKDIR /workspace

COPY envs/track4_wholeheart.tar.gz /tmp/track4_wholeheart.tar.gz
COPY envs/track4_wholeheart_mae.tar.gz /tmp/track4_wholeheart_mae.tar.gz

RUN mkdir -p /opt/conda/envs/track4_wholeheart /opt/conda/envs/track4_wholeheart_mae \
    && tar -xzf /tmp/track4_wholeheart.tar.gz -C /opt/conda/envs/track4_wholeheart \
    && tar -xzf /tmp/track4_wholeheart_mae.tar.gz -C /opt/conda/envs/track4_wholeheart_mae \
    && PATH=/opt/conda/envs/track4_wholeheart/bin:$PATH /opt/conda/envs/track4_wholeheart/bin/conda-unpack \
    && PATH=/opt/conda/envs/track4_wholeheart_mae/bin:$PATH /opt/conda/envs/track4_wholeheart_mae/bin/conda-unpack \
    && rm -f /tmp/track4_wholeheart.tar.gz /tmp/track4_wholeheart_mae.tar.gz

COPY track4_wholeheart /workspace/track4_wholeheart
COPY third_party /workspace/third_party
COPY external /workspace/external
COPY pretrained /workspace/pretrained
COPY run_infer.sh /workspace/run_infer.sh
COPY docker_preflight.py /workspace/docker_preflight.py
COPY docker_artifact_preflight.py /workspace/docker_artifact_preflight.py
COPY patch_mae_nnunet_package.py /workspace/patch_mae_nnunet_package.py

ENV TRACK4_ROOT=/workspace/track4_wholeheart
ENV TRACK4_DATASET_ROOT=/workspace/track4_wholeheart/DATASET
ENV nnUNet_raw=/workspace/track4_wholeheart/DATASET/nnUNet_raw
ENV nnUNet_preprocessed=/workspace/track4_wholeheart/DATASET/nnUNet_preprocessed
ENV nnUNet_results=/workspace/track4_wholeheart/DATASET/nnUNet_result
ENV MAE_CONDA_PREFIX=/opt/conda/envs/track4_wholeheart_mae
ENV MAE_BIN_DIR=/opt/conda/envs/track4_wholeheart_mae/bin
ENV MAE_NNUNET_ROOT=/workspace/third_party/TaWald_nnUNet_nnssl
ENV MAE_NNUNET_RESULTS=/workspace/track4_wholeheart/DATASET/nnUNet_result_mae
ENV MAE_PRETRAINED_ROOT=/workspace/pretrained/MAE
ENV BASE_NNUNET_CONDA_PREFIX=/opt/conda/envs/track4_wholeheart
ENV STU_NNUNET_ROOT=/workspace/external/STU-Net/nnUNet-2.2
ENV STU_NNUNET_RESULTS=/workspace/track4_wholeheart/DATASET/nnUNet_result_stunet
ENV STU_NNUNET_PREPROCESSED=/workspace/track4_wholeheart/DATASET/nnUNet_preprocessed_stunet
ENV PATH=/opt/conda/envs/track4_wholeheart/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV PYTHONPATH=/workspace

RUN chmod +x /workspace/run_infer.sh \
    && /opt/conda/envs/track4_wholeheart/bin/python /workspace/track4_wholeheart/scripts/install_wholeheart_trainer.py

RUN /opt/conda/envs/track4_wholeheart/bin/python /workspace/patch_mae_nnunet_package.py

RUN PYTHONPATH=/workspace/third_party/TaWald_nnUNet_nnssl:/workspace \
    /opt/conda/envs/track4_wholeheart_mae/bin/python -c "import sys; sys.path.insert(0, '/workspace/track4_wholeheart/scripts'); import predict_grata_lite; predictor = predict_grata_lite.import_nnunet_predictor_compat(); print('GraTa-lite nnU-Net predictor import OK:', predictor)"

RUN /opt/conda/envs/track4_wholeheart/bin/python /workspace/docker_preflight.py

RUN /opt/conda/envs/track4_wholeheart/bin/python /workspace/docker_artifact_preflight.py

ENTRYPOINT ["/bin/bash", "/workspace/run_infer.sh"]
