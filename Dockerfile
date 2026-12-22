# syntax=docker/dockerfile:1
FROM ubuntu:22.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive
ENV FS_DEB_URL=https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/8.2.0/freesurfer_ubuntu22-8.2.0_amd64.deb
ENV ASSET_URL=https://ftp.nmr.mgh.harvard.edu/pub/dist/lcnpublic/dist

ENV TZ=Europe/London \
    FREESURFER_HOME=/usr/local/freesurfer/8.2.0 \
    FS_LICENSE=/license.txt \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1 \
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 \
    ANTS_RANDOM_SEED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 python3-pip build-essential gfortran \
    ca-certificates unzip curl git wget tcsh bc \
    libssl-dev libblas-dev liblapack-dev && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN grep -qi '^jupyterlab==' /app/requirements.txt && \
    python3.10 -m pip install --no-cache-dir -r /app/requirements.txt && \
    python3.10 -m pip check

# Install FreeSurfer, NextBrain and CUDA-enabled PyTorch
# Remove unrelated tractography, surface statistics and model resources
RUN wget -nv --tries=5 -O /tmp/freesurfer.deb "$FS_DEB_URL" && \
    echo "9d49daaf41a1689b7d3c3817074a561a  /tmp/freesurfer.deb" | md5sum -c - && \
    apt-get update && apt-get install -y /tmp/freesurfer.deb && \
    rm -f /tmp/freesurfer.deb && apt-get clean && rm -rf /var/lib/apt/lists/* && \
    atlas_root="$FREESURFER_HOME/python/packages/ERC_bayesian_segmentation" && \
    mkdir -p "$atlas_root" "$FREESURFER_HOME/models" && \
    wget -nv --tries=5 -O /tmp/atlas_simplified.zip \
        "$ASSET_URL/Histo_Atlas_Iglesias_2023/atlas_simplified.zip" && \
    unzip -oq /tmp/atlas_simplified.zip -d "$atlas_root" && \
    rm -f /tmp/atlas_simplified.zip && \
    wget -nv --tries=5 -O "$FREESURFER_HOME/models/SuperSynth_August_2025.pth" \
        "$ASSET_URL/SuperSynth_Iglesias_2025/SuperSynth_August_2025.pth" && \
    source "$FREESURFER_HOME/SetUpFreeSurfer.sh" && \
    fspython -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.4.1+cu124 torchvision==0.19.1+cu124 torchaudio==2.4.1+cu124 && \
    rm -rf "$FREESURFER_HOME/trctrain" "$FREESURFER_HOME/average/mult-comp-cor" && \
    rm -f "$FREESURFER_HOME/models/synthmorph.deform.3.h5" \
        "$FREESURFER_HOME/models/synthsurf_v10_230420.h5" \
        "$FREESURFER_HOME/models/claustrum_seg_20250616.h5" \
        "$FREESURFER_HOME/models/thalseg_1.1.h5" \
        "$FREESURFER_HOME/models/thalseg_1.0.h5" \
        "$FREESURFER_HOME/models/synthsr_v20_230130.h5" \
        "$FREESURFER_HOME/models/synthsr_lowfield_v20_230130.h5" \
        "$FREESURFER_HOME/models/synthsr_v10_210712_hyperfine.h5" \
        "$FREESURFER_HOME/models/synthsr_v10_210712.h5" && \
    rm -rf "$FREESURFER_HOME/models/pglands_seg" "$FREESURFER_HOME/models/topofit"

# Initialise FreeSurfer in interactive shells
RUN printf '%s\n' 'source "$FREESURFER_HOME/SetUpFreeSurfer.sh"' >> /root/.bashrc

# Build pinned debug and optimised PETSc installations, then remove the source tree
# The optimised build reuses MPI and BLAS/LAPACK from the debug installation
WORKDIR /opt
RUN set -e; \
    PETSC_COMMIT=02b65131fb2c08dcc9a74a369a2c88d67a1405bb; \
    git clone -b release https://gitlab.com/petsc/petsc.git petsc; \
    git -C /opt/petsc checkout --detach "$PETSC_COMMIT"; \
    cd /opt/petsc; \
    PETSC_DIR=/opt/petsc PETSC_ARCH=arch-linux-c-debug ./configure \
        --prefix=/usr/local/petsc \
        --with-cc=gcc \
        --with-cxx=g++ \
        --with-fc=gfortran \
        --download-f2cblaslapack \
        --download-mpich \
        --with-fortran-bindings=1 \
        --with-debugging=1; \
    make PETSC_DIR=/opt/petsc PETSC_ARCH=arch-linux-c-debug all; \
    make PETSC_DIR=/opt/petsc PETSC_ARCH=arch-linux-c-debug install; \
    set -u; \
    lapack=/usr/local/petsc/lib/libf2clapack.a; \
    blas=/usr/local/petsc/lib/libf2cblas.a; \
    if [ ! -f "$lapack" ]; then lapack=/usr/local/petsc/lib/libf2clapack.so; fi; \
    if [ ! -f "$blas" ]; then blas=/usr/local/petsc/lib/libf2cblas.so; fi; \
    test -f "$lapack"; \
    test -f "$blas"; \
    PETSC_DIR=/opt/petsc PETSC_ARCH=arch-linux-c-opt ./configure \
        --prefix=/usr/local/petsc-opt \
        --with-debugging=0 \
        --with-mpi-dir=/usr/local/petsc \
        --with-blaslapack-lib="[$lapack,$blas]" \
        --with-fortran-bindings=1; \
    make PETSC_DIR=/opt/petsc PETSC_ARCH=arch-linux-c-opt all; \
    make PETSC_DIR=/opt/petsc PETSC_ARCH=arch-linux-c-opt install; \
    cd /; \
    rm -rf /opt/petsc

# Select the optimised PETSc installation for compilation and runtime
ENV PETSC_DIR=/usr/local/petsc-opt

# Copy NeuroMPET
COPY assets /app/assets
COPY config /app/config
COPY opt /app/opt
COPY src /app/src
COPY LICENSE README.md /app/
COPY assets/fs_license.txt /license.txt

# Compile MPET solver
WORKDIR /app/opt/mpet_source_code
RUN make clean && rm -f MPET3D *.o *.mod && make && test -x MPET3D

# Start JupyterLab
WORKDIR /
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
