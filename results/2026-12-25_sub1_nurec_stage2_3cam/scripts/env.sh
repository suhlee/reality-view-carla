export CUDA_HOME=$HOME/carla-work/nurec-stage2-3cam/cuda-home-full
export PATH=$HOME/carla-work/instant-nurec/.venv/bin:$CUDA_HOME/bin:$HOME/.local/bin:$PATH
export CC=$HOME/carla-work/cuda-redist/gcc14-root/usr/bin/gcc-14
export CXX=$HOME/carla-work/cuda-redist/gcc14-root/usr/bin/g++-14
export CUDAHOSTCXX=$CXX
export TORCH_CUDA_ARCH_LIST=12.0
