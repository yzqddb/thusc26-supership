# source /mnt/home/sunyujie/scc/supership/ss_tools/activate.sh
export SS_ROOT=/mnt/home/sunyujie/scc/supership
export CONDA_PREFIX=/mnt/home/sunyujie/scc/envs/supership
export PATH=$CONDA_PREFIX/bin:$PATH
_SP=$CONDA_PREFIX/lib/python3.11/site-packages
_L=$_SP/tensorrt_libs:$CONDA_PREFIX/lib
for s in cudnn cublas cuda_runtime cuda_nvrtc cufft curand cusparse cusolver nvjitlink; do _L=$_L:$_SP/nvidia/$s/lib; done
export LD_LIBRARY_PATH=$_L:${LD_LIBRARY_PATH:-}
export SS_TURBOJPEG_LIB=$CONDA_PREFIX/lib/libturbojpeg.so.0
export PYTHONNOUSERSITE=1
export PYTHON_BIN=$CONDA_PREFIX/bin/python
