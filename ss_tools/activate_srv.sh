# source ~/supership/ss_tools/activate_srv.sh   (official eval server, venv at ~/venv)
export SS_ROOT=$HOME/supership
export VIRTUAL_ENV=$HOME/venv
export PATH=$VIRTUAL_ENV/bin:$PATH
_SP=$VIRTUAL_ENV/lib/python3.12/site-packages
_L=$_SP/tensorrt_libs:$SS_ROOT/runtime/lib
for s in cudnn cublas cuda_runtime cuda_nvrtc cufft curand cusparse cusolver nvjitlink; do _L=$_L:$_SP/nvidia/$s/lib; done
export LD_LIBRARY_PATH=$_L:${LD_LIBRARY_PATH:-}
export SS_TURBOJPEG_LIB=$SS_ROOT/runtime/lib/libturbojpeg.so.0
export PYTHONNOUSERSITE=1
export PYTHON_BIN=$VIRTUAL_ENV/bin/python
