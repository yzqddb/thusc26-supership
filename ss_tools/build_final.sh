#!/bin/bash
# Build the final C++/CUDA worker into ~/supership/cpp (576 input, 150 queries, FP16 lean engine).
set -e
MODEL_SIZE=576 HUFF_CHUNK=${HUFF_CHUNK:-16} OUTDIR=$HOME/cands/w_final bash $HOME/supership/ss_tools/build_w3.sh
rm -rf $HOME/supership/cpp && mkdir -p $HOME/supership/cpp
cp -a $HOME/cands/w_final/runtime $HOME/supership/cpp/
cd $HOME/supership/cpp/runtime && rm -f *.cu *.cpp *.c *.hpp *.h
cp ${ENGINE:-$HOME/cands/fp16_576/model576q150_view_e1_l5_b2.engine} $HOME/supership/cpp/runtime/model_lean.engine
echo "final worker in $HOME/supership/cpp"
