#!/bin/bash
# Two passes in mirrored order at a 9 GiB expert cache: off, tick, read and read, tick, off.
K=~/m1-kit
bash $K/kwpower_tick.sh p1 9 "off tick read" 256 300 150
bash $K/kwpower_tick.sh p2 9 "read tick off" 256 300 150
touch ~/deepinfer-m1/results/kwpower-tick/CHAIN.DONE
