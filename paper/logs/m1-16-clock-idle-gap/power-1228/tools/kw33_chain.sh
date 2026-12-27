#!/bin/bash
# Two passes in the two orders at a 9 GiB expert cache.
K=$HOME/deepinfer-m1/results/kw33
bash $K/kw33.sh p1 "off tick"
bash $K/kw33.sh p2 "tick off"
touch $K/CHAIN.DONE
