#!/bin/bash
/bin/bash ~/m1-kit/tier1.sh
sleep 180
/bin/bash ~/m1-kit/kwbench.sh r1
sleep 240
/bin/bash ~/m1-kit/kwbench.sh r2
touch ~/deepinfer-m1/results/kwbench/DONE
