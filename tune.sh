#!/bin/bash

echo "Running scripts"
echo "Tuning episode length..."
python -m tune.episodelength > out/logs/tune-episode-length.log
echo "Tuning reward component scale..."
python -m tune.scaling > out/logs/tune-scaling.log
echo "Tuning hyperparameters..."
python -m tune.dqnparams > out/logs/tune-dqn-hyperparams.log
