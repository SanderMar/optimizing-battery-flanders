echo "Running training script"
echo "Training tuned models..."
python -m train.base > out/logs/train-base.log
echo "Training models on sunny months..."
python -m train.sunny > out/logs/train-sunny.log
echo "Training models with perfect interval knowledge..."
python -m train.perfect > out/logs/train-perfect.log

echo "Analyzing episode length effects..."
python -m run.episodelength
echo "Analyzing scaling factor effects..."
python -m run.scaling
