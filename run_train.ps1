# Train the three models one after another (15 epochs, every 3rd frame, north-up images).
# Each run writes to runs/<model>/ ; logs in runs/train_<model>.log
$py = "C:\Users\Arda\anaconda3\envs\pytorch-clean\python.exe"
Set-Location "$PSScriptRoot\scripts"
foreach ($m in "A", "C", "H") {
    & $py 05_train.py --model $m --epochs 15 --frame-step 3 *> "..\runs\train_$m.log"
}
"FINISHED training at $(Get-Date)" | Out-File "..\runs\train_done.txt"
