# Longer training for C and H (they were still improving at epoch 15):
# 30 epochs, all frames (3x more images per epoch), patience 6. Results in runs/C_long, runs/H_long.
$py = "C:\Users\Arda\anaconda3\envs\pytorch-clean\python.exe"
Set-Location "$PSScriptRoot\scripts"
foreach ($m in "C", "H") {
    & $py 05_train.py --model $m --epochs 30 --frame-step 1 --patience 6 --name "${m}_long" *> "..\runs\train_${m}_long.log"
}
"FINISHED long training at $(Get-Date)" | Out-File "..\runs\train_long_done.txt"
