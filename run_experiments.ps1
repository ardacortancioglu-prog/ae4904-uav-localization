# Week-3 experiments, one after another on the GPU (~6 h). Logs in runs\train_<name>.log
#  E2  cell size 400 / 750 m: Hybrid, short setup (15 epochs, every 3rd frame) -> compare with runs\H (500 m, 56 m)
#  A30 Model A, long setup (30 epochs, all frames)                              -> compare with C_long, H_long
#  E3  Hybrid without north-up rotation, long setup                             -> compare with H_long (48 m)
$py = "C:\Users\Arda\anaconda3\envs\pytorch-clean\python.exe"
Set-Location "$PSScriptRoot\scripts"
$runs = @(
    @{ name = "H_cell400";   args = "--model H --data data/dataset_cell400" },
    @{ name = "H_cell750";   args = "--model H --data data/dataset_cell750" },
    @{ name = "A_long";      args = "--model A --epochs 30 --frame-step 1 --patience 6" },
    @{ name = "H_long_rot";  args = "--model H --epochs 30 --frame-step 1 --patience 6 --no-north-up" }
)
foreach ($r in $runs) {
    if (Test-Path "..\runs\$($r.name)\results.json") { continue }      # finished earlier: skip
    $a = $r.args.Split(" ") + @("--name", $r.name)
    & $py 05_train.py @a *> "..\runs\train_$($r.name).log"
}
"FINISHED experiments at $(Get-Date)" | Out-File "..\runs\experiments_done.txt"
