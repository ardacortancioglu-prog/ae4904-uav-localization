# Full AE4904 data run on native Windows (GPU via WGL, no WSL). Resumable: just run it again.
$E = "C:\Users\Arda\anaconda3\envs\sat2uav"
$env:PATH = "$E;$E\Library\bin;$E\Scripts;$env:PATH"
Set-Location $PSScriptRoot
python -u scripts/01_generate_data.py --repo ../Satellite-to-uav --size-km 10 --engine gpu_opengl_raymarch *> full_01.log
$code = $LASTEXITCODE
if ($code -eq 0) {
    python scripts/02_build_dataset.py *> full_02.log
    python scripts/03_check_dataset.py *> full_03.log
}
"FINISHED 01 exit=$code at $(Get-Date)" | Out-File full_done.txt
