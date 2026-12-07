# Prepend CUDA 12 runtime dir for THIS PROCESS only (machine env is untouched).
# The system PATH points at CUDA v11.6, so onnxruntime-gpu cannot find
# cublasLt64_12.dll / cuDNN 9 and silently falls back to CPUExecutionProvider.
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"
if (-not (Test-Path (Join-Path $cudaBin "cublasLt64_12.dll"))) {
    $cudaBin = Join-Path $env:CUDA_PATH "bin"
}
if (Test-Path (Join-Path $cudaBin "cublasLt64_12.dll")) {
    $env:PATH = "$cudaBin;$env:PATH"
    Write-Host "CUDA runtime: $cudaBin"
} else {
    Write-Warning "CUDA 12 runtime (cublasLt64_12.dll) not found; onnxruntime will use CPU"
}

conda activate xa-qt6
python anylabeling/app.py